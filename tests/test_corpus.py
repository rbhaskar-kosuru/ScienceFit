"""Corpus expansion: non-OA candidates, the text-source order (XML → PDF → Unpaywall → abstract), Europe PMC's DOI
search, the LLM scope check (cache, resume, budget), the TNF guard, and text_source in /ask and the UI. Every
client is faked; titles and abstracts are synthetic."""
import json
from datetime import date

import pytest
import requests
from src import config, curate, fulltext, llm, manifest
from src.ingest import PaperLoader
from src.rag import RAG
from src.scope_check import ScopeChecker
from tests.test_jats import GOOD
from tests.test_pipeline import FakeClient, FakePubMed, FakeReranker, FakeResponse, FakeStore, candidate, hit, raw_work
from tests.test_gate import abstract as inverted

ABSTRACT = "Twenty trained men did eight weeks of resistance training with three or six sets per exercise. " * 4
IN = '{"label": "in", "population": "adult", "reason": "RT volume in trained men"}'
OUT = '{"label": "out", "population": "clinical", "reason": "patients"}'


# --- Fakes ---

class FakeFull:
    """FullTextClient stand-in: PMCIDs, XML and Unpaywall links by DOI / PMCID. Records the order of calls."""
    def __init__(self, pmcids=None, xml=None, unpaywall=None, fail=None):
        self.pmcids, self.xml, self.unpaywall, self.fail, self.calls = pmcids or {}, xml or {}, unpaywall or {}, fail, []

    def find_pmcid(self, pmid, doi):
        self.calls.append(("pmcid", doi))
        if self.fail:
            raise RuntimeError(self.fail)
        return self.pmcids.get(doi)

    def full_text(self, pmcid):
        self.calls.append(("xml", pmcid))
        return self.xml.get(pmcid)

    def unpaywall_pdfs(self, doi):
        self.calls.append(("unpaywall", doi))
        return self.unpaywall.get(doi, [])


class FakeDownloader:
    """PDFDownloader stand-in: succeeds only for the given URLs."""
    def __init__(self, papers_dir, good=()):
        self.papers_dir, self.good, self.tried = papers_dir, set(good), []

    def fetch(self, p):
        self.tried += p.pdf_urls
        for url in p.pdf_urls:
            if url in self.good:
                (self.papers_dir / f"{p.paper_id}.pdf").write_bytes(b"%PDF-1")
                p.pdf_file = f"{p.paper_id}.pdf"
                return None
        return "HTTP 403"


class AbstractPubMed(FakePubMed):
    def __init__(self, abstracts=None):
        self.abstracts, self.asked = abstracts or {}, []

    def abstract(self, pmid):
        self.asked.append(pmid)
        return self.abstracts.get(pmid, "")


def finder(tmp_path, full=None, good=(), pubmed=None, online=True):
    for d in ("papers", "xml", "abstracts"):
        (tmp_path / d).mkdir(exist_ok=True)
    return curate.TextFinder(tmp_path / "papers", tmp_path / "xml", tmp_path / "abstracts",
                             full=full if online else None,
                             downloader=FakeDownloader(tmp_path / "papers", good) if online else None,
                             pubmed=pubmed if online else None)


def paper(doi="d", **kw):
    return candidate(doi, 0.9, paper_id=f"{doi}_2020", **kw)


# --- Text-source order ---

def test_xml_comes_first_and_no_pdf_is_fetched(tmp_path):
    full = FakeFull(pmcids={"d": "PMC1"}, xml={"PMC1": GOOD})
    find = finder(tmp_path, full, good={"https://h.org/d"})
    p = paper()
    assert find(p) is None and (p.text_source, p.pmcid, p.xml_note) == ("xml", "PMC1", None)
    assert find.downloader.tried == [] and (tmp_path / "xml" / "d_2020.xml").is_file()


def test_pdf_from_openalex_links_when_there_is_no_xml(tmp_path):
    find = finder(tmp_path, FakeFull(), good={"https://h.org/d"})
    p = paper()
    assert find(p) is None and (p.text_source, p.xml_note, p.pdf_file) == ("pdf", "no PMCID", "d_2020.pdf")
    assert ("unpaywall", "d") not in find.full.calls  # only asked when OpenAlex's links fail


def test_unpaywall_link_when_openalex_links_fail(tmp_path):
    full = FakeFull(unpaywall={"d": ["https://h.org/d", "https://repo.org/d.pdf"]})
    find = finder(tmp_path, full, good={"https://repo.org/d.pdf"})
    p = paper()
    assert find(p) is None and p.text_source == "pdf"
    assert find.downloader.tried == ["https://h.org/d", "https://repo.org/d.pdf"]  # the OpenAlex link isn't retried
    assert full.calls == [("pmcid", "d"), ("unpaywall", "d")]


def test_abstract_when_there_is_no_xml_or_pdf_openalex_first_then_pubmed(tmp_path):
    pubmed = AbstractPubMed({"42": "PubMed: " + ABSTRACT})
    find = finder(tmp_path, FakeFull(), pubmed=pubmed)
    with_abstract, without = paper("a", abstract=ABSTRACT), paper("b", abstract="", pmid="42")
    assert find(with_abstract) is None and find(without) is None
    assert (with_abstract.text_source, without.text_source) == ("abstract", "abstract")
    assert pubmed.asked == ["42"]  # PubMed only when OpenAlex has no abstract
    assert (tmp_path / "abstracts" / "a_2020.txt").read_text().strip() == ABSTRACT.strip()
    assert (tmp_path / "abstracts" / "b_2020.txt").read_text().startswith("PubMed: ")
    assert with_abstract.pdf_note == "HTTP 403; no other link in Unpaywall"


def test_no_text_anywhere_says_why_for_each_source(tmp_path):
    find = finder(tmp_path, FakeFull(), pubmed=AbstractPubMed())
    p = paper(abstract="Too short.", pmid="7")
    assert find(p) == ("XML: no PMCID; PDF: HTTP 403; no other link in Unpaywall; "
                       "abstract: none in OpenAlex or PubMed")
    assert p.text_source is None


def test_a_service_error_skips_that_source_for_that_paper_only(tmp_path):
    find = finder(tmp_path, FakeFull(fail="Europe PMC search HTTP 503"), good={"https://h.org/d"})
    p = paper()
    assert find(p) is None and (p.text_source, p.xml_note) == ("pdf", "Europe PMC search HTTP 503")


def test_saved_files_are_reused_and_offline_uses_only_what_is_on_disk(tmp_path):
    find = finder(tmp_path, online=False)
    (tmp_path / "abstracts" / "d_2020.txt").write_text(ABSTRACT)
    p = paper()
    assert find(p) is None and p.text_source == "abstract"
    (tmp_path / "papers" / "d_2020.pdf").write_bytes(b"%PDF-1")
    assert find(p) is None and p.text_source == "pdf"  # a PDF beats the abstract
    (tmp_path / "xml" / "d_2020.xml").write_bytes(GOOD)
    assert find(p) is None and p.text_source == "xml"
    assert find(paper("new")) == "nothing on disk; not fetched"


# --- Non-OA candidates through curate ---

def test_paywalled_candidate_without_a_pdf_link_enters_as_abstract_only(tmp_path, monkeypatch):
    monkeypatch.setattr(curate.config, "CURATE_MIN_SCORE", 0.0)
    monkeypatch.setattr(curate.config, "CURATE_ABSTRACT_MIN_SCORE", 0.0)  # the landmark exception, for any score
    closed = raw_work("closed", title="Resistance training volume in trained men", open_access={"is_oa": False},
                      best_oa_location=None, abstract_inverted_index=inverted(ABSTRACT), publication_year=2020)
    path = tmp_path / "m.json"
    for d in ("papers", "xml"):
        (tmp_path / d).mkdir()
    monkeypatch.setattr(curate, "PDFDownloader", lambda papers_dir: FakeDownloader(papers_dir))
    curate.curate(["q"], target=5, client=FakeClient(fresh=[{**closed, "_query": "q"}]), pubmed=FakePubMed(), papers_dir=tmp_path / "papers",
                  manifest_path=path, xml=FakeFull(), xml_dir=tmp_path / "xml", abstracts_dir=tmp_path / "abstracts")
    [r] = manifest.load(path)
    assert (r["included"], r["is_oa"], r["text_source"], r["found_by"]) == (True, False, "abstract", ["q"])
    assert r["pdf_note"] == "no open-access PDF link in OpenAlex; no other link in Unpaywall"
    assert "abstract" not in r and "text" not in r  # paper text never goes into the manifest


def test_curate_keeps_an_existing_paper_the_llm_says_is_out_and_lists_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(curate.config, "CURATE_MIN_SCORE", 0.0)
    papers_dir, path = tmp_path / "papers", tmp_path / "m.json"
    papers_dir.mkdir()
    (papers_dir / "a_2020.pdf").write_bytes(b"%PDF-1")
    manifest.save([{"paper_id": "a_2020", "doi": "a", "pdf_file": "a_2020.pdf", "included": True}], path)
    work = raw_work("a", title="Resistance training and strength", publication_year=2020)
    checker = ScopeChecker(client=FakeLLM([OUT]), cache_path=tmp_path / "cache.json")
    curate.curate([], search=False, download=False, client=FakeClient(known=[work]), pubmed=FakePubMed(),
                  papers_dir=papers_dir, manifest_path=path, xml_dir=tmp_path / "xml",
                  abstracts_dir=tmp_path / "abstracts", check=checker)
    [r] = manifest.load(path)
    assert (r["included"], r["llm_label"], r["llm_reason"]) == (True, "out", "patients")
    assert "kept, LLM says out: a_2020: patients" in capsys.readouterr().out


def test_dedupe_keeps_every_query_that_found_a_paper():
    session_results = {"a": [raw_work("shared"), raw_work("x")], "b": [raw_work("shared")]}

    class Client(curate.OpenAlexClient):
        def search(self, query, n=200, from_year=2005):
            return session_results[query]
    raw = Client(mailto="", api_key="").search_many(["a", "b"], total=4)
    papers = curate.dedupe([curate.PaperParser().parse(r) for r in raw])
    assert {p.doi: p.found_by for p in papers} == {"shared": ["a", "b"], "x": ["a"]}


def test_funnel_reports_each_stage_and_each_search():
    a, b, c = (candidate(d, 0.9, found_by=q) for d, q in (("a", ["q1"]), ("b", ["q1", "q2"]), ("c", ["q2"])))
    a.gate_pass, b.gate_pass, c.gate_pass = True, True, False
    a.llm_label, a.included = "in", True
    lines = curate.funnel([a, b, c], [a, b, c], 0.65, ["q1", "q2", "q3"])
    assert lines[0] == ("Funnel: 3 candidates fetched → 3 after dedupe (incl. manifest papers) → 2 gate pass → "
                        "2 score >= 0.65 → 1 LLM in (0 out, 1 not checked; 0 overridden) → 0 abstract-only skipped, "
                        "0 failed the abstract re-check → 1 included")
    assert [line.split()[-3:] for line in lines[2:]] == [["2", "2", "1"], ["2", "1", "0"], ["0", "0", "0"]]


# --- Europe PMC search by DOI, Unpaywall ---

class Session:
    def __init__(self, respond):
        self.respond, self.headers, self.calls = respond, {}, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.respond(url, params)


def test_pmcid_falls_back_to_europe_pmc_search_by_doi_when_the_converter_has_none():
    def respond(url, params):
        if "idconv" in url:
            return FakeResponse({"records": [{"pmid": "1"}]})
        return FakeResponse({"resultList": {"result": [{"doi": "10.9/other", "pmcid": "PMC1"},
                                                       {"doi": "10.1/X", "pmcid": "PMC55"}]}})
    session = Session(respond)
    c = fulltext.FullTextClient(email="contact@example.org", session=session, delay=0)
    assert c.find_pmcid(None, "https://doi.org/10.1/X") == "PMC55"  # the result whose DOI matches
    url, params = session.calls[-1]
    assert url == fulltext.EUROPEPMC_SEARCH and params["query"] == 'DOI:"10.1/x"'


def test_unpaywall_lists_pdf_links_best_first_and_needs_an_email():
    data = {"best_oa_location": {"url_for_pdf": "https://a.org/1.pdf"},
            "oa_locations": [{"url_for_pdf": "https://a.org/1.pdf"}, {"url_for_pdf": None}, {"url_for_pdf": "https://b.org/2.pdf"}]}
    session = Session(lambda url, params: FakeResponse(data))
    c = fulltext.FullTextClient(email="contact@example.org", session=session, delay=0)
    assert c.unpaywall_pdfs("10.1/x") == ["https://a.org/1.pdf", "https://b.org/2.pdf"]
    assert session.calls == [(fulltext.UNPAYWALL.format(doi="10.1/x"), {"email": "contact@example.org"})]
    assert fulltext.FullTextClient(email="", session=session, delay=0).unpaywall_pdfs("10.1/x") == []
    unknown = fulltext.FullTextClient(email="e@x.org", session=Session(lambda u, p: FakeResponse(status=404)), delay=0)
    assert unknown.unpaywall_pdfs("10.1/x") == []


@pytest.mark.parametrize("call, service", [
    (lambda c: c.unpaywall_pdfs("10.1/x"), "Unpaywall"),
    (lambda c: c.europepmc_pmcid("10.1/x"), "Europe PMC search"),
])
@pytest.mark.parametrize("outcome", [requests.ConnectionError("GET https://api.unpaywall.org/v2/10.1/x?email=contact@example.org"),
                                     403, 503])
def test_new_service_errors_name_the_service_and_status_never_the_url_or_email(call, service, outcome):
    def respond(url, params):
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(status=outcome)
    c = fulltext.FullTextClient(email="contact@example.org", session=Session(respond), delay=0)
    with pytest.raises(RuntimeError) as e:
        call(c)
    expected = f"{service} request failed (ConnectionError)" if isinstance(outcome, Exception) else f"{service} HTTP {outcome}"
    assert str(e.value) == expected and e.value.__cause__ is None
    assert "http" not in str(e.value) and "example.org" not in str(e.value)


def test_pubmed_abstract_joins_labelled_parts():
    xml = (b"<PubmedArticleSet><PubmedArticle><MedlineCitation><Article><Abstract>"
           b"<AbstractText Label='BACKGROUND'>Why <i>sets</i> matter.</AbstractText>"
           b"<AbstractText Label='RESULTS'>More sets, more growth.</AbstractText>"
           b"</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>")
    sent = []

    class Post:
        headers = {}
        def post(self, url, data=None, timeout=None):
            sent.append(data)
            return FakeResponse(content=xml)
    pubmed = curate.PubMedClient(email="", session=Post(), delay=0)
    assert pubmed.abstract("42") == "Background: Why sets matter.\nResults: More sets, more growth."
    assert (sent[0]["retmode"], sent[0]["id"], sent[0]["db"]) == ("xml", "42", "pubmed")


# --- LLM scope check ---

class FakeLLM:
    model = "fake-model"

    def __init__(self, replies, tokens=100):
        self.replies, self.tokens, self.last_usage, self.prompts = list(replies), tokens, {}, []

    def generate(self, system, prompt):
        self.prompts.append(prompt)
        self.last_usage = {}
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.last_usage = {"total_tokens": self.tokens}
        return reply


def scoped(doi, text="resistance training"):
    p = candidate(doi, 0.9, text=f"t {text}")
    p.openalex_id, p.title = f"W{doi}", "T"
    return p


def test_llm_check_uses_the_validated_prompt_and_caches_by_openalex_id(tmp_path):
    from evals import gate_label
    cache = tmp_path / "cache.json"
    fake = FakeLLM([IN])
    check = ScopeChecker(client=fake, cache_path=cache)
    p = scoped("a", "volume and hypertrophy")
    assert check(p) == "in" and (p.llm_label, p.llm_population) == ("in", "adult")
    assert fake.prompts == ["TITLE: T\nABSTRACT: volume and hypertrophy"]  # gate_label's prompt format
    assert gate_label.SYSTEM is __import__("src.scope_check", fromlist=["SYSTEM"]).SYSTEM
    saved = json.loads(cache.read_text())
    assert saved["items"]["Wa"]["label"] == "in" and saved["tokens_by_day"] == {str(date.today()): 100}
    assert "volume and hypertrophy" not in cache.read_text()  # labels and titles only, no abstract

    again = ScopeChecker(client=FakeLLM([]), cache_path=cache)  # a rerun never pays twice
    assert again(scoped("a")) == "in" and again.stats["cache_hits"] == 1 and again.stats["tokens"] == 0


def test_llm_check_stops_at_the_daily_budget_and_resumes_next_run(tmp_path):
    cache = tmp_path / "cache.json"
    check = ScopeChecker(client=FakeLLM([IN, IN, IN]), cache_path=cache, budget=150)
    assert [check(scoped(d)) for d in "abc"] == ["in", "in", None]  # 200 tokens >= 150 after two
    assert check.stopped == "daily budget of 150 tokens reached" and check.stats["not_labelled"] == 1
    resumed = ScopeChecker(client=FakeLLM([OUT]), cache_path=cache, budget=10_000)
    assert [resumed(scoped(d)) for d in "abc"] == ["in", "in", "out"]
    assert resumed.stats == {"cache_hits": 2, "labelled": 1, "unparseable": 0, "tokens": 100, "not_labelled": 0}


def test_llm_check_pauses_on_the_providers_daily_limit_without_failing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "test-llm-key-456")  # the configured key is redacted from the notice
    day = llm.LLMError("LLM m: HTTP 429: Rate limit reached on tokens per day (TPD). key test-llm-key-456")
    check = ScopeChecker(client=FakeLLM([IN, day]), cache_path=tmp_path / "c.json")
    assert [check(scoped(d)) for d in "abc"] == ["in", None, None]  # the third isn't even asked
    assert check.stopped == "the provider's rate limit (HTTP 429)"
    assert "test-llm-key-456" not in capsys.readouterr().err
    assert list(json.loads((tmp_path / "c.json").read_text())["items"]) == ["Wa"]


def test_llm_check_other_errors_raise_and_unparseable_replies_are_not_cached(tmp_path):
    check = ScopeChecker(client=FakeLLM(["no json", "still none", llm.LLMError("LLM m: HTTP 401 (check LLM_API_KEY)")]),
                         cache_path=tmp_path / "c.json")
    assert check(scoped("a")) == "unparseable" and check.stats["unparseable"] == 1
    assert json.loads((tmp_path / "c.json").read_text())["items"] == {}  # asked again on the next run
    with pytest.raises(llm.LLMError):
        check(scoped("b"))


def test_cache_only_checker_makes_no_calls(tmp_path):
    check = ScopeChecker(client=FakeLLM([]), cache_path=tmp_path / "c.json", live=False)
    assert check(scoped("a")) is None and check.stats["not_labelled"] == 1


def test_llm_cache_is_gitignored():
    ignored = (config.ROOT / ".gitignore").read_text().splitlines()
    assert "data/llm_check.json" in ignored and "data/abstracts/*" in ignored
    assert config.LLM_CHECK_CACHE == config.DATA_DIR / "llm_check.json"


# --- TNF guard ---

@pytest.mark.parametrize("text", [
    "Resistance training lowers tumor necrosis factor in healthy older adults",
    "Serum TNF-α after eight weeks of strength training in young men",
    "Tumour necrosis factor-alpha and resistance exercise in women",
])
def test_tnf_is_not_a_tumor_study(text):
    result = curate.RelevanceFilter().check(text.lower())
    assert result.passed and result.exclude == []


def test_tumor_studies_are_still_excluded():
    result = curate.RelevanceFilter().check("resistance training in patients with a brain tumor".lower())
    assert not result.passed and "tumor" in result.exclude


# --- text_source in ingest, /ask and the UI ---

def test_ingest_reads_an_abstract_only_paper_as_one_abstract_section(tmp_path):
    (tmp_path / "abstracts").mkdir()
    (tmp_path / "abstracts" / "a_2020.txt").write_text(ABSTRACT)
    records = [{"paper_id": "a_2020", "pdf_file": None, "included": True, "text_source": "abstract", "title": "A"}]
    loader = PaperLoader(tmp_path, records, tmp_path / "xml", tmp_path / "abstracts")
    [(pid, sections, meta)] = list(loader.load())
    assert sections == [("abstract", ABSTRACT.strip())] and meta["text_source"] == "abstract"


def test_ask_sources_carry_text_source():
    res = RAG(FakeStore([hit("a_2020", text_source="abstract"), hit("b_2021", text_source="xml")]),
              FakeReranker([3.0, 2.0]), lambda s, p: "Yes [a_2020].").ask("How many sets?")
    assert {s["paper_id"]: s["text_source"] for s in res["sources"]} == {"a_2020": "abstract", "b_2021": "xml"}


class FakeAPI:
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        def source(pid, **fields):
            return {"paper_id": pid, "title": pid.upper(), "cited": False, "relevance": 0.9, "chunks": [],
                    "evidence": "primary", "secondhand_passage": False, **fields}
        return {"answer": "Yes.", "refused": False, "unverified_citations": [], "no_citations": False,
                "sources": [source("abs_2020", text_source="abstract"), source("rev_2021", text_source="abstract",
                                                                              evidence="narrative_review"),
                            source("xml_2022", text_source="xml"), source("old_2019")]}


def test_ui_marks_abstract_only_sources(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeAPI())
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=20).run()
    app.chat_input[0].set_value("How many sets?").run()
    assert not app.exception
    lines = {line.split("**[")[1].split("]")[0]: line for m in app.markdown for line in m.value.split("\n- ")
             if "**[" in line}
    assert lines["abs_2020"].endswith("_retrieved, not cited_ · _abstract only_")
    assert lines["rev_2021"].endswith("_narrative review_ · _abstract only_")
    for pid in ("xml_2022", "old_2019"):
        assert lines[pid].endswith("_retrieved, not cited_")


def test_a_paper_bhaskar_decided_to_keep_skips_the_gate_and_the_llm_check():
    kept = candidate("kept", 0.9, text="resistance training and cognition with dementia", paper_id="herold_2019")
    other = candidate("other", 0.8, text="resistance training and cognition with dementia", paper_id="x_2020")
    curate.judge([kept, other], target=1, cutoff=0.65, find_text=lambda p: None, assign_id=lambda p: p.doi,
                 check=lambda p: "out", keep={"herold_2019": "decided"})
    assert (kept.included, kept.gate_pass, kept.keep_note) == (True, False, "decided")
    assert (other.included, other.reason) == (False, "failed relevance gate")
    assert "herold_2019" in config.CURATE_KEEP


def test_rejudge_keeps_found_by_and_writes_its_own_audit(tmp_path):
    path = tmp_path / "m.json"
    manifest.save([{"paper_id": "a_2020", "doi": "a", "included": True, "found_by": ["q1", "q2"]}], path)
    curate.curate([], download=False, search=False, client=FakeClient(known=[raw_work("a", title="Resistance training")]),
                  pubmed=FakePubMed(), papers_dir=tmp_path, manifest_path=path, audit_dir=tmp_path / "runs",
                  xml_dir=tmp_path / "xml", abstracts_dir=tmp_path / "abstracts")
    assert manifest.load(path)[0]["found_by"] == ["q1", "q2"]
    assert [f.name for f in (tmp_path / "runs").iterdir()] == [f"gate_audit_{date.today()}_rejudge.csv"]



# --- Full text first (round 2) ---

def judged(*papers, check=None, overrides=None, existing=frozenset(), sources=None, target=10):
    """judge() with a fake finder: `sources` maps DOI -> text_source (default "xml")."""
    def find_text(p):
        p.text_source = (sources or {}).get(p.doi, "xml")
        return None
    curate.judge(list(papers), target=target, cutoff=0.65, find_text=find_text, assign_id=lambda p: p.doi,
                 check=check, existing=existing, abstract_min=0.85, overrides=overrides or {})
    return {p.doi: (p.included, p.reason) for p in papers}


def test_full_text_enters_and_abstract_only_needs_a_landmark_score():
    got = judged(candidate("xml", 0.70), candidate("pdf", 0.70), candidate("weak", 0.71), candidate("landmark", 0.86),
                 sources={"pdf": "pdf", "weak": "abstract", "landmark": "abstract"})
    assert got == {"xml": (True, None), "pdf": (True, None),
                   "weak": (False, "abstract only, score 0.710 < 0.85"), "landmark": (True, None)}


def test_skipped_abstract_only_papers_do_not_count_toward_the_target():
    got = judged(candidate("weak", 0.80), candidate("full", 0.70), sources={"weak": "abstract"}, target=1)
    assert got == {"weak": (False, "abstract only, score 0.800 < 0.85"), "full": (True, None)}


def test_existing_papers_are_untouched_by_the_abstract_rule():
    got = judged(candidate("old", 0.70), sources={"old": "abstract"}, existing={"old"})
    assert got == {"old": (True, None)}


def test_title_only_landmark_is_rechecked_on_its_pubmed_abstract(tmp_path):
    def landmark(doi, abstract):
        p = candidate(doi, 0.9, text="t resistance training", title_only=True, abstract=abstract)
        p.openalex_id, p.title = f"W{doi}", "Resistance training volume"
        return p
    passes = landmark("ok", "Trained men did more sets of resistance training and gained muscle.")
    rats = landmark("rats", "Resistance training in rats.")
    llm_out = landmark("out", "Resistance training in trained men.")
    replies = {"Wok#abstract": IN, "Wout#abstract": OUT}
    seen = []

    class Check:
        def __call__(self, p):
            seen.append(p.openalex_id)
            if p.openalex_id.endswith("#abstract"):
                return json.loads(replies[p.openalex_id])["label"]
            return "in"  # the title-only label, from round 1
    got = judged(passes, rats, llm_out, check=Check(), sources={d: "abstract" for d in ("ok", "rats", "out")})
    assert got == {"ok": (True, None), "rats": (False, "abstract re-check: failed relevance gate"),
                   "out": (False, "abstract re-check: LLM out")}
    assert passes.recheck == "gate pass, LLM in (on the PubMed abstract)"
    assert "Wrats#abstract" not in seen  # the gate decides first; no LLM call wasted
    assert passes.llm_label is None or passes.llm_label == "in"


def test_abstract_recheck_label_is_cached_separately_from_the_title_label(tmp_path):
    checker = ScopeChecker(client=FakeLLM([IN, OUT]), cache_path=tmp_path / "c.json")
    p = scoped("a")
    assert checker(p) == "in"
    probe = __import__("dataclasses").replace(p, openalex_id=p.openalex_id + "#abstract", text="t abstract")
    assert checker(probe) == "out"
    assert set(json.loads((tmp_path / "c.json").read_text())["items"]) == {"Wa", "Wa#abstract"}
    assert p.llm_label == "in"  # the probe doesn't overwrite the paper's own label


def test_llm_overrides_replace_the_label_and_are_recorded():
    a, b = candidate("a", 0.9), candidate("b", 0.8)
    a.openalex_id, b.openalex_id = "Wa", "Wb"
    def check(p):
        p.llm_label, p.llm_reason = "out", "plyometrics, not RT"
        return "out"
    got = judged(a, b, check=check, overrides={"Wa": {"label": "in", "reason": "plyometrics is in scope"}})
    assert got == {"a": (True, None), "b": (False, "LLM check: out (plyometrics, not RT)")}
    assert (a.llm_label, a.llm_override) == ("out", "in: plyometrics is in scope")  # the LLM's own label is kept
    assert curate.llm_in(a) and not curate.llm_in(b)


def test_configured_overrides_are_the_decided_papers_and_edwards_2023_is_gone():
    assert {o["label"] for o in config.CURATE_LLM_OVERRIDES.values()} == {"in"}
    assert list(config.CURATE_LLM_OVERRIDES) == ["https://openalex.org/W4317425954"]  # plyometrics (chen_2023)
    assert config.CURATE_ABSTRACT_MIN_SCORE == 0.85
    assert all(o["reason"] for o in config.CURATE_LLM_OVERRIDES.values())


def test_round_one_abstract_only_entries_are_judged_again_as_new(tmp_path, monkeypatch):
    monkeypatch.setattr(curate.config, "CURATE_MIN_SCORE", 0.0)
    path = tmp_path / "m.json"
    (tmp_path / "abstracts").mkdir()
    (tmp_path / "abstracts" / "a_2020.txt").write_text(ABSTRACT)
    manifest.save([{"paper_id": "a_2020", "doi": "a", "included": True, "text_source": "abstract"}], path)
    work = raw_work("a", title="Resistance training volume", publication_year=2020,
                    abstract_inverted_index=inverted(ABSTRACT))
    curate.curate([], download=False, search=False, client=FakeClient(known=[work]), pubmed=FakePubMed(),
                  papers_dir=tmp_path, manifest_path=path, xml_dir=tmp_path / "xml", abstracts_dir=tmp_path / "abstracts")
    [r] = manifest.load(path)
    assert not r["included"] and r["reason"].startswith("abstract only, score")
    assert (tmp_path / "abstracts" / "a_2020.txt").is_file()  # the saved abstract stays on disk
