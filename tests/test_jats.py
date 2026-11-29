"""Structured full text: JATS parsing, Europe PMC / NCBI fetch, manifest fields, ingest fallback to PDF.
Every XML snippet here is synthetic, written for these tests; no paper text. Fetch clients are faked: no network."""
import pytest
import requests

from src import curate, fulltext, ingest, jats, manifest
from src.ingest import PaperLoader
from tests.test_pipeline import FakeClient, FakePubMed, FakeResponse, raw_work

FILLER = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 20  # ~1,100 chars of neutral text


def article(front: str = "", body: str = "", back: str = "", floats: str = "") -> bytes:
    return (f'<?xml version="1.0"?><!DOCTYPE article PUBLIC "-//NLM//DTD JATS//EN" "JATS-archivearticle1.dtd">'
            f'<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><journal-meta><journal-title>J Synth'
            f'</journal-title></journal-meta><article-meta><title-group><article-title>Synthetic title</article-title>'
            f'</title-group><aff>Dept of Examples, Example University</aff>{front}</article-meta></front>'
            f'<body>{body}</body>{back}{floats}</article>').encode()


def sec(title: str | None, text: str = FILLER, **attrs) -> str:
    attr = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    head = f"<title>{title}</title>" if title is not None else ""
    return f"<sec{attr}>{head}<p>{text}</p></sec>"


ABSTRACT = '<abstract><p>ABSTRACT-MARK main abstract.</p></abstract>' \
           '<abstract abstract-type="graphical"><p>GRAPHICAL-MARK</p></abstract>'
BACK = ('<back><ack><p>ACK-MARK thanks.</p></ack><ref-list><ref id="r1"><mixed-citation>REF-MARK Smith 2019.'
        '</mixed-citation></ref></ref-list><fn-group><fn><p>FUNDING-MARK grant.</p></fn></fn-group></back>')


def labels(xml: bytes) -> list[str]:
    return [label for label, _ in jats.sections(xml)]


def all_text(xml: bytes) -> str:
    return "\n".join(text for _, text in jats.sections(xml))


# --- Parsing ---

def test_section_titles_map_to_the_same_labels_as_the_pdf_path():
    xml = article(ABSTRACT, body="".join([sec("1. Introduction"), sec("2. Materials and Methods"), sec("Results"),
                                          sec("Discussion"), sec("Conclusions")]))
    assert labels(xml) == ["abstract", "introduction", "methods", "results", "discussion"]  # conclusion → discussion
    xml = article(ABSTRACT, body=sec("Statistical procedures", sec_type="methods"))
    assert labels(xml) == ["abstract", "methods"]  # unmatched title: the publisher's sec-type decides


def test_abstract_kept_and_other_front_matter_dropped():
    xml = article(ABSTRACT, body=sec("Introduction"))
    label, text = jats.sections(xml)[0]
    assert label == "abstract" and "ABSTRACT-MARK" in text
    joined = all_text(xml)
    assert "GRAPHICAL-MARK" not in joined and "Synthetic title" not in joined and "Example University" not in joined


def test_tables_and_figure_captions_become_table_sections_and_leave_the_prose():
    table = ('<table-wrap id="t1"><label>Table 1</label><caption><p>TABLE-CAPTION-MARK</p></caption><table><tr>'
             '<th>Group</th><th>Sets</th></tr><tr><td>Low</td><td>CELL-MARK</td></tr></table></table-wrap>')
    fig = '<fig id="f1"><label>Figure 1</label><caption><p>FIG-CAPTION-MARK</p></caption><graphic/></fig>'
    xml = article(ABSTRACT, body=f"<sec><title>Results</title><p>{FILLER}</p>{table}{fig}</sec>",
                  floats='<floats-group><fig id="f2"><caption><p>FLOAT-MARK</p></caption></fig></floats-group>')
    out = jats.sections(xml)
    assert [label for label, _ in out] == ["abstract", "results", "table"]
    results, tables = out[1][1], out[2][1]
    assert "CELL-MARK" not in results and "FIG-CAPTION-MARK" not in results
    for mark in ("Table 1", "TABLE-CAPTION-MARK", "CELL-MARK", "FIG-CAPTION-MARK", "FLOAT-MARK"):
        assert mark in tables


def test_references_back_matter_and_supplements_are_dropped():
    body = sec("Discussion") + '<supplementary-material><p>SUPP-MARK</p></supplementary-material>'
    joined = all_text(article(ABSTRACT, body=body, back=BACK))
    for mark in ("REF-MARK", "ACK-MARK", "FUNDING-MARK", "SUPP-MARK"):
        assert mark not in joined


def test_back_matter_sections_inside_the_body_are_dropped_not_labelled_discussion():
    body = (sec("Introduction") + sec("Discussion") + sec("Declarations", "DECL-MARK") + sec("Acknowledgments", "ACK2-MARK")
            + sec("Notes", "FN-MARK", sec_type="fn-group") + sec("Electronic supplementary material", "ESM-MARK"))
    xml = article(ABSTRACT, body=body)
    assert labels(xml) == ["abstract", "introduction", "discussion"]
    for mark in ("DECL-MARK", "ACK2-MARK", "FN-MARK", "ESM-MARK"):
        assert mark not in all_text(xml)


def test_untitled_opening_paragraphs_are_the_introduction_when_no_heading_says_so():
    xml = article(ABSTRACT, body=f"<p>{FILLER}</p><p>INTRO-MARK</p>" + sec("Methods") + sec("Results"))
    out = jats.sections(xml)
    assert [label for label, _ in out] == ["abstract", "introduction", "methods", "results"] and "INTRO-MARK" in out[1][1]
    no_methods = article(ABSTRACT, body=f"<p>{FILLER}</p>" + sec("Training Frequency"))
    assert labels(no_methods) == ["abstract", "unknown"]  # nothing says it's an introduction


def test_a_heading_whose_content_is_all_tables_leaves_no_title_only_chunk():
    box = '<sec><title>Key Points</title><table-wrap><table><tr><td>BOX-MARK</td></tr></table></table-wrap></sec>'
    out = jats.sections(article(ABSTRACT, body=box + sec("Introduction")))
    assert [label for label, _ in out] == ["abstract", "table", "introduction"] and "BOX-MARK" in out[1][1]


def test_in_text_citations_keep_their_text_so_the_secondhand_check_still_works():
    cited = ('Earlier trials found larger gains with higher volume <xref ref-type="bibr" rid="r1">[12]</xref>. '
             'Others reported no difference <xref ref-type="bibr" rid="r2">(Smith et al., 2019)</xref>. ') * 12
    _, text = jats.sections(article(ABSTRACT, body=sec("Discussion", cited)))[1]
    assert "[12]" in text and "(Smith et al., 2019)" in text
    assert ingest.is_secondhand(" ".join(text.split()), "discussion")


def test_untitled_and_unmatched_sections_are_unknown_and_review_topics_are_discussion():
    xml = article(ABSTRACT, body=sec(None) + sec("Key points") + sec("Introduction"))
    assert labels(xml) == ["abstract", "unknown", "introduction"]  # untitled, and unmatched before the introduction
    review = article(ABSTRACT, body=sec("Introduction") + sec("Training Frequency") + sec("Load and Effort")
                     + sec("Conclusion"))
    assert labels(review) == ["abstract", "introduction", "discussion"]  # topic sections → discussion, merged
    trial = article(ABSTRACT, body=sec("Introduction") + sec("Participants") + sec("Methods") + sec("Results"))
    assert labels(trial) == ["abstract", "introduction", "unknown", "methods", "results"]  # not a topic: methods to come


@pytest.mark.parametrize("xml, reason", [
    (b"<article><front/></article>", "no <body> (abstract-only record)"),
    (article(body="<p>Full text available as PDF.</p>"), "no <body> (abstract-only record)"),
    (b"<article><body><p>unclosed</body></article>", "parse failure"),
    (b"<record/>", "no <article>"),
])
def test_unusable_xml_is_rejected_with_a_reason(xml, reason):
    assert jats.check(xml) == reason
    with pytest.raises(jats.JATSError):
        jats.sections(xml)


def test_usable_xml_passes_the_check():
    assert jats.check(article(ABSTRACT, body=sec("Introduction") + sec("Methods"))) is None


# --- Ingest: XML first, PDF as fallback ---

def loader_for(tmp_path, monkeypatch, text_source, xml: bytes | None):
    (tmp_path / "a_2020.pdf").touch()
    monkeypatch.setattr(PaperLoader, "_extract", staticmethod(lambda path: "Abstract\nPDF-BODY-MARK text"))
    if xml is not None:
        (tmp_path / "a_2020.xml").write_bytes(xml)
    records = [{"paper_id": "a_2020", "pdf_file": "a_2020.pdf", "included": True, "title": "A",
                "text_source": text_source}]
    return PaperLoader(tmp_path, records, xml_dir=tmp_path)


def test_ingest_uses_the_xml_when_the_manifest_says_xml(tmp_path, monkeypatch):
    loader = loader_for(tmp_path, monkeypatch, "xml", article(ABSTRACT, body=sec("Introduction") + sec("Results")))
    [(pid, sections, _)] = list(loader.load())
    assert loader.sources == {"a_2020": "xml"} and [s for s, _ in sections] == ["abstract", "introduction", "results"]


@pytest.mark.parametrize("text_source, xml", [
    ("xml", None),                              # file missing
    ("xml", b"<article><body>broken"),          # file broken
    ("pdf", article(ABSTRACT, body=sec("Introduction") + sec("Results"))),  # manifest says pdf: XML ignored
])
def test_ingest_falls_back_to_the_pdf(tmp_path, monkeypatch, capsys, text_source, xml):
    loader = loader_for(tmp_path, monkeypatch, text_source, xml)
    [(pid, sections, _)] = list(loader.load())
    assert loader.sources == {"a_2020": "pdf"} and "PDF-BODY-MARK" in " ".join(t for _, t in sections)
    if text_source == "xml":
        assert "using the PDF" in capsys.readouterr().out


# --- Fetch clients ---

class Session:
    """Answers by service; records every request."""
    def __init__(self, idconv=None, epmc=None, raises=None):
        self.idconv, self.epmc, self.raises, self.headers, self.calls = idconv, epmc, raises, {}, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        if self.raises:
            raise self.raises
        return self.idconv(params) if "idconv" in url else self.epmc(url)


def client(**kw):
    return fulltext.FullTextClient(email="contact@example.org", session=Session(**kw), delay=0)


def test_id_converter_tries_pmid_then_doi_and_sends_the_contact_email():
    answers = {"111": {"records": [{"pmid": "111"}]}, "10.1/x": {"records": [{"pmcid": "PMC777"}]}}
    c = client(idconv=lambda params: FakeResponse(answers[params["ids"]]))
    assert c.find_pmcid("111", "https://doi.org/10.1/x") == "PMC777"
    assert [p["ids"] for _, p in c.session.calls] == ["111", "10.1/x"]
    assert c.session.calls[0][1]["email"] == "contact@example.org"


def test_europe_pmc_404_means_no_full_text():
    c = client(epmc=lambda url: FakeResponse(status=404))
    assert c.full_text("PMC1") is None


@pytest.mark.parametrize("session_kw, message", [
    ({"raises": requests.ConnectionError("https://www.ebi.ac.uk/europepmc/x?email=contact@example.org failed")},
     "Europe PMC request failed (ConnectionError)"),
    ({"epmc": lambda url: FakeResponse(status=503)}, "Europe PMC HTTP 503"),
    ({"epmc": lambda url: FakeResponse(status=403)}, "Europe PMC HTTP 403"),
])
def test_fetch_errors_name_the_service_and_status_never_the_url_or_email(session_kw, message):
    c = client(**session_kw)
    with pytest.raises(RuntimeError) as e:
        c.full_text("PMC1")
    assert str(e.value) == message
    assert "http" not in str(e.value) and "example.org" not in str(e.value)


def test_id_converter_error_hides_the_query():
    c = client(raises=requests.Timeout("GET https://pmc.ncbi.nlm.nih.gov/tools/idconv/?ids=1&email=contact@example.org"))
    with pytest.raises(RuntimeError) as e:
        c.find_pmcid("1", None)
    assert str(e.value) == "NCBI ID converter request failed (Timeout)"


def test_pmcid_from_openalex_url():
    assert fulltext.pmcid_of("https://www.ncbi.nlm.nih.gov/pmc/articles/pmc4433") == "PMC4433"
    assert fulltext.pmcid_of(None) is None


# --- Manifest fields: saved and reused ---

class FakeFullText:
    def __init__(self, pmcids=None, xml=None):
        self.pmcids, self.xml, self.asked, self.fetched = pmcids or {}, xml or {}, [], []

    def find_pmcid(self, pmid, doi):
        self.asked.append(doi)
        return self.pmcids.get(doi)

    def full_text(self, pmcid):
        self.fetched.append(pmcid)
        return self.xml.get(pmcid)

    def unpaywall_pdfs(self, doi):
        return []


GOOD = article(ABSTRACT, body=sec("Introduction") + sec("Methods") + sec("Results"))


def test_attach_xml_saves_usable_xml_and_records_why_others_fall_back(tmp_path):
    records = [{"paper_id": "ok_2020", "doi": "ok", "included": True, "pmcid": "PMC1"},
               {"paper_id": "lookup_2021", "doi": "lookup", "included": True},
               {"paper_id": "nopmc_2019", "doi": "nopmc", "included": True},
               {"paper_id": "closed_2018", "doi": "closed", "included": True, "pmcid": "PMC4"},
               {"paper_id": "stub_2017", "doi": "stub", "included": True, "pmcid": "PMC5"},
               {"paper_id": "out_2016", "doi": "out", "included": False}]
    fake = FakeFullText(pmcids={"lookup": "PMC2"},
                        xml={"PMC1": GOOD, "PMC2": GOOD, "PMC5": b"<article><front/></article>"})
    fulltext.attach_xml(records, fake, tmp_path)
    got = {r["paper_id"]: (r.get("pmcid"), r.get("text_source"), r.get("xml_note")) for r in records}
    assert got == {"ok_2020": ("PMC1", "xml", None), "lookup_2021": ("PMC2", "xml", None),
                   "nopmc_2019": (None, "pdf", "no PMCID"),
                   "closed_2018": ("PMC4", "pdf", "no open-access full text in Europe PMC"),
                   "stub_2017": ("PMC5", "pdf", "no <body> (abstract-only record)"),
                   "out_2016": (None, None, None)}
    assert fake.asked == ["lookup", "nopmc"]  # the converter only when there's no PMCID yet
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lookup_2021.xml", "ok_2020.xml"]

    again = FakeFullText()
    fulltext.attach_xml(records, again, tmp_path)
    assert again.fetched == ["PMC4", "PMC5"] and "PMC1" not in again.fetched  # saved XML reused, not re-downloaded


def test_fetch_xml_only_takes_pmcids_from_openalex_and_touches_nothing_else(tmp_path):
    path = tmp_path / "m.json"
    manifest.save([{"paper_id": "a_2020", "doi": "a", "included": True, "score": 0.8, "pdf_file": "a_2020.pdf"},
                   {"paper_id": "b_2019", "doi": "b", "included": False, "reason": "score 0.5 below 0.65"}], path)
    oa = FakeClient(known=[raw_work("a", ids={"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9"})])
    oa.search_many = lambda *a, **k: pytest.fail("no search")
    fake = FakeFullText(xml={"PMC9": GOOD})
    curate.fetch_xml_only(path, client=oa, xml=fake, xml_dir=tmp_path / "xml")
    a, b = manifest.load(path)
    assert (a["pmcid"], a["text_source"], a["score"], a["included"]) == ("PMC9", "xml", 0.8, True)
    assert b == {"paper_id": "b_2019", "doi": "b", "included": False, "reason": "score 0.5 below 0.65"}
    assert fake.asked == [] and (tmp_path / "xml" / "a_2020.xml").is_file()


def test_curate_offline_reads_the_text_source_from_disk_and_online_fetches_xml_first(tmp_path, monkeypatch):
    monkeypatch.setattr(curate.config, "CURATE_MIN_SCORE", 0.0)
    papers_dir, path, xml_dir = tmp_path / "papers", tmp_path / "m.json", tmp_path / "xml"
    papers_dir.mkdir()
    (papers_dir / "a_2020.pdf").write_bytes(b"%PDF-1")
    manifest.save([{"paper_id": "a_2020", "doi": "a", "pdf_file": "a_2020.pdf", "included": True,
                    "pmcid": "PMC9", "text_source": "xml", "xml_note": None}], path)
    work = raw_work("a", title="Resistance training volume and strength", publication_year=2020,
                    ids={"pmcid": "PMC9"})
    run = lambda **kw: curate.curate([], search=False, client=FakeClient(known=[work]), pubmed=FakePubMed(),
                                     papers_dir=papers_dir, manifest_path=path, xml_dir=xml_dir,
                                     abstracts_dir=tmp_path / "abstracts", **kw)
    run(download=False)
    [r] = manifest.load(path)
    assert (r["text_source"], r["included"]) == ("pdf", True)  # the XML isn't on disk: what ingest would read

    fake = FakeFullText(xml={"PMC9": GOOD})
    run(download=True, xml=fake)
    [r] = manifest.load(path)
    assert fake.fetched == ["PMC9"] and (r["text_source"], r["xml_note"]) == ("xml", None)
    assert (xml_dir / "a_2020.xml").is_file()
