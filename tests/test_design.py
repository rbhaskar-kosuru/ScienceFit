"""Study design from titles, PubMed types and keywords. PubMed is a fake session; nothing touches the network."""
import pytest
import requests
from src import curate, design, ingest, manifest
from src.curate import PubMedClient, keyword_design, pubmed_design, set_designs
from tests.test_pipeline import FakeClient, FakeResponse, paper, raw_work


class FakeNCBI:
    """types: {pmid: (publication types, doi)}; dois: {doi: [pmids]}."""
    def __init__(self, types=None, dois=None, status=None):
        self.types, self.dois, self.status, self.headers, self.calls = types or {}, dois or {}, list(status or []), {}, []

    def post(self, url, data=None, timeout=None):
        self.calls.append((url, data))
        if self.status and (code := self.status.pop(0)) != 200:
            return FakeResponse({}, status=code)
        if url.endswith("esearch.fcgi"):
            return FakeResponse({"esearchresult": {"idlist": self.dois.get(data["term"], [])}})
        ids = data["id"].split(",")
        result = {"uids": ids}
        for i in ids:
            types, doi = self.types.get(i, (None, None))
            result[i] = {"error": "cannot get document summary"} if types is None else {
                "pubtype": types, "articleids": [{"idtype": "doi", "value": doi}] if doi else []}
        return FakeResponse({"result": result})


def client(**kw):
    return PubMedClient(email="me@example.com", session=FakeNCBI(**kw), delay=0)


def make(doi, title="T", pmid=None, design="other"):
    return curate.Paper(**{**vars(paper("A", doi)), "title": title, "pmid": pmid, "design": design})


@pytest.mark.parametrize("types, design", [
    (["Journal Article", "Meta-Analysis", "Systematic Review"], "meta_analysis"),
    (["Network Meta-Analysis", "Systematic Review"], "meta_analysis"),
    (["Systematic Review", "Review"], "systematic_review"),
    (["Journal Article", "Scoping Review"], "scoping_review"),
    (["Meta-Analysis", "Scoping Review"], "meta_analysis"),
    (["Randomized Controlled Trial", "Journal Article"], "rct"),
    (["Practice Guideline", "Review"], "position_stand"),
    (["Guideline"], "position_stand"),
    (["Consensus Development Conference"], "position_stand"),
    (["Journal Article", "Review"], "narrative_review"),
    (["Journal Article", "Research Support, Non-U.S. Gov't"], None),
    ([], None),
])
def test_pubmed_types_map_to_designs_best_evidence_first(types, design):
    assert pubmed_design(types) == design


def test_every_design_has_a_tier():
    names = [d for d, _ in curate.PUBMED_DESIGNS] + [d for _, d in curate.TITLE_DESIGNS + curate.DESIGN_TIERS]
    assert set(names) | {curate.DEFAULT_DESIGN} == set(curate.DESIGN_WEIGHTS)
    assert (curate.DESIGN_WEIGHTS["position_stand"], curate.DESIGN_WEIGHTS["narrative_review"]) == (0.6, 0.4)
    assert curate.DESIGN_WEIGHTS["scoping_review"] == 0.5
    assert set(design.ALLOWED) == set(curate.DESIGN_WEIGHTS)
    score = lambda d: curate.Scorer().score_all([make("d", design=d)])[0].score
    assert score("meta_analysis") - score("narrative_review") == pytest.approx(0.35 * 0.6)


@pytest.mark.parametrize("title, text, design", [
    ("Small doses of training: A Narrative Review", "We cite each meta-analysis and randomized trial.", "narrative_review"),
    ("College Position Stand. Training for adults", "Randomized trials were pooled.", "position_stand"),
    ("International consensus on training", "A systematic review informed it.", "position_stand"),
    ("Sets and strength: A Review", "Every meta-analysis agrees.", "narrative_review"),
    ("Sets and strength: A Scoping Review", "One meta-analysis exists.", "scoping_review"),
    ("Sets and strength: An Umbrella Review", "One meta-analysis exists.", "systematic_review"),
    ("Sets and strength: A Systematic Review and Meta-Analysis", "", "meta_analysis"),
    ("Sets and strength: A Systematic Review", "No meta-analysis was possible.", "systematic_review"),
    ("Effects of sets on strength", "In this meta-analysis we pooled trials.", "meta_analysis"),
    ("Effects of sets on strength", "Men were randomized to groups.", "rct"),
    ("Effects of sets on strength", "", "other"),
])
def test_keyword_fallback_lets_the_title_decide_first(title, text, design):
    assert keyword_design(title, f"{title} {text}") == design


@pytest.mark.parametrize("title, label", [
    ("Training: A Narrative Review", "narrative_review"), ("ABC Position Stand: Training", "position_stand"),
    ("A Consensus Statement on Training", "position_stand"), ("Is there a consensus on training?", None),
    ("Training: A Systematic Review and Narrative Review", "systematic_review"), ("Training: A Review", None),
    ("Sets: Systematic review and meta‐analysis", "meta_analysis"), ("Sets: An Umbrella Review", "systematic_review"),
    ("Sets: A Scoping Review", "scoping_review"), ("Sets: A Scoping Review and Meta-Analysis", "meta_analysis"),
    ("Dose: A Series of Meta-Regressions", "meta_analysis"), ("A randomized trial of sets", "rct"),
])
def test_title_design_reads_what_the_title_states(title, label):
    assert design.title_design(title) == label


def test_declared_title_beats_pubmed_which_beats_keywords():
    papers = [make("d1", "Sets: A Narrative Review", "1"), make("d2", "Position Stand. Sets", "2"),
              make("d3", "Sets and strength", "3", design="meta_analysis"), make("d4", "Sets", "4", design="cohort")]
    set_designs(papers, client(types={"1": (["Meta-Analysis", "Review"], "d1"), "2": (["Review"], None),
                                      "3": (["Randomized Controlled Trial"], "d3"), "4": (["Journal Article"], "d4")}), [])
    assert [(p.design, p.design_source) for p in papers] == [
        ("narrative_review", "title"), ("position_stand", "title"), ("rct", "pubmed"), ("cohort", "keyword")]
    assert papers[0].pubtypes == ["Meta-Analysis", "Review"]


# Marker counts as found in the stored text of the papers named (numbers only: tests hold no paper text).
BEHM_2017 = {"pooled": 1, "effect_size": 63, "random_effects": 3, "heterogeneity": 1, "search": 5, "randomized": 2}
ARNTZ_2022 = {"pooled": 1, "effect_size": 34, "random_effects": 1, "heterogeneity": 27, "prisma": 1, "search": 6}
LEA_2022 = {"effect_size": 16, "forest": 3, "random_effects": 6, "heterogeneity": 20, "prisma": 2, "search": 4}
GRNFELDT_2020 = {"effect_size": 3, "random_effects": 1, "heterogeneity": 2}  # abstract only
NUNES_2022 = {"effect_size": 43, "forest": 1, "heterogeneity": 17, "prisma": 2, "search": 12, "randomized": 9}
PALLARES_2021 = {"search": 4}  # abstract only
NARRATIVE_CITING_MAS = {"pooled": 2, "effect_size": 5, "forest": 1, "randomized": 3}  # schoenfeld_2021
SR_NOT_MA = {"pooled": 1, "effect_size": 11, "random_effects": 1, "heterogeneity": 6, "prisma": 2, "search": 8,
             "no_meta": 2}  # zouita_2023


def rule(title, pubtypes, counts, keyword="other"):
    ev = design.Evidence(design.title_design(title), pubmed_design(pubtypes), counts, keyword, "xml",
                         bool(design.TITLE_BROAD_SR.search(title)))
    decided = design.decide(ev)
    return decided, design.disagreeing(ev, decided[0])


@pytest.mark.parametrize("title, pubtypes, counts", [
    ("Strength vs Power Training: A Systematic Review and Meta-Analysis", ["Journal Article", "Review"], BEHM_2017),
    ("Plyometric Jump Training and Hypertrophy: A Systematic Review and Meta-Analysis",
     ["Journal Article", "Systematic Review"], ARNTZ_2022),
    ("Validity of RPE During Resistance Exercise: A Systematic Review and Meta-Analysis",
     ["Systematic Review", "Journal Article"], LEA_2022),
])
def test_the_three_known_wrong_papers_are_meta_analyses(title, pubtypes, counts):
    assert rule(title, pubtypes, counts)[0] == ("meta_analysis", "title")
    assert rule(title.split(":")[0], pubtypes, counts)[0] == ("meta_analysis", "markers")  # markers alone lift it too


@pytest.mark.parametrize("title, counts", [
    ("BFR vs heavy-load training on strength: Systematic review and meta‐analysis", GRNFELDT_2020),
    ("Effects of range of motion on adaptations: A systematic review and meta-analysis", PALLARES_2021),
    ("Systematic review and meta‐analysis of protein intake to support muscle mass", NUNES_2022),
])
def test_the_three_known_right_papers_stay_meta_analyses(title, counts):
    pubtypes = ["Journal Article", "Meta-Analysis", "Systematic Review"]
    assert rule(title, pubtypes, counts) == (("meta_analysis", "title"), [])
    assert rule("Effects of sets", pubtypes, counts)[0] == ("meta_analysis", "pubmed")


def test_declared_narrative_review_tagged_meta_analysis_by_pubmed_stays_narrative():
    assert rule("Minimalist Training: A Narrative Review", ["Meta-Analysis", "Review"], BEHM_2017) == \
        (("narrative_review", "title"), ["markers", "pubmed"])


def test_a_narrative_review_citing_forest_plots_is_not_lifted_and_a_review_that_did_not_pool_is_no_ma():
    assert rule("Loading recommendations", ["Journal Article", "Review"], NARRATIVE_CITING_MAS)[0] == \
        ("narrative_review", "pubmed")
    assert rule("Female athletes: A Systematic Review", ["Systematic Review"], SR_NOT_MA)[0] == \
        ("systematic_review", "title")
    assert rule("Youth strength: An Umbrella Review", ["Systematic Review"], LEA_2022)[0] == \
        ("systematic_review", "title")


def test_a_review_that_calls_itself_a_scoping_review_is_a_scoping_review():
    counts = {"self_scoping": 7, "effect_size": 15, "randomized": 2}  # granacher_2016
    assert rule("Youth athletes: A Conceptual Model", ["Review"], counts) == (("scoping_review", "markers"), [])
    assert rule("Youth athletes", ["Review"], {**counts, "self_narrative": 1})[0] == ("narrative_review", "pubmed")
    assert rule("Youth athletes", ["Review"], {**counts, "self_systematic": 9})[0] == ("systematic_review", "markers")
    assert rule("Youth athletes", ["Review"], {"self_systematic": 3})[0] == ("systematic_review", "markers")


@pytest.mark.parametrize("pubtypes, disagree", [([], []), (["Review"], []), (["Systematic Review"], ["pubmed"]),
                                               (["Scoping Review"], [])])
def test_a_scoping_review_title_is_a_scoping_review_and_never_lifted_to_meta_analysis(pubtypes, disagree):
    counts = {"self_scoping": 17, "prisma": 4, "search": 10, "effect_size": 7}  # granacher_2022
    title = "Balance training in youth: A Scoping Review"
    assert rule(title, pubtypes, counts) == (("scoping_review", "title"), disagree)
    assert rule("Balance training in youth: A Scoping Review", pubtypes, LEA_2022)[0] == ("scoping_review", "title")


def test_an_umbrella_review_stays_at_the_systematic_review_tier():
    assert rule("Youth strength: An Umbrella Review", ["Review"], {"search": 4})[0] == ("systematic_review", "title")
    assert rule("Youth strength", ["Review"], {"self_systematic": 2})[0] == ("systematic_review", "markers")
    assert design.count_markers("This umbrella review and our systematic review.")["self_systematic"] == 2
    assert design.count_markers("This umbrella review.")["self_scoping"] == 0


@pytest.mark.parametrize("title, pubtypes, counts, disagree", [
    ("Sets: A Systematic Review and Meta-Analysis", ["Meta-Analysis", "Systematic Review"], LEA_2022, []),
    ("Sets: A Systematic Review and Meta-Analysis", ["Systematic Review"], LEA_2022, ["pubmed"]),
    ("Sets: A Systematic Review", [], LEA_2022, ["title"]),
    ("Sets: A Systematic Review and Meta-Analysis", ["Review"], BEHM_2017, []),
    ("Sets: A Systematic Review and Meta-Analysis", ["Meta-Analysis"], PALLARES_2021, []),  # thin abstract
    ("Sets", ["Review"], {"search": 5}, ["markers"]),
    ("Sets", ["Randomized Controlled Trial"], {"randomized": 4}, []),
    ("ACSM Position Stand: Sets", ["Review"], {"search": 13, "randomized": 5}, []),
])
def test_conflict_flag_lists_the_sources_that_disagree(title, pubtypes, counts, disagree):
    assert rule(title, pubtypes, counts)[1] == disagree


def test_markers_are_counted_from_text():
    text = ("We pooled effect sizes with a random-effects model; see the forest plot. PRISMA was followed. "
            "This systematic review searched MEDLINE and Scopus. A meta-analysis was not possible for power. "
            "Participants were randomized; a non-randomized arm was excluded.")
    counts = design.count_markers(text)
    assert (counts["pooled"], counts["effect_size"], counts["random_effects"], counts["forest"]) == (1, 1, 1, 1)
    assert (counts["prisma"], counts["search"], counts["no_meta"], counts["randomized"]) == (1, 2, 1, 1)
    assert counts["self_systematic"] == 1 and counts["self_narrative"] == 0 and counts["self_scoping"] == 0
    assert design.count_markers("In this scoping review, our scoping review")["self_scoping"] == 2
    assert design.count_markers("No meta-analysis has examined RPE before.")["no_meta"] == 0


def test_set_designs_stores_evidence_and_conflict_and_calls_no_llm_by_default(monkeypatch):
    from src import config, design_llm
    assert config.DESIGN_LLM_TIEBREAK is False
    monkeypatch.setattr(design_llm.Tiebreaker, "__call__", lambda *a: pytest.fail("LLM called with tiebreak off"))
    p = make("d1", "Sets: A Systematic Review and Meta-Analysis", "1")
    set_designs([p], client(types={"1": (["Systematic Review"], "d1")}), [])
    assert (p.design, p.design_source, p.design_conflict) == ("meta_analysis", "title", True)
    assert p.design_evidence["disagree"] == ["pubmed"] and p.design_evidence["pubmed"] == "systematic_review"
    assert p.design_evidence["text_source"] == "openalex" and "counts" in p.design_evidence
    assert "llm" not in p.design_evidence


def test_a_hand_checked_override_still_beats_every_source(monkeypatch):
    assert "10.3389/fphys.2017.00423" not in curate.DESIGN_OVERRIDES  # behm_2017: the title rule catches it now
    monkeypatch.setattr(curate, "DESIGN_OVERRIDES", {"10.1/x": "rct"})
    p = make("https://doi.org/10.1/X", "Sets: A Systematic Review and Meta-Analysis", "1")
    set_designs([p], client(types={"1": (["Meta-Analysis"], "10.1/x")}), [])
    assert (p.design, p.design_source) == ("rct", "override")


def test_requests_are_batched_posts_with_tool_and_email():
    c = client(types={"1": (["Review"], "d1"), "2": (["Meta-Analysis"], "d2")})
    set_designs([make("d1", pmid="1"), make("d2", pmid="2")], c, [])
    (url, data), = c.session.calls
    assert url.endswith("esummary.fcgi") and data["id"] == "1,2"
    assert data["tool"] == "ScienceFit" and data["email"] == "me@example.com" and data["db"] == "pubmed"


def test_missing_pmid_is_looked_up_by_doi_for_manifest_papers_only():
    c = client(types={"9": (["Meta-Analysis"], "10.1/x")}, dois={'"10.1/x"[doi]': ["9"], '"10.1/two"[doi]': ["7", "8"]})
    known, ambiguous, fresh = (make(f"https://doi.org/10.1/{d}") for d in ("x", "two", "new"))
    set_designs([known, ambiguous, fresh], c, [{"doi": known.doi}, {"doi": ambiguous.doi}])
    assert (known.pmid, known.design) == ("9", "meta_analysis")
    assert ambiguous.pmid is None and fresh.pmid is None
    assert [d["term"] for u, d in c.session.calls if u.endswith("esearch.fcgi")] == ['"10.1/x"[doi]', '"10.1/two"[doi]']


def test_pmid_of_another_paper_or_unknown_pmid_is_dropped():
    wrong, unknown = make("https://doi.org/10.1/A", pmid="1", design="rct"), make("d2", pmid="2", design="rct")
    right = make("https://doi.org/10.1/B", pmid="3", design="rct")
    set_designs([wrong, unknown, right], client(types={"1": (["Review"], "10.1/other"), "3": (["Review"], "10.1/b")}), [])
    assert [(p.pmid, p.design) for p in (wrong, unknown, right)] == [(None, "rct"), (None, "rct"), ("3", "narrative_review")]


def test_cached_pubmed_types_are_reused_without_a_request():
    c, p = client(), make("d1", design="other")
    set_designs([p], c, [{"doi": "d1", "design_source": "pubmed", "pmid": "5", "pubtypes": ["Systematic Review"]}])
    assert (p.design, p.design_source, p.pmid, c.session.calls) == ("systematic_review", "pubmed", "5", [])


def test_retries_then_fails_without_exposing_the_email(monkeypatch):
    c = client(types={"1": (["Review"], None)}, status=[429, 500, 200])
    assert c.summaries(["1"])["1"]["pubtypes"] == ["Review"] and len(c.session.calls) == 3
    with pytest.raises(RuntimeError, match="PubMed HTTP 503") as e:
        client(status=[503] * 4).summaries(["1"])
    assert "example.com" not in str(e.value)
    broken = client()
    monkeypatch.setattr(broken.session, "post", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("email=me@example.com")))
    with pytest.raises(RuntimeError) as e:
        broken.summaries(["1"])
    assert "example.com" not in str(e.value) and e.value.__suppress_context__


def test_requests_are_spaced_at_under_three_per_second(monkeypatch):
    assert 1 / PubMedClient(email="", session=FakeNCBI()).delay < 3
    slept = []
    monkeypatch.setattr(curate.time, "sleep", slept.append)
    c = PubMedClient(email="", session=FakeNCBI(types={"1": (["Review"], None)}), delay=0.4)
    c.summaries(["1"]), c.summaries(["1"])
    assert slept[0] == 0.0 and 0.3 < slept[1] <= 0.4


def test_parser_reads_the_pmid_from_openalex():
    parse = curate.PaperParser().parse
    assert parse(raw_work("d", ids={"pmid": "https://pubmed.ncbi.nlm.nih.gov/123"})).pmid == "123"
    assert parse(raw_work("d")).pmid is None and "ids" in curate.FIELDS.split(",")


def test_curate_saves_pubmed_fields_and_keeps_the_manifest_when_pubmed_fails(tmp_path):
    path = tmp_path / "m.json"
    manifest.save([{"paper_id": "a_2020", "doi": "d1", "included": True}], path)
    before = path.read_text()
    works = FakeClient(known=[raw_work("d1", title="Resistance sets", ids={"pmid": "https://pubmed.ncbi.nlm.nih.gov/1"})])
    run = lambda pubmed: curate.curate([], download=False, search=False, client=works, pubmed=pubmed,
                                       papers_dir=tmp_path, manifest_path=path)
    with pytest.raises(RuntimeError):
        run(client(status=[500] * 4))
    assert path.read_text() == before
    run(client(types={"1": (["Meta-Analysis"], "d1")}))
    r = manifest.load(path)[0]
    assert (r["pmid"], r["pubtypes"], r["design"], r["design_source"]) == ("1", ["Meta-Analysis"], "meta_analysis", "pubmed")


@pytest.mark.parametrize("design, flags", [
    ("narrative_review", [True, True, True]), ("scoping_review", [True, True, True]),
    ("systematic_review", [False, False, True]), ("meta_analysis", [False, False, True])])
def test_every_chunk_of_a_narrative_or_scoping_review_is_secondhand(mem_store, design, flags):
    store = mem_store()
    store.add("a_2020", ["We found gains.", "12 3.4", "Doe et al. [6] reported gains."], {"title": "T", "design": design},
              ["results", "table", "discussion"])
    assert [h["secondhand"] for h in sorted(store.query("q"), key=lambda h: h["chunk_index"])] == flags
