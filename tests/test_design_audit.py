"""Design audit (conflict list, ingest warning), offline redesign, the LLM tiebreaker and the labelled set. No network:
the LLM is a fake client; text is synthetic."""
import csv
import json

import pytest

from src import curate, design_llm, eval_design, ingest
from src.design_llm import Query, Tiebreaker
from src.llm import LLMError


def record(pid, title, pubtypes, design="systematic_review", included=True, **kw):
    return {"paper_id": pid, "openalex_id": f"W{pid}", "doi": f"10.1/{pid}", "title": title, "first_author": "A",
            "year": 2020, "journal": "Sports Medicine", "citations": 10, "citations_per_year": 2.0, "design": design,
            "design_source": "pubmed", "is_oa": True, "pdf_url": None, "retracted": False, "included": included,
            "pmid": "1", "pubtypes": pubtypes, "text_source": "abstract", "score": 0.5, **kw}


@pytest.fixture
def dirs(tmp_path):
    (tmp_path / "abstracts").mkdir()
    return {"papers_dir": tmp_path, "xml_dir": tmp_path, "abstracts_dir": tmp_path / "abstracts"}


def abstract(dirs, pid, text):
    (dirs["abstracts_dir"] / f"{pid}.txt").write_text(text)


MA_TEXT = ("We pooled effect sizes in a random-effects model and show a forest plot. Pooled effect sizes favoured "
           "training. PRISMA was followed; MEDLINE and Scopus were searched.")


class FakeLLM:
    def __init__(self, answers):
        self.answers, self.calls, self.model, self.last_usage = list(answers), [], "fake-model", {}

    def generate(self, system, prompt):
        self.calls.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        self.last_usage = {"total_tokens": 100}
        return answer


def tiebreaker(tmp_path, answers, **kw):
    return Tiebreaker(client=FakeLLM(answers), cache_path=tmp_path / "design_llm.json", **kw)


QUERY = Query("a_2020", "Sets", "Synthetic abstract.", "Synthetic methods.")


# --- audit ---

def test_redesign_fixes_labels_rescores_and_keeps_included_flags(dirs):
    records = [record("ma_2020", "Sets: A Systematic Review and Meta-Analysis", ["Systematic Review"]),
               record("rv_2020", "Loads", ["Review"], design="narrative_review"),
               record("out_2020", "Rest: A Meta-Analysis", ["Review"], design="narrative_review", included=False)]
    abstract(dirs, "ma_2020", MA_TEXT)
    abstract(dirs, "rv_2020", "A plain synthetic overview of loading.")
    changes = curate.redesign(records, dirs)
    assert [(c.paper_id, c.old, c.new, c.source) for c in changes] == [
        ("ma_2020", "systematic_review", "meta_analysis", "title"), ("out_2020", "narrative_review", "meta_analysis", "title")]
    as_sr = curate.Scorer()._score(curate.paper_of({**records[0], "design": "systematic_review"}))
    assert changes[0].new_score == records[0]["score"] == pytest.approx(as_sr + 0.35 * 0.1, abs=1e-4)
    assert [r["included"] for r in records] == [True, True, False]
    assert records[0]["design_conflict"] is True and records[0]["design_evidence"]["disagree"] == ["pubmed"]
    assert records[0]["design_evidence"]["counts"]["forest"] == 1 and records[1]["design_conflict"] is False
    assert records[1]["design"] == "narrative_review"


def test_redesign_turns_a_review_that_calls_itself_a_scoping_review_into_one(dirs):
    records = [record("sc_2016", "Youth athletes: A Conceptual Model", ["Review"], design="systematic_review")]
    abstract(dirs, "sc_2016", "This scoping review maps training studies. Our scoping review found gaps.")
    changes = curate.redesign(records, dirs)
    assert [(c.old, c.new, c.source) for c in changes] == [("systematic_review", "scoping_review", "markers")]
    as_narrative = curate.Scorer()._score(curate.paper_of({**records[0], "design": "narrative_review"}))
    assert records[0]["score"] == pytest.approx(as_narrative + 0.35 * 0.1, abs=1e-4)
    assert records[0]["design_conflict"] is False


def test_conflict_list_and_csv_hold_ids_and_sources_only(dirs, tmp_path, capsys):
    records = [record("ma_2020", "Sets: A Systematic Review and Meta-Analysis", ["Systematic Review"]),
               record("ok_2020", "Sets: A Meta-Analysis", ["Meta-Analysis"])]
    abstract(dirs, "ma_2020", MA_TEXT)
    curate.redesign(records, dirs)
    rows = curate.design_report(records, tmp_path / "conflicts.csv")
    assert [r["paper_id"] for r in rows] == ["ma_2020"] and "ma_2020" in capsys.readouterr().out
    with (tmp_path / "conflicts.csv").open() as f:
        saved = list(csv.DictReader(f))
    assert saved[0]["disagree"] == "pubmed" and saved[0]["pubmed_says"] == "systematic_review"
    assert set(saved[0]) == set(curate.CONFLICT_COLUMNS) and "title" not in saved[0]
    assert "pooled" not in (tmp_path / "conflicts.csv").read_text()


def test_ingest_warns_about_flagged_included_papers_and_never_blocks():
    flagged = record("a_2020", "T", [], design_conflict=True, design_evidence={"disagree": ["pubmed"]})
    quiet = record("b_2020", "T", [], design_conflict=False)
    out_flagged = record("c_2020", "T", [], included=False, design_conflict=True)
    assert ingest.design_warnings([flagged, quiet, out_flagged]) == [
        "  a_2020: systematic_review (pubmed); disagree: pubmed"]


class FakeChecker:
    def __init__(self, live):
        self.stats = dict.fromkeys(("labelled", "cache_hits", "unparseable", "not_labelled", "tokens"), 0)
        self.stopped = None

    def tokens_today(self):
        return 0


def test_curate_main_writes_the_audit_after_a_run(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(curate, "design_report", lambda records, *a: seen.append(records))
    monkeypatch.setattr(curate, "curate", lambda *a, **k: [])
    monkeypatch.setattr("src.scope_check.ScopeChecker", FakeChecker)
    monkeypatch.setattr("sys.argv", ["curate", "--no-download"])
    curate.main()
    assert seen == [[]]


# --- LLM tiebreaker ---

def test_tiebreak_is_off_by_default_and_only_asked_for_flagged_papers(dirs, tmp_path):
    assert curate.config.DESIGN_LLM_TIEBREAK is False
    tb = tiebreaker(tmp_path, ['{"design": "systematic_review", "reason": "no pooling"}'])
    records = [record("ma_2020", "Sets: A Systematic Review and Meta-Analysis", ["Systematic Review"]),
               record("ok_2020", "Sets: A Meta-Analysis", ["Meta-Analysis"])]
    abstract(dirs, "ma_2020", MA_TEXT)
    curate.redesign(records, dirs, tiebreak=tb)
    assert len(tb.client.calls) == 1 and "TITLE: Sets: A Systematic Review" in tb.client.calls[0]
    assert (records[0]["design"], records[0]["design_source"]) == ("systematic_review", "llm")
    assert records[0]["design_evidence"]["rule"] == "meta_analysis"
    assert records[0]["design_evidence"]["llm"] == {"design": "systematic_review", "reason": "no pooling"}


@pytest.mark.parametrize("answer", ["not json", '{"design": "case_series", "reason": "x"}', '{"reason": "x"}', "[]"])
def test_invalid_answers_are_ignored_and_cached(tmp_path, answer):
    tb = tiebreaker(tmp_path, [answer])
    assert tb(QUERY) is None and tb.stats["invalid"] == 1
    assert tb(QUERY) is None and len(tb.client.calls) == 1  # cached: no second call


def test_a_cache_hit_makes_no_call_and_a_new_prompt_is_a_miss(tmp_path):
    tb = tiebreaker(tmp_path, ['{"design": "Meta_Analysis", "reason": "pools"}'])
    assert tb(QUERY) == {"design": "meta_analysis", "reason": "pools"}
    again = Tiebreaker(client=FakeLLM([]), cache_path=tmp_path / "design_llm.json", live=False)
    assert again(QUERY) == {"design": "meta_analysis", "reason": "pools"} and again.client.calls == []
    assert again.stats == {"calls": 0, "cache_hits": 1, "invalid": 0, "tokens": 0, "skipped": 0}
    changed = Query("a_2020", "Sets", "Other abstract.", "Synthetic methods.")
    assert changed.key() != QUERY.key() and again(changed) is None  # not cached, cache-only → skipped
    saved = json.loads((tmp_path / "design_llm.json").read_text())
    assert list(saved["items"]) == [QUERY.key()] and saved["items"][QUERY.key()]["tokens"] == 100


def test_rate_limit_stops_the_tiebreaker_and_the_cap_holds(tmp_path):
    tb = tiebreaker(tmp_path, [LLMError("LLM fake: HTTP 429, daily quota")])
    assert tb(QUERY) is None and tb.stopped and tb(Query("b", "T", "", "")) is None
    assert len(tb.client.calls) == 1
    capped = tiebreaker(tmp_path / "c", ['{"design": "rct", "reason": "r"}'] * 3, max_calls=2)
    for pid in "abc":
        capped(Query(pid, "T", "", ""))
    assert len(capped.client.calls) == 2 and capped.stats["skipped"] == 1
    with pytest.raises(LLMError):
        tiebreaker(tmp_path / "d", [LLMError("LLM fake: HTTP 500")])(QUERY)


def test_live_false_reads_the_cache_only(tmp_path):
    tb = Tiebreaker(client=FakeLLM([]), cache_path=tmp_path / "x.json", live=False)
    assert tb(QUERY) is None and tb.client.calls == [] and tb.stats["skipped"] == 1


def test_prompt_caps_the_excerpts():
    long = Query("a", "T", "a" * 5000, "m" * 5000).prompt()
    assert long.count("a" * design_llm.MAX_ABSTRACT) == 1 and "a" * (design_llm.MAX_ABSTRACT + 1) not in long
    assert "m" * (design_llm.MAX_METHODS + 1) not in long


# --- labelled set (DL4) ---

def test_the_labelled_set_loads_and_holds_no_paper_text():
    labels = eval_design.load_labels()
    assert len(labels) == 100 and len({lab.paper_id for lab in labels}) == 100
    assert {lab.status for lab in labels} == {"clear", "unclear"}
    assert all(lab.confirmation == ("confirmed" if lab.status == "unclear" else "") for lab in labels)
    granacher = next(lab for lab in labels if lab.paper_id == "granacher_2016")
    assert (granacher.label, granacher.status, granacher.confirmation) == ("scoping_review", "unclear", "confirmed")
    assert all(lab.label in design_llm.ALLOWED and lab.today in design_llm.ALLOWED for lab in labels)
    assert all(len(lab.evidence) < 400 and len(lab.note) < 300 for lab in labels)


def test_accuracy_of_todays_labels_and_of_the_rule_on_the_set():
    labels = eval_design.load_labels()
    today = eval_design.accuracy(labels, {lab.paper_id: lab.today for lab in labels})
    rule = eval_design.accuracy(labels, eval_design.rule_on_labels(labels))
    assert (today["clear"]["correct"], today["clear"]["total"]) == (89, 92)
    assert set(today["clear"]["wrong"]) == {"arntz_2022", "lea_2022", "granacher_2022"}
    assert set(today["unclear"]["wrong"]) == {"bazvalle_2022", "granacher_2016"}
    assert (rule["clear"]["correct"], rule["unclear"]["correct"]) == (92, 8)


def test_refresh_reads_the_inputs_again_and_keeps_labels_and_confirmations(dirs):
    records = [record("sc_2016", "Youth athletes", ["Review"], design="narrative_review")]
    abstract(dirs, "sc_2016", "This scoping review maps studies. Our scoping review found gaps.")
    old = eval_design.Label("sc_2016", "scoping_review", "unclear", "confirmed", "narrative_review", "",
                            "narrative_review", "other", "", json.dumps({"self_systematic": 2}), "xml", "", "checked")
    new, = eval_design.refresh([old], records, dirs)
    assert (new.label, new.status, new.confirmation, new.today, new.note) == (
        "scoping_review", "unclear", "confirmed", "narrative_review", "checked")
    assert json.loads(new.counts)["self_scoping"] == 2 and new.text_source == "abstract"
    assert eval_design.rule_on_labels([new]) == {"sc_2016": "scoping_review"}


def test_compare_counts_fixed_broken_and_changed():
    labels = [eval_design.Label(p, lab, "clear", "", lab, "", "", "other", "", "{}", "xml", "")
              for p, lab in (("a", "rct"), ("b", "rct"), ("c", "rct"), ("d", "rct"))]
    rows = eval_design.compare(labels, {"a": "other", "b": "rct", "c": "other", "d": "rct"},
                               {"a": "rct", "b": "other", "c": "cohort", "d": "rct"})
    assert [(r["paper_id"], r["kind"]) for r in rows] == [("a", "fixed"), ("b", "broke"), ("c", "changed")]
