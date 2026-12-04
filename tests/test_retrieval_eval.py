"""Retrieval eval: metrics, chunk → paper dedupe, anchors, sampling filters, gold-review parsing, the harness on fakes.
Offline: no LLM, no Qdrant, no models."""
import json
import math

import pytest

from src import config
from src import eval_questions as eq
from src import eval_replace as rp
from src import eval_retrieval as er
from src.llm import LLMError
from src.rag import RAG


# --- metrics (hand-computed) ---

def test_metrics_single_gold_paper():
    ranked = ["a", "b", "c", "d", "e", "f"]
    m = er.stage_metrics(ranked, {"c"})
    assert m == {"r@5": 1.0, "r@10": 1.0, "r@20": 1.0, "mrr": pytest.approx(1 / 3),
                 "ndcg@10": pytest.approx(1 / math.log2(4))}
    assert er.stage_metrics(ranked, {"f"})["r@5"] == 0.0 and er.stage_metrics(ranked, {"f"})["r@10"] == 1.0
    assert er.stage_metrics(ranked, {"zz"}) == {"r@5": 0.0, "r@10": 0.0, "r@20": 0.0, "mrr": 0.0, "ndcg@10": 0.0}


def test_metrics_multi_paper_gold():
    ranked, gold = ["a", "b", "c", "d", "e", "f", "g"], {"b", "e", "g"}
    assert er.recall_at(ranked, gold, 5) == pytest.approx(2 / 3)
    assert er.precision_at(ranked, gold, 5) == pytest.approx(2 / 5)
    assert er.f1_at(ranked, gold, 5) == pytest.approx(2 * 0.4 * (2 / 3) / (0.4 + 2 / 3))
    assert er.reciprocal_rank(ranked, gold) == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(6) + 1 / math.log2(8)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert er.ndcg_at(ranked, gold, 10) == pytest.approx(dcg / ideal)
    q = er.question_metrics({"dense": ranked, "reranked": ranked, "final": ["b", "x"]}, gold)
    assert q["reranked"]["p@5"] == pytest.approx(0.4) and "p@5" not in q["dense"]
    assert q["final"]["recall"] == pytest.approx(1 / 3)
    assert "p@5" not in er.question_metrics({"dense": [], "reranked": [], "final": []}, {"a"})["reranked"]


def test_summary_leaves_out_no_gold_but_counts_refusals():
    hit = er.question_metrics({"dense": ["a"], "reranked": ["a"], "final": ["a"]}, {"a"})
    miss = er.question_metrics({"dense": [], "reranked": [], "final": []}, {"a"})
    rows = [{"gold": ["a"], "refused": None, "metrics": hit},
            {"gold": ["a"], "refused": "off_topic", "metrics": miss},
            {"gold": [], "refused": "no_relevant", "metrics": None}]
    s = er.summarise(rows)
    assert s["n"] == 2 and s["refused"] == 2 and s["refused_off_topic"] == 1
    assert s["reranked"]["r@5"] == 0.5 and s["final"]["recall"] == 0.5 and "p@5" not in s["reranked"]


def test_chunks_dedupe_to_papers_in_rank_order():
    hits = [{"paper": p} for p in ("b", "a", "b", "c", "a")]
    assert er.papers_in_order(hits) == ["b", "a", "c"]


# --- anchors, positions, sampling ---

def test_anchor_format_round_trips_and_has_no_chunk_id():
    a = eq.anchor("schoenfeld_2017", "discussion", 0.5)
    assert a == "schoenfeld_2017#discussion@0.50"
    assert eq.parse_anchor(a) == ("schoenfeld_2017", "discussion", 0.5)
    with pytest.raises(ValueError):
        eq.parse_anchor("schoenfeld_2017::12")


def test_positions_are_relative_within_a_section():
    chunks = [{"paper": "p", "section": s, "chunk_index": i} for i, s in
              enumerate(["abstract", "methods", "methods", "methods", "results"])]
    eq.with_positions(chunks)
    assert [c["position"] for c in chunks] == [0.0, 0.0, 0.5, 1.0, 0.0]


def test_eligible_skips_tables_captions_references_and_short_chunks():
    prose = "Training to failure produced similar hypertrophy to non-failure training in trained men. " * 6
    assert eq.eligible({"section": "discussion", "text": prose})
    assert not eq.eligible({"section": "table", "text": prose})
    assert not eq.eligible({"section": "results", "text": "Figure 2. " + prose})
    assert not eq.eligible({"section": "discussion", "text": prose[:200]})
    refs = prose + " Sports Med. 2019;49(3):1-10. doi:10.1/x " + "J Appl Physiol 2018; 12:3."
    assert not eq.eligible({"section": "unknown", "text": refs})
    assert not eq.eligible({"section": "results", "text": "12.3 ± 4.5 0.81 (0.2–1.1) " * 30})


def test_questions_pointing_at_the_paper_are_caught():
    assert eq.points_at_paper("What did this study find about creatine?")
    assert eq.points_at_paper("Did the authors see more muscle growth?")
    assert eq.points_at_paper("Does Schoenfeld say heavy loads are best?", "Brad J. Schoenfeld")
    assert not eq.points_at_paper("Do heavy or light weights build more muscle?", "Brad J. Schoenfeld")


def test_quotas_are_proportional_with_a_minimum_and_sum_to_n():
    q = eq.quotas({("xml", "ma"): 33, ("abstract", "ma"): 24, ("xml", "ps"): 1, ("abstract", "rct"): 1}, n=40,
                  total_papers=59)
    assert sum(q.values()) == 40 and q[("xml", "ps")] == 1 and q[("abstract", "rct")] == 1
    assert q[("xml", "ma")] > q[("abstract", "ma")]
    assert all(v <= 2 * c for v, c in zip(q.values(), (33, 24, 1, 1)))


def test_split_is_fixed_by_seed():
    ids = [f"G{i:03d}" for i in range(1, 81)]
    a, b = eq.split_ids(ids), eq.split_ids(list(reversed(ids)))
    assert a == b and sum(v == "tuning" for v in a.values()) == 60


def test_generate_drops_questions_that_point_at_the_paper_and_resamples(tmp_path):
    prose = "Higher protein intake increased lean mass gains during resistance training in adults. " * 6
    chunks = eq.with_positions([{"paper": f"p{i}_2020", "chunk_index": j, "section": "discussion", "text": f"{prose} ({i}, {j})",
                                 "text_source": "xml", "design": "rct", "title": "T", "first_author": "Ann Lee"}
                                for i in range(3) for j in range(2)])

    class Fake:
        model, extra_params, n = "fake", {}, 0

        def generate(self, system, prompt):
            self.n += 1
            if system == eq.ASK_SYSTEM:
                return "What did this study find?" if self.n == 1 else "Does more protein help muscle gain?"
            return prompt.split("Question: ")[1].split("\n")[0]

    rows, stats = eq.generate(chunks, eq.CachedLLM(Fake(), path=tmp_path / "c.json"), n=3)
    assert len(rows) == 3 and stats["dropped"] == 1
    assert all(r["anchor"] == eq.anchor(r["paper_id"], r["section"], r["position"]) for r in rows)
    assert set(rows[0]) == {"id", "question", "paper_id", "section", "position", "text_source", "design", "anchor",
                            "split"}
    assert "text" not in json.dumps(rows).replace("text_source", "")


def test_llm_cache_reuses_outputs_and_stops_on_quota(tmp_path):
    class Fake:
        model, extra_params, calls, last_usage = "m", {}, 0, {"total_tokens": 7}

        def generate(self, system, prompt):
            self.calls += 1
            if prompt == "quota":
                raise LLMError("LLM m: HTTP 429: rate limit")
            return "out"

    fake = Fake()
    llm = eq.CachedLLM(fake, path=tmp_path / "c.json")
    assert llm.generate("s", "p") == "out" and llm.generate("s", "p") == "out" and fake.calls == 1
    assert eq.CachedLLM(fake, path=tmp_path / "c.json").generate("s", "p") == "out" and fake.calls == 1
    with pytest.raises(eq.QuotaSpent):
        llm.generate("s", "quota")


# --- gold review ---

REVIEW = """# Gold review

## R1: Low or high reps?

- [x] schoenfeld_2017 — Strength and hypertrophy adaptations — loads compared
- [ ] grgic_2018b — Rest intervals — not about reps
- [X] lopez_2021 — Low vs high load — direct comparison

## R2: Sets in a cut?

- [ ] helms_2014 — Contest prep — partly

## Spot check (generated questions)

- G001: Do heavier weights build more strength?
  - source: schoenfeld_2017 — Title
  - verdict: ok
- G002: Is protein timing important?
  - source: x_2020 — Title
  - verdict: bad: answer is in a different paper
- G003: Q?
  - source: y_2020 — Title
  - verdict: ok / bad:
"""


def test_gold_review_parsing_ticks_no_gold_and_spot_check():
    gold, spot = eq.parse_review(REVIEW)
    assert gold == {"R1": ["schoenfeld_2017", "lopez_2021"], "R2": []}
    assert spot == {"G001": {"verdict": "ok", "note": ""},
                    "G002": {"verdict": "bad", "note": "answer is in a different paper"},
                    "G003": {"verdict": "unfilled", "note": ""}}
    rows = eq.apply_review([{"id": "R1", "question": "a"}, {"id": "R2", "question": "b"}], gold)
    assert rows[0]["gold"] == ["schoenfeld_2017", "lopez_2021"] and not rows[0]["no_gold"]
    assert rows[1] == {"id": "R2", "question": "b", "gold": [], "no_gold": True, "split": "real"}


def test_review_file_lists_titles_and_reasons_but_no_abstracts():
    papers = {"a_2020": {"title": "Paper A"}, "b_2021": {"title": "Paper B"}}
    text = eq.write_review([{"id": "R1", "question": "Q1?"}], {"R1": [{"paper_id": "a_2020", "reason": "fits"}]},
                           papers, [{"id": "G001", "question": "Q?", "paper_id": "b_2021"}])
    assert "- [ ] a_2020 — Paper A — fits" in text and "verdict: ok / bad:" in text
    gold, spot = eq.parse_review(text)
    assert gold == {"R1": []} and spot["G001"]["verdict"] == "unfilled"


def test_real_set_is_word_for_word():
    rows = eq.real_rows()
    assert [r["id"] for r in rows] == [f"R{i}" for i in range(1, 11)]
    assert rows[9]["question"] == ("Is tricep overhead extension better than tricep pushdown to train my long head "
                                   "of triceps?")


def test_candidates_keep_listed_papers_only_and_best_strength_first(tmp_path):
    class Fake:
        model, extra_params = "m", {}

        def generate(self, system, prompt):
            return 'Here: {"R1": [{"paper_id": "a_2020", "strength": 1, "reason": "partly"},' \
                   '{"paper_id": "made_up_2020", "strength": 3, "reason": "x"},' \
                   '{"paper_id": "b_2021", "strength": 3, "reason": "direct"}]}'

    papers = {"a_2020": {"title": "A"}, "b_2021": {"title": "B"}}
    out = eq.propose_candidates([{"id": "R1", "question": "q"}], papers, {}, eq.CachedLLM(Fake(), tmp_path / "c.json"))
    assert [c["paper_id"] for c in out["R1"]] == ["b_2021", "a_2020"]


# --- harness on fakes ---

class FakeStore:
    def __init__(self, hits):
        self.hits, self.calls = hits, 0

    def query(self, question, k=20, mode="dense"):
        self.calls += 1
        return [dict(h) for h in self.hits]


class FakeReranker:
    def __init__(self, by_paper):
        self.by_paper, self.calls = by_paper, 0

    def score(self, question, passages):
        self.calls += 1
        return [next(v for p, v in self.by_paper.items() if p in text) for text in passages]


def chunk(paper, i, section="results", score=0.5):
    return {"paper": paper, "chunk_index": i, "section": section, "score": score, "title": f"title {paper}",
            "text": f"text of {paper} #{i}"}


def test_retrieve_keeps_every_stage_and_ask_uses_it():
    pool = [chunk("a_2020", 0), chunk("a_2020", 1), chunk("b_2020", 0), chunk("c_2020", 0)]
    rag = RAG(FakeStore(pool), FakeReranker({"a_2020": -1.0, "b_2020": 3.0, "c_2020": -9.0}), generate=None)
    res = rag.retrieve("how many sets for hypertrophy")
    assert er.papers_in_order(res["pool"]) == ["a_2020", "b_2020", "c_2020"]
    assert er.papers_in_order(res["reranked"]) == ["b_2020", "a_2020", "c_2020"]
    assert er.papers_in_order(res["hits"]) == ["b_2020", "a_2020"] and res["refused"] is None
    assert rag.retrieve("hi")["refused"] == "off_topic"


def test_evaluate_scores_stages_applies_overrides_and_restores_config():
    pool = [chunk("a_2020", 0, "introduction"), chunk("b_2020", 0)]
    store = er.CachedStore(FakeStore(pool))
    reranker = er.CachedReranker(FakeReranker({"a_2020": 2.0, "b_2020": 1.0}))
    rag = RAG(store, reranker, generate=None)
    qs = [{"id": "G001", "split": "tuning", "question": "sets for muscle growth", "gold": ["a_2020"],
           "text_source": "xml", "design": "rct"},
          {"id": "G002", "split": "tuning", "question": "hi", "gold": ["a_2020"], "text_source": "xml",
           "design": "rct"}]
    base = er.evaluate(rag, qs, {"set": {}})
    assert base[0]["reranked"] == ["b_2020", "a_2020"]  # intro penalty 2.0 drops a below b
    assert base[0]["metrics"]["reranked"]["mrr"] == 0.5 and base[0]["metrics"]["dense"]["mrr"] == 1.0
    assert base[1]["refused"] == "off_topic" and base[1]["metrics"]["dense"]["r@20"] == 0.0
    no_intro = er.evaluate(rag, qs, {"set": {"INTRO_PENALTY": 0.0}})
    assert no_intro[0]["reranked"] == ["a_2020", "b_2020"] and config.INTRO_PENALTY == 2.0
    assert store.store.calls == 1 and reranker.reranker.calls == 1  # pool and logits cached across configs
    no_rr = er.evaluate(RAG(store, er.OrderReranker(), generate=None), qs[:1],
                        {"set": {"QUALITY_WEIGHT": 0.0, "INTRO_PENALTY": 0.0, "MIN_RERANK_SCORE": 0.0}})
    assert no_rr[0]["reranked"] == ["a_2020", "b_2020"]


def test_overrides_reject_unknown_knobs_and_duplicate_configs_share_a_key():
    with pytest.raises(ValueError):
        with er.overrides({"TOP_K": 3}):
            pass
    v = {x["name"]: x for x in er.variants()}
    assert er.config_key(v["CANDIDATE_PER_PAPER = 4"]) == er.config_key(v["baseline"])
    assert er.config_key(v["no intro penalty"]) == er.config_key(v["INTRO_PENALTY x0 = 0.0"])
    assert er.config_key(v["MAX_CHUNKS_PER_PAPER = none"]) != er.config_key(v["baseline"])
    assert {"bge-reranker-base", "no reranker", "MIN_RERANK_SCORE x2 = 0.2"} <= set(v)


def test_results_are_tagged_corpus_v1_and_hold_no_text():
    pool = [chunk("a_2020", 0), chunk("b_2020", 0)]
    rag = RAG(FakeStore(pool), FakeReranker({"a_2020": 2.0, "b_2020": 1.0}), generate=None)
    q = [{"id": "G001", "split": "tuning", "question": "sets for muscle", "gold": ["a_2020"], "text_source": "xml",
          "design": "rct"}]
    real = [{"id": "R1", "split": "real", "question": "reps for size", "gold": []}]
    rows, real_rows = er.evaluate(rag, q, {"set": {}}), er.evaluate(rag, real, {"set": {}})
    run = {"timestamp": "t", "collection": "c", "chunks": 2, "defaults": {}, "rerankers": {},
           "variants": [{"name": "baseline", "group": "baseline", "rows": rows, "real_rows": real_rows,
                         "summary": er.breakdown(rows), "real": er.summarise(real_rows)}]}
    md = er.render(run, None, {"ok": 7, "bad": 1, "unfilled": 0, "items": {"G002": {"verdict": "bad", "note": "n"}}})
    assert md.startswith("# Retrieval eval: corpus v1") and "**real set**" in md and "Corpus gaps" in md
    assert "R1: title a_2020; title b_2020" in md and "ok 7, bad 1" in md and "text of" not in md


# --- B13: replacing unsuitable generated questions ---

def q_row(qid, section, question="Does lifting heavy build muscle?", paper="a_2020", split="tuning"):
    return {"id": qid, "question": question, "paper_id": paper, "section": section, "position": 0.5,
            "text_source": "xml", "design": "rct", "anchor": eq.anchor(paper, section, 0.5), "split": split}


def test_replace_reason_flags_sections_methods_wording_and_reading_list():
    assert rp.replace_reason(q_row("G001", "methods")) == "anchored in methods"
    assert rp.replace_reason(q_row("G002", "introduction")) == "anchored in introduction"
    assert rp.replace_reason(q_row("G003", "unknown")) == "anchored in unknown"
    assert "statistics" in rp.replace_reason(q_row("G004", "results", "Which effect sizes count as large?"))
    assert "statistics" in rp.replace_reason(q_row("G005", "abstract", "Which age groups were in the studies?"))
    assert rp.replace_reason(q_row("G070", "discussion")) == rp.BY_READING["G070"]
    assert rp.replace_reason(q_row("G006", "discussion")) is None


def test_replace_all_keeps_id_split_stratum_and_per_paper_cap(tmp_path):
    prose = "Heavier loads increased strength gains more than lighter loads in trained adults. " * 6
    chunks = eq.with_positions([{"paper": p, "chunk_index": j, "section": s, "text": f"{prose} ({p}, {j})",
                                 "text_source": "xml", "design": d, "title": "T", "first_author": "Ann Lee"}
                                for p, d in (("b_2020", "rct"), ("c_2020", "rct"), ("m_2020", "meta_analysis"))
                                for j, s in enumerate(("methods", "results", "discussion"))])
    rows = [q_row("G001", "methods", paper="b_2020", split="heldout"), q_row("G002", "results", paper="b_2020"),
            q_row("G003", "results", paper="b_2020")]

    class Fake:
        model, extra_params, n = "fake", {}, 0

        def generate(self, system, prompt):
            self.n += 1
            if system == eq.ASK_SYSTEM:
                return "Which effect sizes were pooled?" if self.n == 1 else "Do heavy loads build more strength?"
            return prompt.split("Question: ")[1].split("\n")[0]

    new, log, dropped = rp.replace_all(rows, chunks, eq.CachedLLM(Fake(), path=tmp_path / "c.json"))
    assert dropped == 1 and [x["id"] for x in log] == ["G001"]
    fresh = new[0]
    assert fresh["id"] == "G001" and fresh["split"] == "heldout"
    assert fresh["paper_id"] == "c_2020"  # b_2020 already has 2 kept questions; m_2020 is another stratum
    assert fresh["section"] in rp.KEEP_SECTIONS and (fresh["text_source"], fresh["design"]) == ("xml", "rct")
    assert new[1:] == rows[1:]


def test_replaced_spot_check_items_keep_their_verdict_and_show_in_results():
    spot = eq.mark_replaced({"G001": {"verdict": "bad", "note": "off topic"}, "G002": {"verdict": "ok", "note": ""}},
                            {"G001"})
    assert spot["G001"] == {"verdict": "bad", "note": "off topic", "replaced": True}
    assert spot["G002"]["replaced"] is False
    text = "\n".join(er.spot_lines({"ok": 1, "bad": 1, "unfilled": 0, "items": spot}))
    assert "Replaced under B13" in text and "G001 (bad)" in text and "G001: off topic" in text
