"""Coverage eval (src/eval_coverage.py): variants, the cached rewrite client's timeout rule, summaries, and the
committed files (buckets, notes, results, corpus v2 topics) hold no sealed question text. No network, no models."""
import json

import pytest

from src import config
from src import eval_coverage as ec
from src.llm import LLMError

COMMITTED = (ec.BUCKETS, ec.NOTES, ec.RESULTS, config.ROOT / "docs" / "corpus-v2-topics.md")


def test_variants_are_the_task_list():
    names = [v.name for v in ec.variants()]
    assert names[:3] == ["base", "a", "b"] and {"c0.05", "c0.03", "c0.02", "c0.01", "a+b", "a+c0.01"} <= set(names)
    assert ec.variant_named("base").settings() == {}
    assert ec.variant_named("a+b").settings() == {"REWRITE_ENABLED": True, "MIN_SEARCH_SCORE": 0.75,
                                                  "MIN_FALLBACK_RERANK": 0.001}
    with pytest.raises(SystemExit):
        ec.variant_named("nope")


class FakeCached:
    def __init__(self, latency_ms, cached=False):
        self.last = {"latency_ms": latency_ms, "cached": cached, "usage": {"prompt_tokens": 9}}
        self.calls = 0

    def generate(self, system, prompt):
        return "resistance training"


@pytest.mark.parametrize("latency, cached, raises, usage", [(300, False, False, {"prompt_tokens": 9}),
                                                            (300, True, False, {}),
                                                            (6000, False, True, {"prompt_tokens": 9})])
def test_cached_rewrite_client_counts_a_slow_reply_as_a_timeout(latency, cached, raises, usage):
    client = ec.CachedRewriteClient.__new__(ec.CachedRewriteClient)
    client.cached, client.model, client.last_usage = FakeCached(latency, cached), "fake", {}
    if raises:
        with pytest.raises(LLMError, match="timeout"):
            client.generate("s", "q")
    else:
        assert client.generate("s", "q") == "resistance training"
    assert client.last_usage == usage


def run(name, refused: dict) -> dict:
    sets = {s: [{"id": i, "refused": r, "r5": 1.0 if s == "tuning" else None,
                 "recall": 1.0 if s == "tuning" and not r else (0.0 if s == "tuning" else None),
                 "rewrite_error": None} for i, r in ids.items()] for s, ids in refused.items()}
    return {"name": name, "rows": sets}


def test_newly_and_summary():
    shape = {"rf": {"RF01": "off_topic"}, "uncovered": {"R4": "no_relevant"}, "3b": {"R12": "no_relevant"},
             "sealed": {"F22": "no_relevant"}, "tuning": {"G1": None, "G2": "no_relevant"}}
    base = run("base", shape)
    looser = run("c", {**shape, "3b": {"R12": None}, "sealed": {"F22": None}, "tuning": {"G1": None, "G2": None}})
    assert ec.newly(base, looser) == {"rf": [], "uncovered": [], "3b": ["R12"], "sealed": ["F22"], "tuning": ["G2"]}
    s = ec.summarise(looser)
    assert s["rf_refused"] == 1 and s["3b_false_refusals_reached"] == ["R12"] and s["sealed_by_bucket"]["near_miss"] == 1
    assert s["tuning"] == {"n": 2, "reached": 2, "r5": 1.0, "final": 1.0}


def test_buckets_file_rules():
    rows = json.loads(ec.BUCKETS.read_text())["rows"]
    assert len(rows) == 36 and sum(r["set"] == "sealed" for r in rows) == 26 and sum(r["set"] == "3b" for r in rows) == 10
    assert {r["bucket"] for r in rows} <= set(ec.BUCKET_ORDER)
    assert all(len(r["topic"].split()) <= 10 for r in rows)
    assert not any(r["bucket"] == "topic_missing" for r in rows if r["set"] == "3b")  # scorable: gold exists


@pytest.mark.parametrize("path", COMMITTED, ids=lambda p: p.name)
def test_committed_files_hold_no_sealed_question_text(path):
    sealed = [json.loads(line)["question"] for line in (config.ROOT / "evals" / "answer" / "fresh_questions.jsonl")
              .read_text().splitlines() if line.strip()]
    text = path.read_text(encoding="utf-8").lower()
    assert not [q for q in sealed if q.lower().strip(" ?") in text]
