"""Chunking comparison: question-set tags, winner rule (v2 only with >= 35 scorable), flags, held-out once."""
import pytest

from src import config
from src import eval_chunks as ec


def summary(r5: float, mrr: float, n: int = 60) -> dict:
    stage = {"r@5": r5, "r@10": r5, "r@20": r5, "mrr": mrr, "ndcg@10": mrr}
    return {"n": n, "refused": 0, "dense": stage, "reranked": stage, "final": {"recall": r5}}


def run(tuning: tuple, v2: tuple, v2_n: int = 26) -> dict:
    sets = {"tuning": summary(*tuning), "v1": summary(0.5, 0.5, 6), "v2": summary(*v2, n=v2_n),
            "v2_new": summary(*v2, n=v2_n - 6)}
    return {"chunks": 100, "sets": {k: {"summary": v} for k, v in sets.items()}}


def test_winner_uses_the_60_only_when_v2_has_too_few_scorable_and_flags_v2_losers():
    runs = {"baseline": run((0.5, 0.5), (0.5, 0.5)), "para250": run((0.6, 0.6), (0.3, 0.3)),
            "para350": run((0.55, 0.5), (0.6, 0.6))}
    w = ec.pick_winner(runs)
    assert w == {"winner": "para250", "v2_counts": False, "v2_scorable": 26, "flags": ["para250"]}


def test_v2_counts_toward_the_winner_with_enough_scorable_questions():
    runs = {"baseline": run((0.5, 0.5), (0.5, 0.5), 40), "para250": run((0.6, 0.6), (0.1, 0.1), 40),
            "para350": run((0.55, 0.5), (0.6, 0.6), 40)}
    assert ec.pick_winner(runs)["winner"] == "para350" and ec.pick_winner(runs)["v2_counts"]


def test_render_writes_one_table_with_every_size_and_the_rule(tmp_path, monkeypatch):
    runs = {"baseline": run((0.5, 0.5), (0.5, 0.5)), "para250": run((0.6, 0.6), (0.3, 0.3))}
    monkeypatch.setattr(ec, "latest", lambda kind, label: runs.get(label) if kind == "tuning" else None)
    monkeypatch.setattr(ec, "RUNS", tmp_path)
    md = ec.render()
    assert "| baseline | 100 |" in md and "| para250 | 100 |" in md and "Winner" in md and "para250" in md
    assert "reported, not counted" in md and "Flagged" in md


def test_question_sets_are_tagged_and_v2_new_is_r11_to_r50():
    sets = ec.question_sets(heldout=False)
    assert len(sets["tuning"]) == 60 and {q["set"] for q in sets["tuning"] + sets["v1"]} == {"v1"}
    assert {q["set"] for q in sets["v2"]} == {"v2"} and [q["id"] for q in sets["v2_new"]][:1] == ["R11"]
    assert len(sets["v2_new"]) == 40
    held = ec.question_sets(heldout=True)["heldout_v2"]
    assert len(held) == 20 and {q["set"] for q in held} == {"heldout_v2"} and all(q["gold"] for q in held)


def test_heldout_runs_once_per_label(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "RUNS", tmp_path)
    (tmp_path / "chunks_heldout_para250_20261203-120000.json").write_text("{}")
    with pytest.raises(SystemExit):
        ec.save_eval("para250", heldout=True)


def test_labels_map_to_their_own_aliases_and_baseline_to_the_chars_alias():
    assert ec.alias_for("baseline") == config.COLLECTION + "__chars"
    assert ec.alias_for("para250") == config.COLLECTION + "__para250"


def test_ingest_refuses_the_default_size():
    with pytest.raises(SystemExit):
        ec.ingest(config.CHUNK_TOKENS)
