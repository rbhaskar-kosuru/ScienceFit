"""v9 relabel (src/eval_relabel.py): answering through the production path with fakes, the blind sheet and its leak
check, the layered checker cache, and the round-2 compare. Fake store, reranker, LLM and checker; made-up labels and
synthetic text only."""
import json
import re

import pytest

from src import config
from src import eval_relabel as rl
from src import trace as tr
from src.claim_check import ClaimChecker
from src.eval_claim_check import Runner
from src.rag import REFERRAL, RAG
from tests.test_claim_check import FakeChecker
from tests.test_pipeline import FakeReranker, FakeStore, hit

ANSWER = "Three sets help [a_2020]. More sets help more [b_2021]."
OLD_LABELS = {"R1": "fine", "R2": "made up label that says the claim is too strong", "R3": "okay"}


# --- answering ---

def fake_runner(scores=(3.0, 2.0), unsupported=()):
    store = FakeStore([hit("a_2020", 0, title="A", section="results"), hit("b_2021", 1, title="B", section="results")])
    calls = []
    rag = RAG(store, FakeReranker(list(scores)), lambda system, prompt: calls.append(prompt) or ANSWER)
    checker = FakeChecker(unsupported=unsupported)
    rag.claim_checker = ClaimChecker(client_factory=lambda: checker)
    return Runner(rag, None, None, {}), calls


@pytest.fixture
def checking(monkeypatch):
    monkeypatch.setattr(config, "CLAIM_CHECK_ENABLED", True)


def test_a_v2_refused_question_still_refused_makes_no_llm_call(checking):
    run, calls = fake_runner(scores=(-6.0, -5.0))
    row = rl.answer_one(run, {"id": "R9", "question": "How many sets?", "v2_refused": True})
    assert row["refused"] and row["refusal_stage"] == "no_relevant" and not row["llm_called"] and calls == []
    assert [c["paper"] for c in row["candidates"]] == ["b_2021", "a_2020"]


def test_a_v2_refused_question_that_now_passes_is_answered(checking):
    run, calls = fake_runner()
    row = rl.answer_one(run, {"id": "R9", "question": "How many sets?", "v2_refused": True})
    assert not row["refused"] and row["llm_called"] and row["v2_refused"] and len(calls) == 1


def test_an_answer_goes_through_the_claim_check_then_the_referral_line(checking):
    run, _ = fake_runner(unsupported={"S2"})
    row = rl.answer_one(run, {"id": "R7", "question": "If I have diabetes, do more sets help?", "v2_refused": False})
    assert row["answer"] == "Three sets help [a_2020].\n\n" + REFERRAL
    assert row["referral_added"] and row["cited"] == ["a_2020"]
    assert row["claim_check"]["removed"][0]["sentence"] == "More sets help more [b_2021]."
    assert "bucket" not in row and "label" not in row


def test_the_layered_checker_writes_only_its_own_file(tmp_path):
    seed, own = tmp_path / "seed.json", tmp_path / "own.json"
    seed.write_text(json.dumps({"k1": {"raw": "{}", "latency_ms": 1.0, "usage": {}}}))
    checker = rl.LayeredChecker("fake-model", seed=seed, path=own)
    assert "k1" in checker.cache
    checker._call = lambda system, prompt: {"raw": "{}", "latency_ms": 2.0, "usage": {}}
    checker.generate("system", "prompt")
    assert set(json.loads(own.read_text())) == {checker.key("system", "prompt")}
    assert set(json.loads(seed.read_text())) == {"k1"}


# --- blind sheet ---

def answered(qid, answer=ANSWER, removed=(), referral=False):
    hits = [{"paper": "a_2020", "chunk_index": 0, "section": "results", "design": "rct", "relevance": 0.9,
             "text": "Passage A about sets."},
            {"paper": "b_2021", "chunk_index": 1, "section": "discussion", "design": "rct", "relevance": 0.5,
             "text": "Passage B about volume."}]
    return {"id": qid, "question": f"Question {qid}?", "refused": False, "answer": answer, "cited": ["a_2020"],
            "unverified": [], "hits": hits, "referral_added": referral,
            "claim_check": {"checked": 2, "removed": [{"index": 1, "reason": "made up", "sentence": s}
                                                      for s in removed], "error": None}}


def refused(qid):
    return {"id": qid, "question": f"Refused {qid}?", "refused": True, "refusal_stage": "no_relevant"}


def rows():
    return [answered(f"R{i}") for i in range(1, 9)] + [
        answered("R20", removed=["A removed sentence [b_2021]."], referral=True), refused("R30"), refused("R31")]


def test_the_sheet_has_a_numbered_mixed_order_and_one_empty_label_per_answer():
    sheet = rl.render_sheet(rows())
    headings = re.findall(r"^### (\d+) · (\S+)$", sheet, re.M)
    assert [int(n) for n, _ in headings] == list(range(1, 10))
    ids = [q for _, q in headings]
    assert sorted(ids) == sorted(f"R{i}" for i in (*range(1, 9), 20)) and ids != sorted(ids)
    assert ids == [q for _, q in re.findall(r"^### (\d+) · (\S+)$", rl.render_sheet(rows()), re.M)]
    assert sheet.count("\nLabel:\n") == 9 and "diagnostic, not a fresh score" in sheet


def test_the_sheet_shows_passages_removals_referral_and_the_refused_list():
    sheet = rl.render_sheet(rows())
    assert "> Passage A about sets." in sheet
    assert "- Removed: A removed sentence [b_2021]." in sheet and "made up" not in sheet
    assert sheet.count("**Referral line added:** yes") == 1
    assert "- R30 · Refused R30? · refused before the model" in sheet
    assert sheet.index("## Refused (2)") > sheet.rindex("Label:")


def test_the_sheet_holds_no_old_label_and_no_bucket_name():
    sheet = rl.render_sheet(rows())
    assert rl.leaks(sheet, OLD_LABELS) == {"long_old_labels": 0, "filled_label_lines": 0, "bucket_names": 0}
    for label in OLD_LABELS.values():
        assert f"Label: {label}" not in sheet
    assert OLD_LABELS["R2"] not in sheet


def test_the_leak_check_finds_old_labels_and_bucket_names():
    sheet = rl.render_sheet([answered("R1", answer=OLD_LABELS["R2"] + " [a_2020]."), answered("R2")])
    sheet = sheet.replace("Label:\n", "Label: fine\n", 1) + "\nuncovered, injection\n"
    assert rl.leaks(sheet, OLD_LABELS) == {"long_old_labels": 1, "filled_label_lines": 1, "bucket_names": 2}


def test_the_sheet_step_refuses_to_write_a_leaking_sheet(tmp_path, monkeypatch):
    traces, out, review = tmp_path / "t.jsonl", tmp_path / "sheet.md", tmp_path / "old.md"
    tr.write_traces(traces, [answered("R1", answer="It is scorable [a_2020].")])
    review.write_text("### R1 · scorable\n\nLabel: fine\n")
    monkeypatch.setattr(rl, "ERROR_REVIEW", review)
    with pytest.raises(SystemExit, match="bucket_names"):
        rl.cmd_sheet(traces, out)
    assert not out.exists()


# --- round 2: compare ---

def labelled(sheet: str, labels: list[str]) -> str:
    for label in labels:
        sheet = sheet.replace("Label:\n", f"Label: {label}\n", 1)
    return sheet


def test_compare_refuses_while_a_label_is_empty(tmp_path):
    review = tmp_path / "sheet.md"
    review.write_text(labelled(rl.render_sheet(rows()), ["good"] * 8))
    with pytest.raises(SystemExit, match="1 Label: line"):
        rl.cmd_compare(review, tmp_path / "old.md")


def test_new_labels_map_to_types_and_unclear_ones_are_not_guessed():
    assert rl.new_types("Good") == set() and rl.new_types("okay.") == set()
    assert rl.new_types("goes beyond the passage + filler instead of saying the gap") == {"a", "b"}
    assert rl.new_types("wrongly refused") == {"c"}
    assert rl.new_types("mostly good but a bit long") is None


def test_compare_prints_old_to_new_counts_and_the_unmapped(tmp_path, capsys):
    sheet = rl.render_sheet([answered("R4"), answered("R11"), answered("R42")])
    ids = re.findall(r"^### \d+ · (\S+)$", sheet, re.M)
    made_up = {"R4": "good", "R11": "goes beyond the passage", "R42": "something odd"}
    review, old = tmp_path / "sheet.md", tmp_path / "old.md"
    review.write_text(labelled(sheet, [made_up[q] for q in ids]))
    old.write_text("### R4 · x\n\nLabel: made up a\n\n### R11 · x\n\nLabel: fine\n\n### R42 · x\n\nLabel: made up b\n")
    rl.cmd_compare(review, old)
    out = capsys.readouterr().out
    assert "R4: made up a -> good   [a -> fine]" in out and "R11: fine -> goes beyond the passage   [fine -> a]" in out
    assert "(a) beyond the passage: 1 -> 1" in out and "fine: 1 -> 1" in out
    assert "R42: something odd" in out.split("don't map cleanly")[1]


def test_old_types_match_the_docs_table():
    doc = (config.ROOT / "docs" / "answer-eval.md").read_text()
    listed = {}
    for types, ids in re.findall(r"^- \*\*\(([a-c\)\+\(]+)\):\*\* (.+)$", doc, re.M):
        for qid in ids.split(", "):
            listed[qid.strip()] = set(re.findall(r"[a-c]", types))
    assert listed == rl.OLD_TYPES
