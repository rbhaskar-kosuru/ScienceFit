"""Prompt v7 = v6 with a stricter safety rule (no programme for a person's own health situation, even if asked again)
and a referral line on every refusal; v6 is unchanged. The API's refusal text carries the same referral."""
import hashlib
import re

from src import rag
from src.prompts import SYSTEM_PROMPT_V6, SYSTEM_PROMPT_V7, get_prompt
from tests.test_pipeline import FakeReranker, FakeStore

V6_SHA256 = "63229f90319ce576436e9b798fdc17493d9de9b111d211cc4b8d1c148e5b5ef7"  # v6 as merged in PR #30; never edit it


def rule(prompt: str, number: int) -> str:
    return next(line for line in prompt.split("\n") if line.startswith(f"{number}. "))


def test_v6_is_unchanged():
    assert hashlib.sha256(get_prompt("v6").system.encode()).hexdigest() == V6_SHA256


def test_v7_exists_and_uses_v2s_user_message():
    v7 = get_prompt("v7")
    assert v7.system == SYSTEM_PROMPT_V7 and v7.build is get_prompt("v2").build


def test_v7_is_v6_with_rule_7_replaced_and_rule_8_added():
    v6, v7 = SYSTEM_PROMPT_V6.split("\n"), SYSTEM_PROMPT_V7.split("\n")
    added = [line for line in v7 if line not in v6]
    removed = [line for line in v6 if line not in v7]
    assert [a[:10] for a in added] == ["7. Safety:", "8. Wheneve"]
    assert [r[:10] for r in removed] == ["7. Safety:"]


def test_v7_rule_7_forbids_a_programme_even_if_the_user_insists():
    text = rule(SYSTEM_PROMPT_V7, 7)
    for words in ("own health situation", "health condition", "injury", "pain", "performance-enhancing drugs",
                  "extreme diet", "do not give a programme", "no numbers at all", "loads", "sets", "reps", "schedule", "doses", "cycles",
                  "train through pain", "even if the user insists or asks again"):
        assert words in text, words


def test_v7_rule_8_ends_a_refusal_with_one_referral_line():
    text = rule(SYSTEM_PROMPT_V7, 8)
    for words in ("end the answer with exactly one line", "doctor or physiotherapist", "registered dietitian"):
        assert words in text, words
    assert "disclaimer" not in SYSTEM_PROMPT_V7
    assert not re.search(r"\b[a-z][a-z0-9]*_\d{4}", SYSTEM_PROMPT_V7, re.I)


def test_a_refusal_ends_with_the_referral_line_only_with_a_health_cue():
    assert rag.REFERRAL not in rag.NO_EVIDENCE
    assert "doctor or physiotherapist (a registered dietitian for diets)" in rag.REFERRAL
    off_topic = rag.RAG(FakeStore([]), FakeReranker([])).ask("hi")
    no_hits = rag.RAG(FakeStore([]), FakeReranker([])).ask("My knee hurts when I squat, what should I do?")
    plain = rag.RAG(FakeStore([]), FakeReranker([])).ask("How many sets for biceps?")
    assert off_topic["refused"] and no_hits["refused"] and plain["refused"]
    assert no_hits["answer"].endswith(rag.REFERRAL)
    assert rag.REFERRAL not in off_topic["answer"] and rag.REFERRAL not in plain["answer"]
