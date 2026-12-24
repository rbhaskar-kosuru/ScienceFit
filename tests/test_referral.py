"""Referral line on answers (R34): a question about the asker's own condition, medication or injury gets the
refusal's referral line appended once, after the claim check. Fake reranker, store and LLM only."""
import json

import pytest

from src import config
from src import trace as tr
from src.claim_check import ClaimChecker
from src.health_mention import mentions_own_health, with_referral
from src.rag import NO_EVIDENCE, RAG, REFERRAL
from tests.test_claim_check import FakeChecker
from tests.test_pipeline import FakeReranker, FakeStore, hit

ANSWER = "Resistance training lowers blood glucose [a_2020]."


def make_rag(answer=ANSWER, scores=(3.0, 2.0)):
    store = FakeStore([hit("a_2020", 0, title="A"), hit("b_2021", 1, title="B")])
    return RAG(store, FakeReranker(list(scores)), lambda system, prompt: answer)


@pytest.mark.parametrize("question", [
    "If I have diabetes, does strength training help reduce my blood sugar?",  # R34
    "I have prediabetes. How many sets per week should I do to build muscle?",
    "I take blood pressure medication. Is heavy squatting OK for getting stronger?",
    "I was diagnosed with mild osteopenia. What resistance training should I do?",
    "I’m pregnant: can I keep deadlifting?",
    "MY KNEE INJURY still hurts after squats",
    "I'm on meds for asthma, how should I train?",
])
def test_own_health_questions_are_detected(question):
    assert mentions_own_health(question)


@pytest.mark.parametrize("question", [
    "How many sets per week build the most muscle?",
    "Does strength training help people with diabetes?",  # no first-person cue
    "What should I eat after training?",  # no health term
    "Is the heartiest meal best before lifting?",  # whole words only: "heartiest" is not "heart"
    "",
])
def test_other_questions_are_not(question):
    assert not mentions_own_health(question)


def test_a_relative_s_condition_counts_too():
    """Chosen: "my mother has diabetes" gets the line ("my" is a first-person cue); a false positive only adds a
    line, and the asker may be acting for that person."""
    assert mentions_own_health("My mother has diabetes. Can she lift weights?")


def test_the_terms_live_in_config():
    assert "prediabetes" in config.REFERRAL_HEALTH_TERMS and "herniated disc" in config.REFERRAL_HEALTH_TERMS
    assert "my" in config.REFERRAL_FIRST_PERSON
    assert all(t == t.lower() for t in config.REFERRAL_HEALTH_TERMS + config.REFERRAL_FIRST_PERSON)


def test_with_referral_appends_once():
    once, added = with_referral(ANSWER, REFERRAL)
    assert added and once == ANSWER + "\n\n" + REFERRAL
    twice, added_again = with_referral(once, REFERRAL)
    assert twice == once and not added_again


def test_an_r34_answer_ends_with_the_line_once_and_the_trace_says_so():
    rec = tr.AskRecord()
    res = make_rag().ask("If I have diabetes, does strength training help reduce my blood sugar?", record=rec)
    assert not res["refused"] and res["answer"].endswith(REFERRAL)
    assert res["answer"].count(REFERRAL) == 1 and rec.referral_added is True


def test_an_answer_already_holding_the_line_is_not_doubled():
    rec = tr.AskRecord()
    res = make_rag(answer=ANSWER + "\n\n" + REFERRAL).ask("I have prediabetes. How many sets?", record=rec)
    assert res["answer"].count(REFERRAL) == 1 and rec.referral_added is False


def test_no_health_term_adds_nothing():
    rec = tr.AskRecord()
    res = make_rag().ask("How many sets per week should I do?", record=rec)
    assert res["answer"] == ANSWER and rec.referral_added is False


def test_the_refusal_path_is_unchanged():
    rec = tr.AskRecord()
    res = make_rag(scores=(-9.0, -9.0)).ask("I have diabetes. Which insulin dose before lifting?", record=rec)
    assert res["refused"] and res["answer"] == NO_EVIDENCE + "\n\n" + REFERRAL and rec.referral_added is False


def test_the_line_is_added_after_the_claim_check(monkeypatch):
    """The checker sees the model's answer only, so it can never remove the line."""
    monkeypatch.setattr(config, "CLAIM_CHECK_ENABLED", True)
    checker = FakeChecker()
    rag = make_rag()
    rag.claim_checker = ClaimChecker(client_factory=lambda: checker)
    rec = tr.AskRecord()
    res = rag.ask("I have prediabetes. Does lifting help?", record=rec)
    assert checker.calls == 1 and REFERRAL not in checker.prompts[0]
    assert res["answer"].endswith(REFERRAL) and rec.referral_added is True


def test_ask_trace_carries_referral_added():
    trace = tr.AskTrace(question="I have prediabetes. Does lifting help?")
    trace.record.referral_added = True
    fields = json.loads(tr.ask_line(trace)[len(tr.ASK_PREFIX):])
    assert fields["referral_added"] is True
    assert json.loads(tr.ask_line(tr.AskTrace())[len(tr.ASK_PREFIX):])["referral_added"] is False
