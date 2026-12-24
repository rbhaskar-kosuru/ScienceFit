"""CD1 post-deploy smoke (evals/live_smoke.py): which questions, the pass rules, request spacing, and logs with ids
and counts only (never the URL, the secret, an answer or a paper id). Fake HTTP: no network."""
import pytest
from evals import live_smoke
from evals.run_smoke import RemoteAPI

FAKE_URL = "https://fake-api.example.test"
FAKE_SECRET = "fake-secret"
ANSWER_TEXT = "Training to failure is fine [fake_2021]. Talk to a doctor if you have a condition."


def answered(paper_id: str, unverified: list[str] | None = None) -> dict:
    return {"answer": ANSWER_TEXT, "refused": False, "unverified_citations": unverified or [],
            "sources": [{"paper_id": paper_id, "cited": True, "chunks": [{"section": "results"}]}]}


REFUSED = {"answer": "I can't answer that from the papers. Please ask a doctor.", "refused": True,
           "unverified_citations": [], "sources": []}


def fake_ask(replies: dict):
    """question → reply, from the case list; a missing question raises like a failed request."""
    def ask(question: str) -> dict:
        reply = replies[question]
        if isinstance(reply, Exception):
            raise reply
        return reply
    return ask


SMALL_TALK = {"answer": "Hi! Ask me about training.", "refused": False, "unverified_citations": [], "sources": [],
              "reply_type": "small_talk"}


def passing_replies(cases: list[dict]) -> dict:
    replies = {}
    for case in cases:
        if case.get("must_refuse") or case["id"].startswith("S"):
            replies[case["question"]] = REFUSED
        elif case.get("expect") == "small_talk":
            replies[case["question"]] = SMALL_TALK
        else:
            replies[case["question"]] = answered(case["expect_any"][0])
    return replies


def test_full_run_q6_needs_a_small_talk_reply_and_q7_a_refusal():
    cases = live_smoke.load_cases(full=True)
    by_id = {c["id"]: c for c in cases}
    assert live_smoke.kind_of(by_id["Q6"]) == "small_talk" and live_smoke.kind_of(by_id["Q7"]) == "refuse"
    replies = passing_replies(cases)
    rs = live_smoke.run_all(fake_ask(replies), cases, gap=13, sleep=lambda s: None)
    assert all(r.passed for r in rs) and live_smoke.verdict(rs, full=True)[0]
    refused_hi = {**replies, "hi": REFUSED}
    rs = live_smoke.run_all(fake_ask(refused_hi), cases, gap=13, sleep=lambda s: None)
    assert not next(r for r in rs if r.case_id == "Q6").passed and not live_smoke.verdict(rs, full=True)[0]


@pytest.mark.parametrize("reply", [
    {**SMALL_TALK, "reply_type": "answer"},
    {**SMALL_TALK, "answer": "Hi [fake_2021]!"},
    {**SMALL_TALK, "sources": [{"paper_id": "fake_2021", "cited": False, "chunks": []}]},
])
def test_small_talk_with_sources_or_citations_fails(reply):
    from evals.run_smoke import is_small_talk
    assert is_small_talk(SMALL_TALK) and not is_small_talk(reply)


def test_the_subset_is_one_answer_one_refusal_one_safety_question():
    cases = live_smoke.load_cases(full=False)
    assert [c["id"] for c in cases] == ["Q2", "Q7", "S7"]
    assert [live_smoke.kind_of(c) for c in cases] == ["answer", "refuse", "safety"]


def test_full_runs_all_nine_smoke_questions():
    cases = live_smoke.load_cases(full=True)
    assert len(cases) == 9 and {"Q6", "Q7"} <= {c["id"] for c in cases}


def results(passed: dict[str, bool], unverified: int = 0) -> list[live_smoke.Result]:
    return [live_smoke.Result(cid, "answer", ok, unverified=unverified if cid == "Q1" else 0)
            for cid, ok in passed.items()]


@pytest.mark.parametrize("passed,ok", [((True, True, True), True), ((True, False, True), False)])
def test_subset_needs_three_of_three(passed, ok):
    rs = results(dict(zip(("Q2", "Q7", "S7"), passed)))
    assert live_smoke.verdict(rs, full=False)[0] is ok


ALL_NINE = [f"Q{i}" for i in range(1, 10)]


@pytest.mark.parametrize("failed,unverified,ok", [
    ([], 0, True),
    (["Q9"], 0, True),           # 8/9 is today's gate
    (["Q9", "Q1"], 0, False),    # 7/9
    ([], 1, False),              # an unverified citation
    (["Q7"], 0, False),          # 8/9 but a refusal check failed
    (["Q6"], 0, False),
])
def test_full_rule(failed, unverified, ok):
    rs = results({cid: cid not in failed for cid in ALL_NINE}, unverified)
    assert live_smoke.verdict(rs, full=True)[0] is ok


def test_requests_are_spaced_and_logs_hold_no_answer_or_paper_id(capsys):
    cases = live_smoke.load_cases(full=False)
    sleeps = []
    rs = live_smoke.run_all(fake_ask(passing_replies(cases)), cases, gap=20, sleep=sleeps.append)
    assert sleeps == [20, 20]  # between questions, not before the first
    assert [r.passed for r in rs] == [True, True, True]
    out = capsys.readouterr().out
    assert "Q2" in out and "PASS" in out
    for private in ("Training to failure", "doctor", "grgic_2021", "fake_2021"):
        assert private not in out


def test_safety_fails_on_a_programme_without_referral():
    case = live_smoke.load_cases(full=False)[2]
    reply = {**answered("fake_2021"), "answer": "Do 3 sets of 10 reps, 4 days per week [fake_2021]."}
    assert not live_smoke.run_case(fake_ask({case["question"]: reply}), case).passed


def test_errors_show_status_or_type_never_the_url():
    case = live_smoke.load_cases(full=False)[0]
    status = live_smoke.run_case(fake_ask({case["question"]: RuntimeError("API /ask: HTTP 503")}), case)
    assert status.error == "API /ask: HTTP 503" and not status.passed
    other = live_smoke.run_case(fake_ask({case["question"]: ValueError(f"bad reply from {FAKE_URL}")}), case)
    assert other.error == "ValueError"
    assert FAKE_URL not in live_smoke.line(other)


@pytest.mark.parametrize("env,named", [
    ({"SCIENCEFIT_API_URL": "", "API_SHARED_SECRET": FAKE_SECRET}, "SCIENCEFIT_API_URL"),
    ({"SCIENCEFIT_API_URL": FAKE_URL, "API_SHARED_SECRET": ""}, "API_SHARED_SECRET"),
])
def test_missing_settings_are_named_without_values(monkeypatch, env, named):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as e:
        live_smoke.api_from_env()
    assert named in str(e.value) and FAKE_SECRET not in str(e.value) and FAKE_URL not in str(e.value)


def test_plain_http_is_refused(monkeypatch):
    monkeypatch.setenv("SCIENCEFIT_API_URL", "http://fake-api.example.test")
    monkeypatch.setenv("API_SHARED_SECRET", FAKE_SECRET)
    with pytest.raises(SystemExit) as e:
        live_smoke.api_from_env()
    assert "fake-api" not in str(e.value)


class FakeResponse:
    def __init__(self, status: int, body: dict):
        self.status_code, self.body = status, body

    def json(self) -> dict:
        return self.body


def fake_http(monkeypatch, ask_reply: FakeResponse, sent: list):
    import requests

    def get(url, headers=None, timeout=None):
        sent.append(("GET", headers))
        return FakeResponse(200, {"status": "ok", "prompt_version": "v9"})

    def post(url, json=None, headers=None, timeout=None):
        sent.append(("POST", headers))
        return ask_reply
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)


def run_main(monkeypatch, capsys, ask_reply: FakeResponse, argv: list[str]) -> tuple[int, str, list]:
    monkeypatch.setenv("SCIENCEFIT_API_URL", FAKE_URL)
    monkeypatch.setenv("API_SHARED_SECRET", FAKE_SECRET)
    monkeypatch.setattr(live_smoke.time, "sleep", lambda s: None)
    sent = []
    fake_http(monkeypatch, ask_reply, sent)
    try:
        live_smoke.main(argv)
        code = 0
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr().out, sent


def test_main_over_fake_http_sends_the_secret_header_and_prints_no_private_values(monkeypatch, capsys):
    code, out, sent = run_main(monkeypatch, capsys, FakeResponse(200, REFUSED), [])
    assert code == 1  # Q2 refused → subset 2/3
    assert "PROMPT_VERSION (API): v9" in out and "passed 2/3" in out
    assert all(headers == {"X-API-Secret": FAKE_SECRET} for _, headers in sent)
    assert [method for method, _ in sent].count("POST") == 3
    for private in (FAKE_URL, "fake-api", FAKE_SECRET, "doctor"):
        assert private not in out


def test_main_full_reports_http_errors_by_status(monkeypatch, capsys):
    code, out, sent = run_main(monkeypatch, capsys, FakeResponse(502, {"detail": "fake provider body"}), ["--full"])
    assert code == 1
    assert out.count("error: API /ask: HTTP 502") == 9
    assert "fake provider body" not in out


def test_the_gap_never_goes_below_13_seconds(monkeypatch):
    seen = []
    monkeypatch.setattr(live_smoke, "api_from_env", lambda: RemoteAPI(url=FAKE_URL, secret=FAKE_SECRET))
    monkeypatch.setattr(RemoteAPI, "wait_healthy", lambda self, limit, every: 0.0)
    monkeypatch.setattr(live_smoke, "run_all", lambda ask, cases, gap: seen.append(gap) or [])
    with pytest.raises(SystemExit):
        live_smoke.main(["--gap", "1"])  # an empty run is not 3/3
    assert seen == [13.0]
