"""Per-client rate limit on /ask: 5/min and 30/day per IP by default, 429 `rate_limited` before any search or LLM
call, counts in memory only (IPs kept as keyed hashes, never logged), X-Forwarded-For trusted only when configured."""
import logging
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from src import api, config
from src.ratelimit import PER_DAY_TEXT, PER_MINUTE_TEXT, RateLimited, RateLimiter, client_ip, seconds_to_utc_midnight


class Clock:
    def __init__(self, t=1_000_000.0, day="2026-12-09"):
        self.t, self.day = t, day

    def __call__(self):
        return self.t


class CountingRAG:
    def __init__(self):
        self.questions = []

    def ask(self, question, top_k, record=None, small_talk_turns=0):
        self.questions.append(question)
        return {"answer": "ok", "refused": False, "sources": [], "unverified_citations": [], "no_citations": False}


def limiter(per_minute=5, per_day=30, clock=None):
    clock = clock or Clock()
    return RateLimiter(per_minute, per_day, clock=clock, today=lambda: clock.day)


@pytest.fixture
def client(monkeypatch):
    """A TestClient whose /ask counts what reached the RAG (search + LLM), with a fresh 5/min, 30/day limiter."""
    rag, clock = CountingRAG(), Clock()
    monkeypatch.setattr(api, "limiter", limiter(clock=clock))
    api.app.dependency_overrides[api.get_rag] = lambda: rag
    try:
        yield TestClient(api.app), rag, clock
    finally:
        api.app.dependency_overrides.clear()


def ask(tc, forwarded=None):
    headers = {"X-Forwarded-For": forwarded} if forwarded else {}
    return tc.post("/ask", json={"question": "How many sets?"}, headers=headers)


def test_defaults_are_5_per_minute_and_30_per_day():
    assert (config.RATE_LIMIT_PER_MINUTE, config.RATE_LIMIT_PER_DAY) == (5, 30)
    assert (api.RateLimiter(config.RATE_LIMIT_PER_MINUTE, config.RATE_LIMIT_PER_DAY).per_minute,) == (5,)


def test_the_6th_question_in_a_minute_is_429_rate_limited_with_no_search_or_llm_call(client):
    tc, rag, _ = client
    assert [ask(tc).status_code for _ in range(5)] == [200] * 5
    r = ask(tc)
    assert r.status_code == 429
    assert r.json() == {"detail": PER_MINUTE_TEXT, "code": "rate_limited", "limit": "minute"}
    assert 1 <= int(r.headers["Retry-After"]) <= 61
    assert len(rag.questions) == 5


def test_the_minute_window_slides(client):
    tc, rag, clock = client
    for _ in range(5):
        ask(tc)
    clock.t += 59
    assert ask(tc).status_code == 429
    clock.t += 1.5
    assert ask(tc).status_code == 200 and len(rag.questions) == 6


def test_the_31st_question_of_the_day_is_429_until_the_next_utc_day(client):
    tc, rag, clock = client
    for _ in range(30):
        assert ask(tc).status_code == 200
        clock.t += 13  # under 5 a minute
    r = ask(tc)
    assert r.status_code == 429 and r.json() == {"detail": PER_DAY_TEXT, "code": "rate_limited", "limit": "day"}
    assert len(rag.questions) == 30
    clock.day = "2026-12-10"
    assert ask(tc).status_code == 200


def test_the_limit_is_checked_after_the_secret_and_length_and_refused_tries_are_not_counted(client,
                                                                                          monkeypatch):
    tc, rag, _ = client
    monkeypatch.setattr(config, "API_SHARED_SECRET", "test-secret")
    for _ in range(7):
        assert ask(tc).status_code == 401  # no secret: never counted
    headers = {"X-API-Secret": "test-secret"}
    assert tc.post("/ask", json={"question": "x" * 1001}, headers=headers).status_code == 422
    assert [tc.post("/ask", json={"question": "q?"}, headers=headers).status_code for _ in range(6)] == [200] * 5 + [429]


def test_counts_are_per_ip_when_forwarded_for_is_trusted(client, monkeypatch):
    tc, rag, _ = client
    monkeypatch.setattr(config, "TRUST_FORWARDED_FOR", True)
    assert [ask(tc, "203.0.113.1").status_code for _ in range(6)] == [200] * 5 + [429]
    assert ask(tc, "203.0.113.2, 10.0.0.1").status_code == 200  # first entry = the client
    assert ask(tc, "203.0.113.1, 10.0.0.9").status_code == 429


def test_forwarded_for_is_ignored_unless_trusted(client, monkeypatch):
    tc, rag, _ = client
    monkeypatch.setattr(config, "TRUST_FORWARDED_FOR", False)
    codes = [ask(tc, f"203.0.113.{i}").status_code for i in range(6)]  # a new "IP" per request changes nothing
    assert codes == [200] * 5 + [429]


@pytest.mark.parametrize("forwarded,peer,trust,expected", [
    ("203.0.113.5", "10.0.0.1", True, "203.0.113.5"),
    (" 2001:db8::1 , 10.0.0.1", "10.0.0.1", True, "2001:db8::1"),
    ("not-an-ip, 203.0.113.5", "10.0.0.1", True, "10.0.0.1"),
    ("", "10.0.0.1", True, "10.0.0.1"),
    ("203.0.113.5", "10.0.0.1", False, "10.0.0.1"),
    (None, None, True, "unknown"),
])
def test_client_ip(forwarded, peer, trust, expected):
    assert client_ip(forwarded, peer, trust) == expected


@pytest.mark.parametrize("env,expected", [
    ({"TRUST_FORWARDED_FOR": "", "RAILWAY_ENVIRONMENT_NAME": ""}, False),
    ({"TRUST_FORWARDED_FOR": "", "RAILWAY_ENVIRONMENT_NAME": "production"}, True),
    ({"TRUST_FORWARDED_FOR": "false", "RAILWAY_ENVIRONMENT_NAME": "production"}, False),
    ({"TRUST_FORWARDED_FOR": "TRUE", "RAILWAY_ENVIRONMENT_NAME": ""}, True),
])
def test_forwarded_for_is_trusted_on_railway_or_when_set(env, expected):
    out = subprocess.run([sys.executable, "-c", "from src import config; print(config.TRUST_FORWARDED_FOR)"],
                         cwd=config.ROOT, env={**env, "PATH": ""}, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == str(expected)


def test_limits_come_from_env_vars_and_0_is_off():
    code = "from src import config; print(config.RATE_LIMIT_PER_MINUTE, config.RATE_LIMIT_PER_DAY)"
    env = {"RATE_LIMIT_PER_MINUTE": "2", "RATE_LIMIT_PER_DAY": "0", "PATH": ""}
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, env=env, capture_output=True, text=True,
                         check=True)
    assert out.stdout.split() == ["2", "0"]
    off = limiter(per_minute=0, per_day=0)
    for _ in range(100):
        off.check("203.0.113.1")


def test_ips_are_held_only_as_keyed_hashes_and_never_logged(client, monkeypatch, caplog):
    tc, _, _ = client
    monkeypatch.setattr(config, "TRUST_FORWARDED_FOR", True)
    caplog.set_level(logging.DEBUG)
    for _ in range(6):
        ask(tc, "198.51.100.77")
    state = repr(vars(api.limiter))
    assert "198.51.100.77" not in state and "198.51.100.77" not in caplog.text
    assert "rate limited: per minute" in caplog.text
    other = limiter()
    assert other.client_key("198.51.100.77") != api.limiter.client_key("198.51.100.77")  # random key per process


def test_memory_holds_only_clients_active_in_the_last_minute():
    clock = Clock()
    lim = limiter(clock=clock)
    for i in range(50):
        lim.check(f"203.0.113.{i}")
    clock.t += 61
    lim.check("203.0.113.200")
    assert len(lim._recent) == 1


def test_uvicorn_access_lines_never_show_the_client_address():
    record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                               ("198.51.100.77:5123", "POST", "/ask", "1.1", 429), None)
    api.NoClientAddress().filter(record)
    assert record.getMessage() == '- - "POST /ask HTTP/1.1" 429'
    assert any(isinstance(f, api.NoClientAddress) for f in logging.getLogger("uvicorn.access").filters)


def test_retry_after_for_the_day_is_the_time_to_utc_midnight():
    assert seconds_to_utc_midnight(86400 * 10 + 3600) == 82800
    with pytest.raises(RateLimited) as e:
        lim = limiter(per_minute=0, per_day=1)
        lim.check("a")
        lim.check("a")
    assert e.value.limit == "day" and e.value.text == PER_DAY_TEXT
