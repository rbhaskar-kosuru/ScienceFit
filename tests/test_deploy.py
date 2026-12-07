"""Deploy guardrails (deploy/railway): daily token budget, the provider's daily quota, no Qdrant key over plain
http, REST only, env-overridable LLM timeouts / retries / output cap, $PORT in the Dockerfile and railway.json.
In-memory Qdrant, fake LLM, fake keys, synthetic text only."""
import json
import logging
import os
import re
import subprocess
import sys
import threading

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from src import api, budget, config, ingest, llm, migrate, store as store_mod
from src.budget import BudgetedGenerate, DailyBudget, DailyLimitReached
from src.llm import LLMClient, LLMError, LLMQuotaError
from src.rag import RAG
from src.store import StoreError
from tests.test_docker import alias, collection
from tests.test_llm import chat, server  # noqa: F401  (the fake provider fixture)
from tests.test_pipeline import FakeReranker, FakeStore, hit
from tests.test_store import ALIAS as STORE_ALIAS, library, run

ROOT = config.ROOT
FAKE_QDRANT_KEY = "test-qdrant-key-abc123"


# --- daily token budget ---


class Day:
    """A clock the test moves forward."""

    def __init__(self, day="2026-12-06"):
        self.day = day

    def __call__(self):
        return self.day


def make_budget(limit=100, client=None, today=None):
    return DailyBudget(client or QdrantClient(location=":memory:"), limit, today=today or Day())


def test_the_counter_collection_is_created_on_first_use_with_one_point_per_day():
    b = make_budget()
    assert not b.client.collection_exists(config.USAGE_COLLECTION)
    assert b.used() == 0 and b.client.collection_exists(config.USAGE_COLLECTION)
    b.add(30)
    b.add(12)
    point = b.client.retrieve(config.USAGE_COLLECTION, [20261206], with_payload=True)[0]
    assert point.payload == {"day": "2026-12-06", "tokens": 42}


def test_under_the_budget_allows_and_at_or_over_it_refuses():
    b = make_budget(limit=100)
    b.add(99)
    assert b.allows()
    b.add(1)
    assert not b.allows()
    b.add(500)
    assert not b.allows()


def test_a_new_utc_day_starts_from_zero_and_keeps_the_old_day():
    day = Day("2026-12-06")
    b = make_budget(limit=100, today=day)
    b.add(150)
    assert not b.allows()
    day.day = "2026-12-07"
    assert b.allows() and b.used() == 0
    assert b.client.count(config.USAGE_COLLECTION).count == 1  # a new day's point is written on its first add
    b.add(5)
    assert b.client.count(config.USAGE_COLLECTION).count == 2


def test_utc_today_is_the_utc_date():
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", budget.utc_today())
    assert budget.day_id("2026-12-06") == 20261206


@pytest.mark.parametrize("usage, tokens", [({"total_tokens": 70, "prompt_tokens": 50}, 70),
                                           ({"prompt_tokens": 50, "completion_tokens": 20}, 70),
                                           ({}, 0), ({"total_tokens": "x"}, 0)])
def test_usage_tokens_counts_input_plus_output(usage, tokens):
    assert budget.usage_tokens(usage) == tokens


def test_concurrent_adds_lose_nothing_under_the_lock():
    b = make_budget(limit=10**9)
    threads = [threading.Thread(target=lambda: [b.add(1) for _ in range(20)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b.used() == 160


def test_the_lock_is_held_from_read_to_write():
    b = make_budget()
    b.used()
    seen = []
    real_upsert = b.client.upsert

    def upsert(*args, **kwargs):
        seen.append(b.lock.locked())
        return real_upsert(*args, **kwargs)
    b.client.upsert = upsert
    b.add(3)
    assert seen == [True]


class BrokenClient:
    """Every Qdrant call fails with a message holding a URL and the key."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise RuntimeError(f"connect failed https://cluster.example:6333/collections?api-key={FAKE_QDRANT_KEY}")
        return fail


def test_fail_open_a_broken_counter_allows_and_logs_without_url_or_key(monkeypatch, caplog):
    monkeypatch.setattr(config, "QDRANT_API_KEY", FAKE_QDRANT_KEY)
    b = make_budget(client=BrokenClient())
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        assert b.allows()
        b.add(10)  # never raises
    assert "usage counter: reading failed (RuntimeError" in caplog.text
    assert "usage counter: writing failed (RuntimeError" in caplog.text
    assert FAKE_QDRANT_KEY not in caplog.text and "cluster.example" not in caplog.text


class FakeLLM:
    """Stands in for LLMClient: answers and reports usage."""
    calls = 0

    def __init__(self, usage=None, error=None):
        self.usage, self.error, self.last_usage = usage or {"prompt_tokens": 40, "completion_tokens": 10}, error, {}

    def generate(self, system, prompt):
        FakeLLM.calls += 1
        if self.error:
            raise self.error
        self.last_usage = self.usage
        return "Yes [a_2020]."


@pytest.fixture
def fake_llm():
    FakeLLM.calls = 0
    return FakeLLM


def test_budgeted_generate_checks_then_calls_then_adds_usage(fake_llm):
    b = make_budget(limit=100)
    gen = BudgetedGenerate(b, client_factory=fake_llm)
    assert gen("sys", "user") == "Yes [a_2020]." and b.used() == 50
    gen("sys", "user")
    assert b.used() == 100 and fake_llm.calls == 2
    with pytest.raises(DailyLimitReached):
        gen("sys", "user")
    assert fake_llm.calls == 2  # over the budget: no LLM call


def test_budgeted_generate_without_a_budget_just_calls(fake_llm):
    assert BudgetedGenerate(None, client_factory=fake_llm)("s", "u") == "Yes [a_2020]." and fake_llm.calls == 1


def test_make_generate_is_off_when_the_budget_is_blank(monkeypatch):
    monkeypatch.setattr(config, "LLM_DAILY_TOKEN_BUDGET", None)
    assert budget.make_generate(QdrantClient(location=":memory:")).budget is None
    monkeypatch.setattr(config, "LLM_DAILY_TOKEN_BUDGET", 100000)
    assert budget.make_generate(QdrantClient(location=":memory:")).budget.limit == 100000


def test_a_refusal_never_checks_the_budget_or_calls_the_llm(fake_llm):
    b = make_budget(limit=0)  # spent
    rag = RAG(FakeStore([hit("a_2020")]), FakeReranker([-9.0]), BudgetedGenerate(b, client_factory=fake_llm))
    assert rag.ask("How many sets?")["refused"] and fake_llm.calls == 0


# --- the counter survives rebuilds, alias switches and migrate ---


def counter_with(client, tokens=1234):
    b = DailyBudget(client, 10**6, today=Day())
    b.add(tokens)
    return b


def test_ingest_rebuild_and_alias_switch_leave_the_counter_alone(tmp_path, mem_store):
    store = mem_store(STORE_ALIAS, create=False)
    b = counter_with(store.client)
    records = library(tmp_path, {"a_2020": ("Gains rose.", "A")})
    run(tmp_path, store, records)
    first = store.target(STORE_ALIAS)
    run(tmp_path, store, records, rebuild=True)  # new collection, alias switch, old one dropped
    assert store.target(STORE_ALIAS) not in (None, first) and not store.exists(first)
    assert b.used() == 1234


def test_migrate_copies_only_the_alias_collection_and_never_touches_either_counter():
    src, dst = QdrantClient(location=":memory:"), QdrantClient(location=":memory:")
    collection(src, "c_v1__built", 3)
    alias(src, "c_v1", "c_v1__built")
    src_counter, dst_counter = counter_with(src, 11), counter_with(dst, 22)
    assert migrate.migrate(src, dst, alias="c_v1")["ok"]
    assert (src_counter.used(), dst_counter.used()) == (11, 22)
    assert {c.name for c in dst.get_collections().collections} == {"c_v1__built", config.USAGE_COLLECTION}


def test_ingest_and_migrate_never_name_the_usage_collection():
    for path in ("src/ingest.py", "src/migrate.py", "src/store.py"):
        text = (ROOT / path).read_text()
        assert "USAGE_COLLECTION" not in text and "usage_daily" not in text, path


# --- /ask: daily limit reply ---


class RaisingRAG:
    def __init__(self, error):
        self.error = error

    def ask(self, question, top_k):
        raise self.error


def ask_raising(error):
    api.app.dependency_overrides[api.get_rag] = lambda: RaisingRAG(error)
    try:
        return TestClient(api.app).post("/ask", json={"question": "How many sets?"})
    finally:
        api.app.dependency_overrides.clear()


@pytest.mark.parametrize("error", [DailyLimitReached(), LLMQuotaError("LLM m: HTTP 429, daily quota")])
def test_ask_over_the_limit_is_429_with_the_friendly_reply(error):
    r = ask_raising(error)
    assert r.status_code == 429
    assert r.json() == {"detail": "Daily limit reached. Try again tomorrow.", "code": "daily_limit"}


def test_other_llm_errors_still_fail_as_500():
    with pytest.raises(LLMError):
        ask_raising(LLMError("LLM m: HTTP 500"))  # TestClient re-raises the server error (a 500 in production)


def test_the_api_rag_sends_its_llm_calls_through_the_budget(monkeypatch, mem_store):
    monkeypatch.setattr(config, "LLM_DAILY_TOKEN_BUDGET", 500)
    store = mem_store()
    rag = api.rag_for(store)  # the reranker model loads on its first score(): none here
    assert isinstance(rag.generate, BudgetedGenerate)
    assert rag.generate.budget.limit == 500 and rag.generate.budget.client is store.client


# --- the provider's daily quota (HTTP 429, long Retry-After) ---


def test_a_daily_quota_429_is_never_retried(server, monkeypatch):  # noqa: F811
    monkeypatch.setattr(llm, "LOCAL_HOSTS", set())
    server.replies = [(429, "tokens per day (TPD) limit", {"Retry-After": "3600"}), chat("never sent")]
    sleeps = []
    c = LLMClient(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", model="m", api_key="test-key",
                  extra_params={}, sleep=sleeps.append)
    with pytest.raises(LLMQuotaError, match="daily quota") as e:
        c.generate("s", "u")
    assert len(server.seen) == 1 and sleeps == [] and "test-key" not in str(e.value)


def test_a_short_429_is_still_retried(server, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "LLM_MAX_RETRIES", 1)
    server.replies = [(429, "slow down", {"Retry-After": "2"}), chat("ok")]
    sleeps = []
    c = LLMClient(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", model="m", api_key="",
                  extra_params={}, sleep=sleeps.append)
    assert c.generate("s", "u") == "ok" and sleeps == [2.0]


# --- env overrides: timeout, retries, retry wait, output cap ---


def settings_with(env):
    code = ("import src.config as c; print(c.LLM_TIMEOUT, c.LLM_MAX_RETRIES, c.LLM_MAX_RETRY_WAIT, c.LLM_MAX_TOKENS,"
            " c.LLM_DAILY_TOKEN_BUDGET)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, **env})
    return out


def test_llm_settings_default_when_blank():
    assert settings_with({}).stdout.split() == ["180", "5", "60", "None", "None"]


def test_llm_settings_are_env_overridable():
    out = settings_with({"LLM_TIMEOUT": "45", "LLM_MAX_RETRIES": "1", "LLM_MAX_RETRY_WAIT": "15",
                         "LLM_MAX_TOKENS": "2000", "LLM_DAILY_TOKEN_BUDGET": "100000"})
    assert out.stdout.split() == ["45.0", "1", "15.0", "2000", "100000"]


def test_a_bad_number_names_the_setting_only():
    out = settings_with({"LLM_MAX_TOKENS": "lots-of-tokens"})
    assert out.returncode != 0 and "LLM_MAX_TOKENS must be a number" in out.stderr
    assert "lots-of-tokens" not in out.stderr.splitlines()[-1]


def test_max_tokens_is_sent_only_when_set(server, monkeypatch):  # noqa: F811
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.replies = [chat("a"), chat("b")]
    monkeypatch.setattr(config, "LLM_MAX_TOKENS", None)
    LLMClient(base_url=url, model="m", api_key="", extra_params={}).generate("s", "u")
    monkeypatch.setattr(config, "LLM_MAX_TOKENS", 2000)
    LLMClient(base_url=url, model="m", api_key="", extra_params={}).generate("s", "u")
    assert "max_tokens" not in server.seen[0][2] and server.seen[1][2]["max_tokens"] == 2000


def test_the_client_uses_the_configured_timeout(monkeypatch):
    seen = []

    class Reply:
        status_code = 200

        def json(self):
            return chat("ok")[1]
    monkeypatch.setattr(config, "LLM_TIMEOUT", 45.0)
    monkeypatch.setattr(llm.requests, "post", lambda url, timeout, **kw: seen.append(timeout) or Reply())
    LLMClient(base_url="http://localhost:1/v1", model="m", api_key="", extra_params={}).generate("s", "u")
    assert seen == [45.0]


# --- Qdrant: no key over plain http, REST only ---


@pytest.mark.parametrize("url", ["http://cluster.example:6333", "HTTP://cluster.example", "http://10.0.0.5:6333",
                                 "cluster.example:6333"])
def test_a_key_over_plain_http_is_refused_without_url_or_key(url):
    with pytest.raises(StoreError) as e:
        store_mod.connect(url=url, api_key=FAKE_QDRANT_KEY)
    msg = str(e.value)
    assert "refusing to send QDRANT_API_KEY over plain http" in msg
    assert FAKE_QDRANT_KEY not in msg and "cluster.example" not in msg and "10.0.0.5" not in msg


class RecordingClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.mark.parametrize("url, key", [("http://localhost:6333", FAKE_QDRANT_KEY),
                                      ("http://127.0.0.1:6333", FAKE_QDRANT_KEY),
                                      ("https://cluster.example:6333", FAKE_QDRANT_KEY),
                                      ("http://qdrant:6333", "")])  # compose: no key
def test_https_localhost_or_no_key_connect_over_rest(monkeypatch, url, key):
    monkeypatch.setattr("qdrant_client.QdrantClient", RecordingClient)
    client = store_mod.connect(url=url, api_key=key)
    assert client.kwargs["prefer_grpc"] is False and client.kwargs["url"] == url


def test_migrate_refuses_a_key_over_plain_http(monkeypatch, capsys):
    monkeypatch.setattr(config, "QDRANT_URL", "http://cluster.example:6333")
    monkeypatch.setattr(config, "QDRANT_API_KEY", FAKE_QDRANT_KEY)
    monkeypatch.setattr(sys, "argv", ["migrate", "--to", "http://cluster.example:6333"])
    monkeypatch.setattr(migrate, "connect", lambda *a, **k: store_mod.connect(**{**k, "path": ":memory:"}))
    with pytest.raises(SystemExit) as e:
        migrate.main()
    assert "refusing to send QDRANT_API_KEY over plain http" in str(e.value)
    assert FAKE_QDRANT_KEY not in str(e.value) and "cluster.example" not in str(e.value)


# --- Dockerfile $PORT and railway.json ---


def test_dockerfile_listens_and_health_checks_on_port_with_8000_default():
    text = (ROOT / "Dockerfile").read_text()
    cmd = re.search(r"^CMD (.+)$", text, re.M).group(1)
    assert json.loads(cmd)[:2] == ["sh", "-c"] and "exec uvicorn" in cmd and "${PORT:-8000}" in cmd
    check = re.search(r"HEALTHCHECK .*\n\s+CMD (.+)$", text, re.M).group(1)
    assert "os.getenv('PORT') or '8000'" in check and "/health" in check


def test_railway_json_builds_the_dockerfile_checks_health_and_restarts_on_failure():
    cfg = json.loads((ROOT / "railway.json").read_text())
    assert cfg["build"] == {"builder": "DOCKERFILE", "dockerfilePath": "Dockerfile"}
    deploy = cfg["deploy"]
    assert (deploy["healthcheckPath"], deploy["healthcheckTimeout"]) == ("/health", 120)
    assert deploy["restartPolicyType"] == "ON_FAILURE" and 3 <= deploy["restartPolicyMaxRetries"] <= 5
    assert "startCommand" not in deploy  # the Dockerfile CMD reads $PORT


def test_env_example_lists_the_new_settings_blank():
    lines = dict(line.split("=", 1) for line in (ROOT / ".env.example").read_text().splitlines()
                 if "=" in line and not line.startswith("#"))
    for name in ("LLM_DAILY_TOKEN_BUDGET", "LLM_TIMEOUT", "LLM_MAX_RETRIES", "LLM_MAX_RETRY_WAIT", "LLM_MAX_TOKENS"):
        assert lines[name] == "", name


# --- Qdrant keep-alive workflow ---


def keepalive():
    import yaml
    return yaml.safe_load((ROOT / ".github" / "workflows" / "qdrant-keepalive.yml").read_text())


def test_keepalive_runs_every_3_days_and_by_hand():
    triggers = keepalive()[True]  # PyYAML reads the key `on` as True
    assert triggers["schedule"] == [{"cron": "23 7 */3 * *"}] and "workflow_dispatch" in triggers
    assert keepalive()["permissions"] == {"contents": "read"}


def test_keepalive_reads_qdrant_directly_with_secrets_and_prints_nothing_secret():
    step = keepalive()["jobs"]["count"]["steps"][0]
    assert step["env"]["QDRANT_URL"] == "${{ secrets.QDRANT_URL }}"
    assert step["env"]["QDRANT_API_KEY"] == "${{ secrets.QDRANT_API_KEY }}"
    script = step["run"]
    assert "/points/count" in script and '"api-key": key' in script and "https://" in script
    assert "railway" not in script.lower() and "set -x" not in script
    printed = re.findall(r"(?:print|sys\.exit)\((.*)\)", script)
    assert printed and not any(re.search(r"\b(url|key|request|headers)\b", p) for p in printed), printed


def test_keepalive_script_prints_only_the_count(monkeypatch, capsys):
    """Runs the step's Python against a fake response: output is the count, never the URL or key."""
    import io
    import urllib.request
    script = keepalive()["jobs"]["count"]["steps"][0]["run"]
    seen = []

    def fake_urlopen(request, timeout):
        seen.append((request.full_url, request.get_header("Api-key")))
        return io.BytesIO(b'{"result": {"count": 6850}}')
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("QDRANT_URL", "https://cluster.example:6333/")
    monkeypatch.setenv("QDRANT_API_KEY", FAKE_QDRANT_KEY)
    monkeypatch.setenv("ALIAS", "corpus_v1__nomic-v1.5")
    exec(compile(script, "keepalive", "exec"), {})
    out = capsys.readouterr().out
    assert out == "ok: 6850 points\n"
    assert seen == [("https://cluster.example:6333/collections/corpus_v1__nomic-v1.5/points/count", FAKE_QDRANT_KEY)]
