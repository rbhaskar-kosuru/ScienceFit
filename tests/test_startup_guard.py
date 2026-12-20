"""S12: on Railway the API refuses to start while API_SHARED_SECRET, LLM_DAILY_TOKEN_BUDGET or LLM_PROMPT_VERSION
is blank or missing; the error names the setting(s), never a value. Off Railway nothing changes. Fake values only."""
import logging

import pytest
from fastapi.testclient import TestClient
from src import api, config

FAKE = {"API_SHARED_SECRET": "fake-secret", "LLM_DAILY_TOKEN_BUDGET": "100000", "LLM_PROMPT_VERSION": "v9"}


def set_env(monkeypatch, railway: str = "production", **overrides):
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_NAME", railway)
    for name, value in {**FAKE, **overrides}.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


class FakeExit:
    def __init__(self):
        self.codes = []

    def __call__(self, code: int) -> None:
        self.codes.append(code)


@pytest.mark.parametrize("name", config.REQUIRED_ON_RAILWAY)
@pytest.mark.parametrize("value", ["", "  ", None])
def test_on_railway_a_blank_or_missing_setting_refuses_to_start(monkeypatch, caplog, name, value):
    set_env(monkeypatch, **{name: value})
    fake_exit = FakeExit()
    with caplog.at_level(logging.ERROR, logger="sciencefit"):
        assert api.refuse_unsafe_start(exit=fake_exit)
    assert fake_exit.codes == [1]
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and name in errors[0]
    for other, fake_value in FAKE.items():
        assert fake_value not in errors[0]
        if other != name:
            assert other not in errors[0]


def test_every_missing_setting_is_named(monkeypatch, caplog):
    set_env(monkeypatch, API_SHARED_SECRET="", LLM_DAILY_TOKEN_BUDGET="", LLM_PROMPT_VERSION="")
    with caplog.at_level(logging.ERROR, logger="sciencefit"):
        assert api.refuse_unsafe_start(exit=FakeExit())
    assert api.missing_on_railway() == list(config.REQUIRED_ON_RAILWAY)


def test_on_railway_with_all_settings_it_starts(monkeypatch):
    set_env(monkeypatch)
    fake_exit = FakeExit()
    assert not api.refuse_unsafe_start(exit=fake_exit)
    assert fake_exit.codes == []


@pytest.mark.parametrize("variable", ["RAILWAY_ENVIRONMENT_NAME", "RAILWAY_ENVIRONMENT"])
def test_either_railway_variable_counts(monkeypatch, variable):
    monkeypatch.setenv(variable, "production")
    monkeypatch.setenv("API_SHARED_SECRET", "")
    assert config.on_railway()
    assert api.missing_on_railway() == ["API_SHARED_SECRET", "LLM_DAILY_TOKEN_BUDGET", "LLM_PROMPT_VERSION"]


def test_off_railway_blank_settings_still_start(monkeypatch):
    set_env(monkeypatch, railway="", API_SHARED_SECRET="", LLM_DAILY_TOKEN_BUDGET="", LLM_PROMPT_VERSION="")
    monkeypatch.setenv("RAILWAY_ENVIRONMENT", "")
    fake_exit = FakeExit()
    assert not api.refuse_unsafe_start(exit=fake_exit)
    assert fake_exit.codes == []


def test_the_lifespan_runs_the_guard_before_loading(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "refuse_unsafe_start", lambda: calls.append("guard"))
    monkeypatch.setattr(api, "start_loading", lambda state: calls.append("load"))
    with TestClient(api.app):
        pass
    assert calls == ["guard", "load"]
