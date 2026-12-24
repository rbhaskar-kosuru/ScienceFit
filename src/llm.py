"""Generic LLM client: any OpenAI-compatible chat-completions API. Switching provider is a .env change only."""
import re
import time
from urllib.parse import urlsplit

import requests

from . import config, logs

log = logs.get("llm")

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}  # never sent the API key
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
THINK_END = re.compile(r"^.*</think>", re.S | re.I)   # opening tag missing: some chat templates swallow it
THINK_START = re.compile(r"<think>.*$", re.S | re.I)  # never closed: the output was cut off mid-reasoning


class LLMError(RuntimeError):
    """Exception type + HTTP status (+ "timeout") only: never the provider's error body (it can name the account or
    the request), request headers or the API key. `status` is the HTTP status, if there was a reply."""
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LLMQuotaError(LLMError):
    """HTTP 429 with a Retry-After longer than LLM_MAX_RETRY_WAIT: the provider's daily quota is spent. Never
    retried; the API answers "daily limit"."""


class LLMClient:
    """Unset arguments come from config (i.e. .env)."""
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 extra_params: dict | None = None, sleep=time.sleep):
        self.url = (base_url or config.LLM_BASE_URL).rstrip("/") + "/chat/completions"
        self.model = model or config.LLM_MODEL
        self.extra_params = config.LLM_EXTRA_PARAMS if extra_params is None else extra_params
        self._api_key = config.LLM_API_KEY if api_key is None else api_key
        self._sleep = sleep
        self.last_usage: dict = {}  # token counts of the last answer, if the provider reports them
        self.last_limits: dict = {}  # the provider's x-ratelimit-* headers of the last reply (counts, no secrets)
        # None = read from config at call time; the claim checker sets its own (short timeout, no retries)
        self.timeout: float | None = None
        self.max_retries: int | None = None

    def generate(self, system: str, prompt: str) -> str:
        self.last_usage = {}  # a failed call leaves no stale count behind
        cap = {"max_tokens": config.LLM_MAX_TOKENS} if config.LLM_MAX_TOKENS else {}
        data = self._post({
            "temperature": config.LLM_TEMPERATURE,
            "seed": config.LLM_SEED,
            **cap,
            **self.extra_params,
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
        })
        usage = data.get("usage") if isinstance(data, dict) else None
        self.last_usage = usage if isinstance(usage, dict) else {}
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""  # any separate reasoning field is ignored
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMError(f"LLM {self.model}: unexpected response shape") from None
        answer = strip_reasoning(content)
        if not answer:
            raise LLMError(f"LLM {self.model}: empty answer (finish_reason={choice.get('finish_reason')})")
        return answer

    def _post(self, payload: dict) -> dict:
        send_key = self._api_key and urlsplit(self.url).hostname not in LOCAL_HOSTS
        headers = {"Authorization": f"Bearer {self._api_key}"} if send_key else {}
        retries = config.LLM_MAX_RETRIES if self.max_retries is None else self.max_retries
        timeout = config.LLM_TIMEOUT if self.timeout is None else self.timeout
        for attempt in range(retries + 1):
            try:
                r = requests.post(self.url, json=payload, headers=headers, timeout=timeout, allow_redirects=False)
            except (requests.RequestException, ValueError) as e:  # only the type: the exception holds the request
                raise LLMError(f"LLM {self.model}: request failed ({failure_name(e)})") from None
            self.last_limits = rate_limits(r)
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    raise LLMError(f"LLM {self.model}: response is not JSON") from None
            delay = retry_delay(r, attempt)
            if r.status_code == 429 and delay > config.LLM_MAX_RETRY_WAIT:
                raise LLMQuotaError(f"LLM {self.model}: HTTP 429, daily quota (retry after {delay:.0f}s)", 429)
            retryable = r.status_code == 429 or r.status_code >= 500
            if not retryable or attempt == retries or delay > config.LLM_MAX_RETRY_WAIT:
                raise LLMError(f"LLM {self.model}: HTTP {r.status_code}{auth_hint(r.status_code)}", r.status_code)
            log.warning("LLM HTTP %s, retry %d/%d in %.1fs", r.status_code, attempt + 1, retries, delay)
            self._sleep(delay)


def warn_rate_limited(logger, role: str, e: Exception) -> bool:
    """A call skipped on HTTP 429 (per-minute or daily): one warning naming the model's role and the status only,
    so a silent fail-open shows in the logs. False for any other failure (the caller logs it)."""
    if getattr(e, "status", None) != 429:
        return False
    logger.warning("%s skipped: HTTP 429", role)
    return True


def auth_hint(status: int) -> str:
    return " (check LLM_API_KEY)" if status in (401, 403) else ""


def failure_name(e: Exception) -> str:
    """A failed request: its type, plus "timeout" for a timeout. Never its message: it holds the URL."""
    return f"{type(e).__name__}, timeout" if isinstance(e, requests.Timeout) else type(e).__name__


def rate_limits(r: requests.Response) -> dict:
    """x-ratelimit-* headers (Groq: requests per day, tokens per minute, remaining, reset): counts only."""
    headers = getattr(r, "headers", None) or {}
    return {k.lower(): v for k, v in headers.items() if k.lower().startswith("x-ratelimit-")}


def retry_delay(r: requests.Response, attempt: int) -> float:
    """Retry-After in seconds if the provider sent one, else 1, 2, 4, 8… seconds."""
    try:
        return max(0.0, float(r.headers["Retry-After"]))
    except (KeyError, ValueError):  # missing, or the HTTP-date form
        return float(2 ** attempt)


def strip_reasoning(text: str) -> str:
    for pattern in (THINK_BLOCK, THINK_END, THINK_START):
        text = pattern.sub("", text)
    return text.strip()


def generate(system: str, prompt: str) -> str:
    return LLMClient().generate(system, prompt)
