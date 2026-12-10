"""Per-client rate limit for /ask: config.RATE_LIMIT_PER_MINUTE questions in any 60 s and config.RATE_LIMIT_PER_DAY
per UTC day, per client IP. Separate from the daily LLM token budget (src/budget.py), which caps the whole service.

Counts live in memory only (a restart or a sleep resets them). IPs are never logged or written to disk; in memory
each IP is kept only as a keyed hash (HMAC with a random per-process key), so even a memory dump holds no address.

The client IP (src/api.py rate_limit_key): the web page's server route sends the visitor's IP in
X-ScienceFit-Client-IP, used only when the request also carries a valid shared secret. Without it, today's rule:
behind Railway's proxy every request comes from the proxy, so the first X-Forwarded-For entry is used when
config.TRUST_FORWARDED_FOR is on (production); otherwise anyone could pick a new "IP" per request, so the socket peer.
"""
import hashlib
import hmac
import ipaddress
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from . import logs

log = logs.get("ratelimit")
MINUTE = 60.0
PER_MINUTE_TEXT = "You've asked a lot of questions; try again in a minute."
PER_DAY_TEXT = "Daily limit reached; try again tomorrow."


def utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def seconds_to_utc_midnight(now: float | None = None) -> int:
    now = time.time() if now is None else now
    return int(86400 - now % 86400) or 1


class RateLimited(Exception):
    """`limit` is "minute" or "day"; `retry_after` in seconds."""

    def __init__(self, limit: str, retry_after: int):
        super().__init__(limit)
        self.limit, self.retry_after = limit, retry_after

    @property
    def text(self) -> str:
        return PER_MINUTE_TEXT if self.limit == "minute" else PER_DAY_TEXT


@dataclass
class RateLimiter:
    """check(ip) records one question or raises RateLimited (a refused question is not counted). A limit of 0 or
    None is off."""
    per_minute: int | None
    per_day: int | None
    clock: Callable[[], float] = time.time
    today: Callable[[], str] = utc_today
    _key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    _recent: dict[str, deque] = field(default_factory=dict, repr=False)
    _daily: dict[str, int] = field(default_factory=dict, repr=False)
    _day: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def client_key(self, ip: str) -> str:
        return hmac.new(self._key, ip.encode(), hashlib.sha256).hexdigest()[:32]

    def check(self, ip: str) -> None:
        key, now = self.client_key(ip), self.clock()
        with self._lock:
            recent = self._recent_for(key, now)
            if self.per_minute and len(recent) >= self.per_minute:
                raise RateLimited("minute", max(1, int(MINUTE - (now - recent[0])) + 1))
            daily = self._daily_counts()
            if self.per_day and daily.get(key, 0) >= self.per_day:
                raise RateLimited("day", seconds_to_utc_midnight(now))
            recent.append(now)
            daily[key] = daily.get(key, 0) + 1

    def _recent_for(self, key: str, now: float) -> deque:
        """This client's question times in the last minute; drops every client's older entries, so memory stays
        bounded by the clients active in the last minute."""
        for k in list(self._recent):
            times = self._recent[k]
            while times and now - times[0] >= MINUTE:
                times.popleft()
            if not times and k != key:
                del self._recent[k]
        return self._recent.setdefault(key, deque())

    def _daily_counts(self) -> dict[str, int]:
        """Today's counts; a new UTC day starts empty."""
        day = self.today()
        if day != self._day:
            if self._day:
                log.info("new UTC day: per-day counts reset (%d clients yesterday)", len(self._daily))
            self._day, self._daily = day, {}
        return self._daily


def valid_ip(value: str) -> str | None:
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def client_ip(forwarded_for: str | None, peer: str | None, trust_forwarded: bool) -> str:
    """First X-Forwarded-For entry when trusted and a valid IP; else the socket peer; else "unknown"."""
    if trust_forwarded and forwarded_for:
        first = valid_ip(forwarded_for.split(",")[0])
        if first:
            return first
    return peer or "unknown"
