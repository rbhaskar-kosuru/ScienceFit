"""One logging config for the API: plain one-line records on stdout under the "sciencefit" logger, level from
config.LOG_LEVEL. Railway keeps stdout 7 days; nothing is written to a file. Never log an IP, a header, a key or a
question here: the per-question record is the ask_trace line (src/trace.py)."""
import logging
import sys

from . import config

ROOT = "sciencefit"
FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get(name: str) -> logging.Logger:
    """A child of the "sciencefit" logger, e.g. get("api") → sciencefit.api."""
    return logging.getLogger(f"{ROOT}.{name}")


def level_from(name: str) -> int:
    """An unknown LOG_LEVEL falls back to INFO instead of failing the startup."""
    level = logging.getLevelName(name.strip().upper())
    return level if isinstance(level, int) else logging.INFO


def setup(level: str | None = None) -> logging.Logger:
    """Idempotent: a second call only resets the level. Records still propagate to the root logger (pytest's caplog
    reads them there); uvicorn leaves the root without handlers, so nothing prints twice."""
    logger = logging.getLogger(ROOT)
    logger.setLevel(level_from(level or config.LOG_LEVEL))
    if not any(getattr(h, "_sciencefit", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(FORMAT))
        handler._sciencefit = True
        logger.addHandler(handler)
    return logger
