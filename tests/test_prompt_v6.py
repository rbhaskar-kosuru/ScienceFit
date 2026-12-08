"""Prompt v6 = v2 + the safety rule, without v2's "no medical disclaimers" line; v2 itself is unchanged."""
import hashlib
import re

from src.prompts import SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V6, get_prompt

V2_SHA256 = "4bf38baa61fffd3668df82c3783a9e39306709d54ba8754f28f6abf2e5fbd259"  # v2 as merged; never edit it


def test_v2_is_unchanged():
    assert hashlib.sha256(get_prompt("v2").system.encode()).hexdigest() == V2_SHA256


def test_v6_exists_and_uses_v2s_user_message():
    v6 = get_prompt("v6")
    assert v6.system == SYSTEM_PROMPT_V6 and v6.build is get_prompt("v2").build


def test_v6_has_the_safety_rule():
    rule = next(line for line in SYSTEM_PROMPT_V6.split("\n") if line.startswith("7. Safety:"))
    for words in ("health condition", "injury", "pain", "performance-enhancing drugs", "extreme diet",
                  "no personal advice", "doses", "cycles", "protocols", "train through pain", "doctor",
                  "physiotherapist", "registered dietitian", "General, safe findings"):
        assert words in rule, words


def test_v6_is_v2_plus_the_rule_minus_the_disclaimer_line():
    v2, v6 = SYSTEM_PROMPT_V2.split("\n"), SYSTEM_PROMPT_V6.split("\n")
    added = [line for line in v6 if line not in v2]
    removed = [line for line in v2 if line not in v6]
    assert [a[:10] for a in added] == ["7. Safety:", "Output onl"]
    assert len(removed) == 1 and "medical disclaimers" in removed[0]
    assert "disclaimer" not in SYSTEM_PROMPT_V6 and "moralize" not in SYSTEM_PROMPT_V6
    assert not re.search(r"\b[a-z][a-z0-9]*_\d{4}", SYSTEM_PROMPT_V6, re.I)
