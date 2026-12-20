"""Tracked text never calls ScienceFit a solo project or names an AI coding assistant. The only allowed hits: the
ignore files listing the private notes (so they are never committed or copied into the image) and the web test that
checks the About page for the same phrase."""
import re
import shutil
import subprocess

import pytest
from src import config

BANNED = re.compile(r"solo|claude|anthropic|ai assistant|ai-assisted|copilot", re.I)
IGNORE_FILES = {".gitignore", ".dockerignore"}
IGNORE_ENTRIES = {"CLAUDE.md", ".claude/"}
ALLOWED_LINES = {("web/tests/settings.test.ts", 'expect(html).not.toContain("solo project");')}
THIS_FILE = "tests/test_wording.py"


def tracked_files() -> list[str]:
    if not shutil.which("git") or not (config.ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "ls-files"], cwd=config.ROOT, capture_output=True, text=True, check=True)
    return [name for name in out.stdout.splitlines() if name != THIS_FILE]


def allowed(name: str, line: str) -> bool:
    if name in IGNORE_FILES:
        return line in IGNORE_ENTRIES
    return (name, line) in ALLOWED_LINES


def banned_lines(name: str) -> list[str]:
    path = config.ROOT / name
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
        return []  # binary files (images, fonts) and files deleted in the working tree
    return [f"{name}: {line.strip()[:80]}" for line in text.splitlines()
            if BANNED.search(line) and not allowed(name, line.strip())]


def test_tracked_text_has_no_banned_wording():
    hits = [hit for name in tracked_files() for hit in banned_lines(name)]
    assert hits == []
