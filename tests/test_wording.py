"""Tracked and new (untracked, not ignored) text never calls ScienceFit a solo project or names an AI coding
assistant. The only allowed hits: the ignore files listing the private notes (so they are never committed or copied
into the image) and the web test that checks the About page for the same phrase."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from src import config

BANNED = re.compile(r"solo|claude|anthropic|ai assistant|ai-assisted|copilot", re.I)
IGNORE_FILES = {".gitignore", ".dockerignore"}
IGNORE_ENTRIES = {"CLAUDE.md", ".claude/"}
ALLOWED_LINES = {("web/tests/settings.test.ts", 'expect(html).not.toContain("solo project");')}
THIS_FILE = "tests/test_wording.py"


def repo_files(root: Path = config.ROOT) -> list[str]:
    """Tracked files plus new files git doesn't ignore, so a file not yet committed is checked too."""
    if not shutil.which("git") or not (root / ".git").exists():
        pytest.skip("not a git checkout")
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
    out = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
    return [name for name in out.stdout.splitlines() if name != THIS_FILE]


def allowed(name: str, line: str) -> bool:
    if name in IGNORE_FILES:
        return line in IGNORE_ENTRIES
    return (name, line) in ALLOWED_LINES


def banned_lines(name: str, root: Path = config.ROOT) -> list[str]:
    path = root / name
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
        return []  # binary files (images, fonts) and files deleted in the working tree
    return [f"{name}: {line.strip()[:80]}" for line in text.splitlines()
            if BANNED.search(line) and not allowed(name, line.strip())]


def test_tracked_text_has_no_banned_wording():
    hits = [hit for name in repo_files() for hit in banned_lines(name)]
    assert hits == []


def test_new_uncommitted_file_is_checked(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git not installed")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("ignored.md\n", encoding="utf-8")
    (tmp_path / "new.md").write_text("A solo project.\n", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("A solo project.\n", encoding="utf-8")
    names = repo_files(tmp_path)
    assert "new.md" in names
    assert "ignored.md" not in names
    assert banned_lines("new.md", tmp_path) == ["new.md: A solo project."]
