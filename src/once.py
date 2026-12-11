"""Once-only runs: the locked judge half and the 30 sealed questions are scored once each. A marker file under
evals/runs/once/ (gitignored) is written before the run starts; a second run refuses unless `force` (Bhaskar only).
A run that crashes after its marker still counts as used: rerunning it needs Bhaskar's decision."""
import json
from pathlib import Path

from . import config
from . import trace as tr

ONCE_DIR = config.ROOT / "evals" / "runs" / "once"


class AlreadyUsed(RuntimeError):
    """The set was already scored once (its marker exists)."""


def marker(name: str, folder: Path | None = None) -> Path:
    return (folder or ONCE_DIR) / f"{name}.json"


def claim(name: str, force: bool = False, folder: Path | None = None) -> Path:
    """Writes the marker, or raises AlreadyUsed if it exists and `force` is False."""
    path = marker(name, folder)
    if path.exists() and not force:
        raise AlreadyUsed(f"refused: {name} was already run once ({path.name}); a rerun needs --force (Bhaskar)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "started": tr.now(), "forced": bool(force and path.exists())}) + "\n")
    return path


def finish(path: Path, summary: dict) -> None:
    """Adds the finished time and a counts-only summary to the marker."""
    data = json.loads(path.read_text())
    data.update({"finished": tr.now(), "summary": summary})
    path.write_text(json.dumps(data) + "\n")
