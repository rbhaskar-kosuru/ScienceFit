"""Curation manifest: the metadata bridge between curate.py and ingest.py.

Every paper curation has judged is listed, with `included` and, when excluded, a `reason`.
"""
import os
import json
from pathlib import Path

from . import config


def load(path: Path = config.MANIFEST_PATH) -> list[dict]:
    if not path.exists():
        return []
    records = json.loads(path.read_text())
    return [r for r in records if r.get("paper_id")]  # pre-v2 entries have no stable ID


def save(records: list[dict], path: Path = config.MANIFEST_PATH) -> None:
    """Write to a temp file, then swap it in, so a crash mid-write never leaves a half-written manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, indent=2))
    os.replace(tmp, path)


# Fields a corpus snapshot keeps: metadata only. Anything else (an abstract, XML or PDF text, a future field) is
# dropped, so a snapshot can never carry paper text. gate_include/gate_exclude are the gate's own keyword hits.
SNAPSHOT_FIELDS = (
    "paper_id", "included", "reason", "score", "openalex_id", "doi", "pmid", "pmcid", "title", "first_author", "year",
    "journal", "citations", "citations_per_year", "design", "design_source", "design_evidence", "design_conflict",
    "pubtypes", "population", "is_oa",
    "retracted", "text_source", "pdf_url", "pdf_file", "pdf_note", "xml_note", "title_only", "found_by", "gate_pass",
    "gate_include", "gate_exclude", "llm_label", "llm_population", "llm_reason", "llm_override", "keep_note", "recheck",
)


def snapshot(records: list[dict]) -> list[dict]:
    """Every judged record, metadata fields only, in manifest order."""
    return [{k: r[k] for k in SNAPSHOT_FIELDS if k in r} for r in records]


def freeze(out_dir: Path, path: Path = config.MANIFEST_PATH) -> Path:
    """Write `out_dir`/manifest.json: a metadata-only snapshot of the manifest (a frozen corpus version)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "manifest.json"
    out.write_text(json.dumps(snapshot(load(path)), indent=2, ensure_ascii=False) + "\n")
    return out


def included(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("included")]


def excluded(records: list[dict]) -> list[dict]:
    return [r for r in records if not r.get("included")]


if __name__ == "__main__":  # python -m src.manifest corpus/v1
    import sys
    print(freeze(Path(sys.argv[1])))
