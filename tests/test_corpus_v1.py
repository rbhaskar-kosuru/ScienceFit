"""Corpus v1 is frozen: the committed snapshot lists 100 included papers and holds metadata only."""
import json
from pathlib import Path

from src import manifest

SNAPSHOT = Path(__file__).resolve().parent.parent / "corpus" / "v1" / "manifest.json"
TEXT_FIELDS = {"abstract", "text", "full_text", "body", "xml", "pdf_text", "content", "chunks", "sections", "passage"}


def records():
    return json.loads(SNAPSHOT.read_text())


def test_snapshot_has_100_included_papers_with_unique_ids():
    rs = records()
    included = [r for r in rs if r["included"]]
    assert len(included) == 100
    assert len({r["paper_id"] for r in rs}) == len(rs)
    assert all(r.get("reason") for r in rs if not r["included"])  # every exclusion says why
    assert all(r["text_source"] in ("xml", "pdf", "abstract") for r in included)


def test_snapshot_holds_no_paper_text():
    for r in records():
        assert set(r) <= set(manifest.SNAPSHOT_FIELDS), set(r) - set(manifest.SNAPSHOT_FIELDS)
        assert not set(r) & TEXT_FIELDS
        for k, v in r.items():
            values = v if isinstance(v, list) else [v]
            for x in values:  # metadata is short: the longest real value is a title (~210 chars)
                assert not isinstance(x, str) or len(x) <= 300, (r["paper_id"], k)


def test_snapshot_drops_unknown_and_text_fields():
    rec = {"paper_id": "a_2020", "included": True, "title": "T", "abstract": "long text", "xml": "<body/>", "new": 1}
    assert manifest.snapshot([rec]) == [{"paper_id": "a_2020", "included": True, "title": "T"}]
