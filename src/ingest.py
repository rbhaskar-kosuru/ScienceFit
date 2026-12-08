"""Ingest: included manifest papers → sections → chunks (never crossing a section) → embeddings → Qdrant.
Sections come from Europe PMC JATS XML when the manifest says text_source "xml" and data/xml/<paper_id>.xml is
usable (src/jats.py); otherwise from the PDF: strip line numbers, front matter and references, label sections;
otherwise from the saved abstract (data/abstracts/<paper_id>.txt), as one "abstract" section. Each chunk records
the text_source actually used.

Incremental: a paper is embedded only if it is new or its fingerprint changed (text source, text, chunking,
embedder); papers no longer included are deleted, unchanged ones skipped. `--rebuild` embeds everything into a new
collection and points the config.COLLECTION alias at it only when it is complete, so a failed run keeps the old
index. Local Qdrant is one process at a time: stop the API before ingesting.
"""
import re
import sys
import json
import hashlib
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Iterator, NamedTuple

from . import config, jats, manifest

logging.getLogger("pypdf").setLevel(logging.ERROR)  # silences malformed-PDF noise like /MediaBox warnings

META_FIELDS = ("title", "first_author", "year", "journal", "doi", "design", "score", "citations_per_year")

# Section headings as they come out of pypdf: on their own line, maybe after a line or section number.
FRONT_END = re.compile(r"^\s*(?:abstract|summary)\b", re.I | re.M)
REFERENCES = re.compile(r"^\s*(?:\d+\.?\s*)?(?:references|bibliography|literature cited|reference list)\b", re.I | re.M)
# Author manuscripts put tables and figures after the references; those are kept.
AFTER_REFERENCES = re.compile(r"^\s*(?:\d+\s+)?(?:table|figure|fig\.|appendix|supplementary)\s*[a-z]?\d*\b", re.I | re.M)


# Body section headings, compared with whitespace removed and lowercased: small-caps and letter-spaced headings
# come out of pypdf as "REsulT s" or "RESUL TS".
HEADING_LABELS = [
    (re.compile(r"abstract|summary"), "abstract"),
    (re.compile(r"introduction|background"), "introduction"),
    (re.compile(r"(?:(?:materials?|patients|subjects|participants)and)?methods?|methodsandmaterials|methodology"), "methods"),
    (re.compile(r"results?(?:anddiscussion)?"), "results"),
    (re.compile(r"discussion(?:andconclusions?)?|practicalapplications|limitations"), "discussion"),
]
CONCLUSION = re.compile(r"(?:summaryand)?conclusions?(?:and[a-z]+)?|concludingremarks")
KEYWORDS = re.compile(r"key[ \t]*words?[ \t]*:.*", re.I)
NUMBERED = re.compile(r"(\d{1,3}(?:\.\d{1,2})*)\.?(?=\D)")
TOPIC_LINE = re.compile(r"^[ \t]*(\d{1,2})\.?[ \t\xa0]+([A-Z][^\d\n]{2,80}?)[ \t]*\f?$", re.M)
AFFILIATION = re.compile(r"\b(?:department|university|school|institute|faculty|cent(?:re|er)|laboratory|college|hospital)\b", re.I)
TABLE_CAPTION = re.compile(r"^[ \t]*(?:\d{1,4}[ \t]+)?(?:Table|TABLE)[ \t\xa0]*\d+"
                           r"(?:[ \t\xa0]*[.:|]?[ \t\xa0]*(?:\(?[Cc]ontinued\)?|[A-Z‘“\"].*))?[ \t]*\f?$", re.M)
MID_SENTENCE = re.compile(r"(?:\(|\b(?:see|in|and|to|of|from|by|refer|per))\s*$", re.I)
ABSTRACT_MAX = 4000       # chars; with no keywords line or Introduction heading, headings count again after this
TABLE_PROSE_LINES = 6     # this many prose lines among 7 in a row end a table
AFTER_REFERENCES_MARK = "\f\f\n"  # split_sections puts it before tables/figures that follow the references
LINE_NUMBER = re.compile(r"^[ \t]*(\d{1,4})(?=[ \t]|$)[ \t]*", re.M)


def strip_line_numbers(text: str) -> str:
    """Author manuscripts number every line ("457 REFERENCES"). Strip them only when most lines start with an
    increasing number, so numeric table rows in ordinary PDFs are left alone."""
    lines = [line for line in text.splitlines() if line.strip()]
    numbers = [int(m.group(1)) for line in lines if (m := LINE_NUMBER.match(line))]
    if len(numbers) < 0.4 * len(lines) or len(numbers) < 2:
        return text
    rising = sum(b > a for a, b in zip(numbers, numbers[1:])) / (len(numbers) - 1)
    return LINE_NUMBER.sub("", text) if rising >= 0.8 else text


class Heading(NamedTuple):
    start: int
    label: str
    name: str           # squashed, lowercase: "materialsandmethods"
    number: str | None  # "2", "4.3" or None


def find_headings(text: str) -> list[Heading]:
    """Lines that are nothing but a section heading, maybe numbered, letter-spaced, or broken over several very
    short lines (small caps)."""
    found, pos, lines = [], 0, []
    for line in text.split("\n"):
        lines.append((pos, "".join(line.split())))
        pos += len(line) + 1
    for i, (start, squashed) in enumerate(lines):
        if heading := _heading(start, squashed):
            found.append(heading)
        elif 0 < len(squashed) <= 5:
            for n in range(2, 7):
                parts = [s for _, s in lines[i:i + n]]
                if any(not 0 < len(s) <= 5 for s in parts):
                    break
                if heading := _heading(start, "".join(parts)):
                    found.append(heading)
                    break
    return found


def _heading(start: int, squashed: str) -> Heading | None:
    if not squashed or len(squashed) > 45:
        return None
    m = NUMBERED.match(squashed)
    title = squashed[m.end():] if m else squashed
    if not title[:1].isupper():  # a wrapped sentence, not a heading
        return None
    name = title.rstrip(":.").lower()
    label = heading_label(name)
    return Heading(start, label, name, m.group(1) if m else None) if label else None


def heading_label(name: str) -> str | None:
    """Section label for a heading squashed to lowercase without spaces ("materialsandmethods"); None if no match.
    Conclusions count as discussion. Shared with src/jats.py, which gets its headings from <sec><title>."""
    return next((label for pattern, label in HEADING_LABELS if pattern.fullmatch(name)),
                "discussion" if CONCLUSION.fullmatch(name) else None)


def body_headings(text: str) -> list[Heading]:
    """The headings that really start a section: one per label, in reading order, plus numbered topic sections."""
    headings = find_headings(text)
    numbered = [h for h in headings if h.number and h.number.isdigit() and int(h.number) <= 15]
    if len(numbered) < 2 or any(int(a.number) >= int(b.number) for a, b in zip(numbered, numbered[1:])):
        numbered = []  # not a numbered paper (or stray manuscript line numbers)
    abstract = next((h for h in headings if h.label == "abstract" and h.start < len(text) / 4), None)
    end = _abstract_end(text, abstract, headings, numbered) if abstract else 0
    by_number = {h.label for h in numbered}

    kept, seen = [], set()
    for i, h in enumerate(headings):
        if h.label == "abstract" or h.start < end or h.label in seen:
            continue
        if h.label in by_number and h not in numbered:
            continue  # e.g. a "Conclusion" table column in a paper whose real one is "5 Conclusion"
        if CONCLUSION.fullmatch(h.name) and any(x.label == "results" or x.name.startswith("discussion") for x in headings[i + 1:]):
            continue  # conclusions come last
        kept.append(h)
        seen.add(h.label)
    if abstract:
        kept.insert(0, abstract)
        if not any(h.start == end for h in kept) and end < len(text) and "introduction" not in seen:
            kept.append(Heading(end, "introduction", "", None))  # abstract over, but no Introduction heading
    if numbered:
        kept += _topic_headings(text, numbered, headings)
    return sorted(kept)


def _abstract_end(text: str, abstract: Heading, headings: list[Heading], numbered: list[Heading]) -> int:
    """Where an abstract stops. Its own "Methods"/"Results" lines (a structured abstract) don't end it; a numbered
    heading, an Introduction heading or the keywords line does. Otherwise the first heading after ABSTRACT_MAX."""
    later = [h for h in headings if h.start > abstract.start]
    ends = [h.start for h in later if h in numbered or h.name == "introduction"][:1]
    limit = min(ends, default=len(text))
    keywords = KEYWORDS.search(text, abstract.start, min(limit, abstract.start + 2 * ABSTRACT_MAX))
    if keywords:
        after = next((h.start for h in later if h.label == "introduction" and 0 <= h.start - keywords.end() < 2500), None)
        ends.append(after or keywords.end())
    return min(ends) if ends else next((h.start for h in later if h.start > abstract.start + ABSTRACT_MAX), len(text))


def _topic_headings(text: str, numbered: list[Heading], headings: list[Heading]) -> list[Heading]:
    """Narrative reviews have topic sections ("2 Training Frequency") between "1 Introduction" and the conclusion.
    Each ends the introduction and counts as discussion. Ignored while a Methods/Results heading is still to come."""
    taken = {int(h.number): h.start for h in numbered}
    last_special = max((h.start for h in headings if h in numbered and h.label in ("methods", "results")), default=-1)
    lines = [(m.start(), int(m.group(1)), m.group(2)) for m in TOPIC_LINE.finditer(text)]
    topics, k, pos = [], min(taken), taken[min(taken)]
    while True:
        k += 1
        if k in taken:
            pos = taken[k]
            continue
        stop = min((p for n, p in taken.items() if n > k), default=len(text))
        match = next((start for j, (start, n, title) in enumerate(lines)
                      if n == k and pos < start < stop and not AFFILIATION.search(title) and not title.rstrip().endswith((",", ".", ";"))
                      and not any(n2 == k + 1 and start2 - start < 300 for start2, n2, _ in lines[j + 1:j + 2])), None)
        if match is None:
            return topics
        pos = match
        if match > last_special:
            topics.append(Heading(match, "discussion", "", str(k)))


def is_prose(line: str) -> bool:
    """A line of running text rather than a table row: long, mostly letters, several lowercase words."""
    s = line.strip()
    letters = sum(c.isalpha() for c in s)
    return len(s) >= 38 and letters >= 0.8 * len(s.replace(" ", "")) and len(re.findall(r"\b[a-z]{2,}\b", s)) >= 5


def table_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of tables: from a "Table N" caption to the end of the page, or until running text resumes.
    Everything after the references marker counts too. Needs the form feeds _extract puts between pages."""
    mark = text.find(AFTER_REFERENCES_MARK)
    body_end = mark if mark >= 0 else len(text)
    spans = []
    for m in TABLE_CAPTION.finditer(text, 0, body_end):
        page_start = text.rfind("\f", 0, m.start()) + 1
        page_end = text.find("\f", m.start(), body_end)
        page_end = body_end if page_end < 0 else page_end + 1
        before, rest = text[page_start:m.start()], text[m.end():page_end].split("\n")
        if re.fullmatch(r"\s*table[ \t\xa0]*\d+\.\s*", m.group(), re.I) or MID_SENTENCE.search(before) \
                or sum(map(is_prose, rest[1:9])) >= 4:
            continue  # the text mentions a table at a line break
        start = page_start if len(before) < 400 and sum(map(is_prose, before.split("\n"))) < 3 else m.start()
        end, pos, recent = page_end, m.end(), []
        for line in rest:
            recent = [*recent, (pos, is_prose(line))][-TABLE_PROSE_LINES - 1:]
            if sum(prose for _, prose in recent) == TABLE_PROSE_LINES:
                end = next(p for p, prose in recent if prose)
                break
            pos += len(line) + 1
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return spans + ([(mark, len(text))] if mark >= 0 else [])


def label_sections(text: str) -> list[tuple[str, str]]:
    """[(label, text)] in reading order. Labels: abstract, introduction, methods, results, discussion, table
    (tables, and figures/appendices after the references), and "unknown" before the first heading."""
    spans = table_spans(text)
    marks = [(0, "unknown"), *((h.start, h.label) for h in body_headings(text)
                               if not any(a <= h.start < b for a, b in spans))]
    cuts = sorted({0, len(text), *(p for p, _ in marks), *(p for span in spans for p in span)})
    out: list[tuple[str, str]] = []
    for a, b in zip(cuts, cuts[1:]):
        label = "table" if any(s <= a < e for s, e in spans) else [lab for p, lab in marks if p <= a][-1]
        piece = text[a:b]
        if out and (out[-1][0] == label or len(piece.strip()) < 60 and label == "table"):
            out[-1] = (out[-1][0], out[-1][1] + piece)
        elif piece.strip():
            out.append((label, piece))
    return out


# Second-hand: text that reports other people's studies. Citation = "Smith et al.", "(Smith, 2019)", "[12, 13]",
# "(12–14)" or a superscript number stuck to a word ("strategies12–14").
NUMBERS = r"\d{1,3}(?:\s*[,;–-]\s*\d{1,3})*"
CITED_STUDY = re.compile(rf"\bet\s+al\b|\([^()]*\b(?:19|20)\d\d[a-z]?\b[^()]*\)|\[\s*{NUMBERS}\s*\]|\(\s*{NUMBERS}\s*\)"
                         rf"|[a-z]{{4,}}[.,]?{NUMBERS}(?![\d.%])")
OWN_WORK = re.compile(r"\b(?:we|our|(?:the|this) (?:present|current) (?:study|review|meta|analysis|investigation|work|results|findings)"
                      r"|this (?:study|review|meta|investigation|analysis))\b", re.I)
SENTENCE_END = re.compile(r"(?<!\bal)(?<!\bvs)(?<!\bFig)(?<!\bi\.e)(?<!\be\.g)[.!?]\s+(?=[A-Z])")
SECONDHAND_SHARE = 0.5


def is_secondhand(text: str, section: str = "unknown") -> bool:
    """True if sentences that cite other studies, and don't talk about the paper's own work, make up at least
    SECONDHAND_SHARE of the chunk's characters. Never set for tables (their label already sets them apart) or
    methods (which cite tools and protocols, not findings)."""
    if section in ("table", "methods"):
        return False
    sentences = [s for s in SENTENCE_END.split(text) if s.strip()]
    cited = sum(len(s) for s in sentences if CITED_STUDY.search(s) and not OWN_WORK.search(s))
    return cited >= SECONDHAND_SHARE * max(sum(map(len, sentences)), 1)


def contextual_header(title: str | None, section: str | None) -> str:
    """"Paper: <title>. Section: <section>.\n", prepended to a chunk for embedding and reranking (not stored),
    so a chunk that says "we found..." still carries what paper and section it comes from. Unknown parts are left out."""
    parts = [f"Paper: {title}." if title else "", f"Section: {section}." if section and section != "unknown" else ""]
    header = " ".join(p for p in parts if p)
    return header + "\n" if header else ""


def split_sections(text: str) -> tuple[str, str, str]:
    """(front matter, body, references). Front matter is everything before an Abstract/Summary heading in the
    first quarter; with no such heading (e.g. Frontiers) nothing is cut, so an unlabelled abstract survives.
    References start at the first such heading in the second half and run to the next table/figure/appendix."""
    n = len(text)
    front = FRONT_END.search(text, 0, n // 4)
    start = front.start() if front else 0
    refs = REFERENCES.search(text, max(start, n // 2))
    if not refs:
        return text[:start], text[start:], ""
    after = AFTER_REFERENCES.search(text, refs.end())
    end = after.start() if after else n
    after_text = AFTER_REFERENCES_MARK + text[end:] if end < n else ""
    return text[:start], text[start:refs.start()] + after_text, text[refs.start():end]


class Chunker:
    """The default: fixed character windows with overlap, whitespace collapsed, within one section."""
    def __init__(self, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP):
        self.size = size
        self.overlap = overlap

    def signature(self) -> list:
        return [self.size, self.overlap]

    def chunk(self, label: str, text: str, wrapped: bool = False, header: str = "") -> list[str]:
        return self.split(text)

    def split(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) <= self.size:
            return [text] if text else []
        step = self.size - self.overlap
        return [text[i:i + self.size] for i in range(0, len(text), step) if text[i:i + self.size]]


class PaperLoader:
    """Yields (paper_id, [(label, text)], metadata) for papers the manifest marks as included. `sources` records
    where each paper's text came from: "xml", "pdf" or "abstract" (also in the metadata, as text_source)."""

    def __init__(self, papers_dir: Path = config.PAPERS_DIR, records: list[dict] | None = None,
                 xml_dir: Path = config.XML_DIR, abstracts_dir: Path = config.ABSTRACTS_DIR):
        self.papers_dir, self.xml_dir, self.abstracts_dir = papers_dir, xml_dir, abstracts_dir
        self.records = manifest.load() if records is None else records
        self.sources: dict[str, str] = {}

    def load(self) -> Iterator[tuple[str, list[tuple[str, str]], dict]]:
        for r in sorted(manifest.included(self.records), key=lambda r: r["paper_id"]):
            sections, source = self._from_xml(r), "xml"
            pdf = self.papers_dir / (r.get("pdf_file") or "")
            if sections is None and r.get("pdf_file") and pdf.is_file():
                sections, source = label_sections(split_sections(strip_line_numbers(self._extract(pdf)))[1]), "pdf"
            abstract = self.abstracts_dir / f"{r['paper_id']}.txt"
            if sections is None and abstract.is_file() and abstract.read_text().strip():
                sections, source = [("abstract", abstract.read_text().strip())], "abstract"
            if sections is None:
                print(f"Warning: {r['paper_id']} is included but has no XML, PDF or abstract on disk; skipped.")
                continue
            if source != r.get("text_source", source):
                print(f"Warning: {r['paper_id']}: manifest says {r.get('text_source')}, read from {source}.")
            self.sources[r["paper_id"]] = source
            yield r["paper_id"], sections, {**self._meta(r), "text_source": source}

    def _from_xml(self, record: dict) -> list[tuple[str, str]] | None:
        """Sections from the saved JATS XML, or None (then the PDF is used) if the manifest says pdf, or the file
        is missing or unusable."""
        if record.get("text_source") != "xml":
            return None
        path = self.xml_dir / f"{record['paper_id']}.xml"
        if not path.is_file():
            print(f"Warning: {record['paper_id']}: {path.name} is missing; using the PDF or abstract.")
            return None
        try:
            return jats.sections(path.read_bytes())
        except jats.JATSError as e:
            print(f"Warning: {record['paper_id']}: XML unusable ({e}); using the PDF or abstract.")
            return None

    def warnings(self) -> list[str]:
        """Excluded manifest papers and PDFs the manifest doesn't know about. Neither is ingested."""
        lines = [f"  excluded {r['paper_id']}: {r.get('reason') or 'not judged yet (run curate)'}"
                 for r in manifest.excluded(self.records)]
        listed = {r.get("pdf_file") for r in self.records}
        lines += [f"  not in manifest: {pdf.name}" for pdf in sorted(self.papers_dir.glob("*.pdf")) if pdf.name not in listed]
        return lines

    @staticmethod
    def _meta(record: dict) -> dict:
        meta = {k: record[k] for k in META_FIELDS if record.get(k) not in (None, "")}
        return {**meta, "curated": True}

    @staticmethod
    def _extract(path: Path) -> str:
        from pypdf import PdfReader  # dev-only dependency: the API imports this module but never reads a PDF
        reader = PdfReader(str(path))
        return "\f\n".join((page.extract_text() or "") for page in reader.pages)  # form feeds mark page ends for tables


def design_warnings(records: list[dict]) -> list[str]:
    """Included papers the curate design audit flagged: title, PubMed types and text markers disagree. Never blocks."""
    lines = []
    for r in manifest.included(records):
        if r.get("design_conflict"):
            disagree = ", ".join((r.get("design_evidence") or {}).get("disagree", [])) or "?"
            lines.append(f"  {r['paper_id']}: {r.get('design')} ({r.get('design_source')}); disagree: {disagree}")
    return lines


def fingerprint(paper_id: str, source: str, chunks: list[str], sections: list[str], meta: dict,
                embed_model: str = config.EMBED_MODEL) -> str:
    """What the paper's vectors depend on: text source, the embedded text (contextual header + chunk: covers the
    title, sections and chunk text), the chunking settings, prefix, embedder and the BM25 setup (model and vector
    names). Same fingerprint: no re-embed."""
    sparse = [config.SPARSE_MODEL, config.DENSE_VECTOR, config.SPARSE_VECTOR]
    return _hash({"paper": paper_id, "source": source, "model": embed_model, "prefix": config.DOC_PREFIX,
                  "sparse": sparse,
                  "chunking": make_chunker(count=len).signature(),
                  "texts": [contextual_header(meta.get("title"), sec) + c for c, sec in zip(chunks, sections)]})


def meta_hash(meta: dict) -> str:
    """The rest of the payload (score, design, year...): a change updates payloads only, without re-embedding."""
    return _hash(meta)


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]


def make_chunker(count=None):
    """The chunker config.CHUNKER names. `count` (a token counter) only matters for the paragraph chunker."""
    if config.CHUNKER == "chars":
        return Chunker(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if config.CHUNKER == "paragraph":
        from .chunking import MiniLMTokens, ParagraphChunker
        return ParagraphChunker(config.CHUNK_TOKENS, count or MiniLMTokens())
    raise ValueError(f"unknown CHUNKER {config.CHUNKER!r}")


def chunk_paper(labelled: list[tuple[str, str]], chunker, source: str = "xml",
                title: str | None = None) -> tuple[list[str], list[str]]:
    """Chunks and their section labels. PDF text is wrapped lines; the header counts toward a token cap."""
    chunks, sections = [], []
    for label, section_text in labelled:
        pieces = chunker.chunk(label, section_text, source == "pdf", contextual_header(title, label))
        chunks += pieces
        sections += [label] * len(pieces)
    return chunks, sections


def ingest_all(papers_dir: Path = config.PAPERS_DIR, records: list[dict] | None = None, store=None,
               rebuild: bool = False, xml_dir: Path = config.XML_DIR, abstracts_dir: Path = config.ABSTRACTS_DIR,
               alias: str = config.COLLECTION, *, keep_old: bool = False) -> dict:
    """Bring the index in line with the manifest's included papers. Returns counts:
    added, changed (re-embedded), metadata (payload only), deleted, unchanged, chunks (total in the index).

    Incremental (default): only new or changed papers are embedded; papers no longer included are deleted.
    `rebuild`, or no index yet: everything goes into a new collection, and the alias switches to it only when it is
    complete; a failed rebuild deletes the new collection and leaves the alias (the working index) untouched.
    The collection the alias pointed to before is deleted unless `keep_old` (kept for a rollback)."""
    from .store import VectorStore, chunk_payloads
    store = store if store is not None else VectorStore(alias)
    loader, chunker = PaperLoader(papers_dir, records, xml_dir, abstracts_dir), make_chunker()
    if warnings := loader.warnings():
        print("Warning: these PDFs are NOT ingested:\n" + "\n".join(warnings))
    if conflicts := design_warnings(loader.records):
        print("Warning: design audit (ingested anyway; check the label):\n" + "\n".join(conflicts))
    counts = dict.fromkeys(("added", "changed", "metadata", "deleted", "unchanged"), 0)
    previous = store.target(alias)
    rebuild = rebuild or not store.exists(alias) or not store.has_sparse(alias)  # a dense-only index can't take BM25
    if rebuild:
        building = f"{alias}__{datetime.now():%Y%m%d_%H%M%S_%f}"
        store.create(building)
        store.name, existing = building, {}
    else:
        store.name, existing = alias, store.papers()
    try:
        seen = set()
        for paper_id, labelled, meta in loader.load():
            seen.add(paper_id)
            chunks, sections = chunk_paper(labelled, chunker, loader.sources[paper_id], meta.get("title"))
            fp, mh = fingerprint(paper_id, loader.sources[paper_id], chunks, sections, meta), meta_hash(meta)
            old = existing.get(paper_id)
            if old and old["fingerprint"] == fp and old["meta_hash"] == mh:
                counts["unchanged"] += 1
                continue
            if old and old["fingerprint"] == fp:
                store.set_payloads(paper_id, chunk_payloads(paper_id, chunks, meta, sections, fp, mh))
                counts["metadata"] += 1
                print(f"[{paper_id}] metadata updated ({len(chunks)} chunks, not re-embedded)")
                continue
            store.add(paper_id, chunks, meta, sections, fingerprint=fp, meta_hash=mh)
            counts["changed" if old else "added"] += 1
            by_section = ", ".join(f"{label} {sections.count(label)}" for label in dict.fromkeys(sections))
            print(f"[{paper_id}] {'re-embedded' if old else 'added'} from {loader.sources[paper_id]}: "
                  f"{len(chunks)} chunks ({by_section})")
        for paper_id in sorted(set(existing) - seen):
            store.delete_paper(paper_id)
            counts["deleted"] += 1
            print(f"[{paper_id}] deleted: no longer included")
    except BaseException:
        if rebuild:
            store.drop(building)
            print(f"Rebuild failed: {building} deleted; {alias} still points to {previous or 'nothing'}.")
        store.name = alias
        raise
    if rebuild:
        store.point_alias(alias, building)
        if previous and previous != building and not keep_old:
            store.drop(previous)
        elif previous and previous != building:
            print(f"Kept {previous} (rollback: point {alias} back at it).")
        store.name = alias
    counts["chunks"] = store.count()
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Sync the vector index with the papers the manifest marks as included.")
    ap.add_argument("--rebuild", action="store_true",
                    help="embed everything into a new collection; switch to it only when it is complete")
    ap.add_argument("--chunker", choices=["chars", "paragraph"], default=config.CHUNKER,
                    help="paragraph: structure-aware chunks (src/chunking.py) into their own collection")
    ap.add_argument("--tokens", type=int, default=config.CHUNK_TOKENS, help="paragraph chunker: token cap")
    ap.add_argument("--keep-old", action="store_true",
                    help="with --rebuild: keep the collection the alias pointed to before, for a rollback")
    args = ap.parse_args(argv)
    alias = chunker_alias(args.chunker, args.tokens)
    from .store import StoreError
    try:
        counts = ingest_all(rebuild=args.rebuild, alias=alias, keep_old=args.keep_old)
    except StoreError as e:
        print(f"Ingest failed: {e}", file=sys.stderr)
        sys.exit(1)
    print("Done. " + ", ".join(f"{k} {v}" for k, v in counts.items() if k != "chunks")
          + f". {counts['chunks']} chunks in {alias}.")


def chunker_alias(chunker: str, tokens: int) -> str:
    """Set the chunking knobs for this run. The default chunker (config.CHUNKER, and for paragraphs config.CHUNK_TOKENS)
    uses config.COLLECTION; any other gets its own alias, so a trial never replaces the working index."""
    is_default = chunker == config.CHUNKER and (chunker == "chars" or tokens == config.CHUNK_TOKENS)
    config.CHUNKER, config.CHUNK_TOKENS = chunker, tokens
    if is_default:
        return config.COLLECTION
    return f"{config.COLLECTION}__chars" if chunker == "chars" else f"{config.COLLECTION}__para{tokens}"


if __name__ == "__main__":
    main()
