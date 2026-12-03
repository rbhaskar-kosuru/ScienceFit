"""Structure-aware chunking: section -> paragraphs -> whole paragraphs packed up to a token cap.

Rules (one chunker call per labelled section, so a chunk never crosses a section):
- paragraphs: XML and abstract text has one block per line; a short title-like line (a sub-heading) joins the
  paragraph after it. PDF text is wrapped lines: a paragraph ends at a line that ends a sentence and is clearly
  shorter than the section's usual line;
- whole paragraphs are packed into a chunk while the chunk, plus its contextual header (paper + section, the text
  the embedder and reranker see in front of it), stays within `max_tokens`;
- a paragraph too long for one chunk is split at sentence ends; a single sentence still too long is split at word
  boundaries;
- consecutive chunks of a section overlap by one sentence (the last sentence of the previous chunk);
- tables (section "table") are kept whole, one chunk per table, up to TABLE_MAX_TOKENS (the reranker reads 512
  tokens, question included; the embedder would take up to 8192, too much RAM at batch 4). A longer table is split
  at row boundaries only, with its caption line repeated on every piece.
Tokens are counted with the reranker's tokenizer (MiniLM WordPiece), without special tokens. No semantic chunking,
no parent-child chunks.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable

from . import config

TABLE_MAX_TOKENS = 450    # header included
TITLE_LINE_MAX = 100       # chars: a shorter line with no sentence end is a sub-heading
TITLE_WORDS = 3            # ... and so is a line of at most this many words ("3.2.", "Results 3.1.")
SHORT_LINE = 0.8           # x median line length: a sentence-ending line this short ends a PDF paragraph
SENTENCE_BREAK = re.compile(r"(?<!\bal\.)(?<!\bvs\.)(?<!\bFig\.)(?<!\bi\.e\.)(?<!\be\.g\.)(?<!\bapprox\.)"
                            r"(?<=[.!?])\s+(?=[A-Z(\[\"“])")
ENDS_SENTENCE = re.compile(r"[.!?:][\"”')\]]?\s*$")
TABLE_START = re.compile(r"^\s*(?:table|fig(?:ure)?\.?)\s*[a-z]?\d+", re.I)


class MiniLMTokens:
    """Token count with the reranker's tokenizer (tokenizer.json from the FastEmbed model cache); loads on first use."""

    def __init__(self, model_name: str = config.RERANK_MODEL, cache_dir: Path = config.MODEL_CACHE_DIR):
        self.model_name, self.cache_dir, self._tok = model_name, Path(cache_dir), None

    def _path(self) -> Path | None:
        found = sorted(self.cache_dir.glob(f"models--{self.model_name.replace('/', '--')}/snapshots/*/tokenizer.json"))
        return found[0] if found else None

    @property
    def tokenizer(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            if self._path() is None:  # not downloaded yet: loading the reranker fetches it
                from .rerank import Reranker
                Reranker(self.model_name).model
            self._tok = Tokenizer.from_file(str(self._path()))
            self._tok.no_truncation()
        return self._tok

    def __call__(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)


# --- paragraphs, sentences, tables ---

def squash(text: str) -> str:
    return " ".join(text.split())


def is_title_line(line: str) -> bool:
    """A sub-heading: short with no sentence end, or a bare section number / label ("3.2.", "Results 3.1.")."""
    return len(line) < TITLE_LINE_MAX and (not ENDS_SENTENCE.search(line) or len(line.split()) <= TITLE_WORDS)


def block_paragraphs(text: str) -> list[str]:
    """One block per line (XML, abstracts); a sub-heading line joins the paragraph after it."""
    out, pending = [], ""
    for line in (squash(x) for x in text.split("\n")):
        if not line:
            continue
        if is_title_line(line):
            pending = f"{pending} {line}".strip()
            continue
        out.append(f"{pending} {line}".strip())
        pending = ""
    return out + ([pending] if pending else [])


def wrapped_paragraphs(text: str) -> list[str]:
    """PDF text: wrapped lines; a sentence-ending line clearly shorter than the usual line ends a paragraph."""
    lines = [squash(x) for x in text.split("\n") if x.strip()]
    if not lines:
        return []
    usual = median(len(x) for x in lines)
    out, current = [], []
    for line in lines:
        current.append(line)
        if ENDS_SENTENCE.search(line) and len(line) < SHORT_LINE * usual:
            out.append(" ".join(current))
            current = []
    return out + ([" ".join(current)] if current else [])


def sentences(paragraph: str) -> list[str]:
    return [s for s in SENTENCE_BREAK.split(paragraph) if s.strip()]


def split_tables(text: str) -> list[list[str]]:
    """A "table" section can hold several tables/figures back to back: the rows (lines) of each, split at captions."""
    tables, current = [], []
    for line in (squash(x) for x in text.split("\n")):
        if not line:
            continue
        if TABLE_START.match(line) and current:
            tables.append(current)
            current = []
        current.append(line)
    return tables + ([current] if current else [])


def table_chunks(rows: list[str], budget: int, count: Callable[[str], int]) -> list[str]:
    """The whole table if it fits; otherwise pieces of whole rows, each starting with the caption line."""
    if count(" ".join(rows)) <= budget:
        return [" ".join(rows)]
    caption, pieces, current = rows[0], [], [rows[0]]
    cutter = Packer(max(budget - count(caption), 1), count)
    for row in rows[1:]:
        for part, _ in cutter.word_pieces((row, 0)):
            if len(current) > 1 and count(" ".join(current + [part])) > budget:
                pieces.append(" ".join(current))
                current = [caption]
            current.append(part)
    return pieces + [" ".join(current)]


# --- packing ---

@dataclass
class Packer:
    """Builds the chunks of one section from (sentence, paragraph number) units within a token budget."""
    budget: int
    count: Callable[[str], int]
    chunks: list[str] = field(default_factory=list)
    current: list[tuple[str, int]] = field(default_factory=list)
    fresh: int = 0  # units in `current` that are not the carried-over overlap sentence

    def tokens(self, units: list[tuple[str, int]]) -> int:
        return sum(self.count(s) for s, _ in units)

    def fits(self, units: list[tuple[str, int]]) -> bool:
        return self.tokens(self.current + units) <= self.budget

    def emit(self) -> None:
        """Close the current chunk; the next one starts with its last sentence (the overlap) if that leaves room."""
        if self.fresh:
            self.chunks.append(join(self.current))
        last = self.current[-1:]
        self.current = last if last and self.tokens(last) < self.budget // 2 else []
        self.fresh = 0

    def add(self, units: list[tuple[str, int]]) -> None:
        self.current += units
        self.fresh += len(units)

    def paragraph(self, units: list[tuple[str, int]]) -> None:
        """Whole paragraph if it fits (in this chunk, else in the next); a paragraph too long for any chunk goes
        sentence by sentence, starting in the current chunk (no near-empty chunk before it)."""
        if self.fits(units):
            self.add(units)
            return
        if self.tokens(units) <= self.budget:
            self.emit()
            if not self.fits(units):
                self.current = []  # the overlap sentence would push the paragraph over: drop it
            self.add(units)
            return
        for unit in units:
            for piece in self.word_pieces(unit):
                if not self.fits([piece]):
                    self.emit()
                    if not self.fits([piece]):
                        self.current = []
                self.add([piece])

    def word_pieces(self, unit: tuple[str, int]) -> list[tuple[str, int]]:
        """A sentence longer than the budget, cut at word boundaries; any other sentence as it is."""
        text, para = unit
        if self.count(text) <= self.budget:
            return [unit]
        pieces, words = [], []
        for word in text.split():
            if words and self.count(" ".join(words + [word])) > self.budget:
                pieces.append((" ".join(words), para))
                words = []
            words.append(word)
        return pieces + [(" ".join(words), para)]

    def finish(self) -> list[str]:
        if self.fresh:
            self.chunks.append(join(self.current))
        return self.chunks


def join(units: list[tuple[str, int]]) -> str:
    """Sentences of one paragraph joined by a space, paragraphs by a newline."""
    out, last = "", None
    for text, para in units:
        out += ("" if last is None else " " if para == last else "\n") + text
        last = para
    return out


@dataclass
class ParagraphChunker:
    max_tokens: int
    count: Callable[[str], int] = field(default_factory=MiniLMTokens)

    def signature(self) -> list:
        """What the chunks depend on (part of ingest's fingerprint)."""
        return ["paragraph", self.max_tokens, "overlap 1 sentence", config.RERANK_MODEL]

    def chunk(self, label: str, text: str, wrapped: bool = False, header: str = "") -> list[str]:
        if label == "table":
            budget = max(max(TABLE_MAX_TOKENS, self.max_tokens) - self.count(header), 1)
            return [c for rows in split_tables(text) for c in table_chunks(rows, budget, self.count)]
        paragraphs = wrapped_paragraphs(text) if wrapped else block_paragraphs(text)
        packer = Packer(max(self.max_tokens - self.count(header), 1), self.count)
        for i, para in enumerate(paragraphs):
            packer.paragraph([(s, i) for s in sentences(para)])
        return packer.finish()
