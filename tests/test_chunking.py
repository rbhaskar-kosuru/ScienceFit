"""Structure-aware chunker: one test per rule. Word count stands in for the MiniLM tokenizer (no model files)."""
import pytest

from src import config, ingest
from src.chunking import (ParagraphChunker, block_paragraphs, sentences, split_tables, table_chunks,
                          wrapped_paragraphs)


def words(text: str) -> int:
    return len(text.split())


def para(tag: str, n_sentences: int, words_each: int = 5) -> str:
    """Synthetic paragraph: n sentences of `words_each` words, e.g. "Alpha one two three four."."""
    return " ".join(f"{tag.capitalize()}{i} " + " ".join(["w"] * (words_each - 2)) + " end." for i in range(n_sentences))


def chunker(cap: int) -> ParagraphChunker:
    return ParagraphChunker(cap, words)


def test_whole_paragraphs_are_packed_up_to_the_cap():
    text = "\n".join([para("a", 2), para("b", 2), para("c", 2)])  # 10 words each
    chunks = chunker(25).chunk("results", text)
    assert chunks[0] == para("a", 2) + "\n" + para("b", 2)  # a + b = 20 fit, c would make 30
    assert all(words(c) <= 25 for c in chunks)
    assert chunks[1].endswith(para("c", 2))


def test_a_paragraph_is_never_split_when_it_fits_in_the_next_chunk():
    text = "\n".join([para("a", 3), para("b", 3)])  # 15 + 15 words, cap 20
    chunks = chunker(20).chunk("results", text)
    assert para("b", 3) in chunks[1] and para("b", 3) not in chunks[0]


def test_an_over_long_paragraph_splits_at_sentence_ends():
    chunks = chunker(12).chunk("discussion", para("a", 6))  # 30 words, sentences of 5
    assert len(chunks) > 1 and all(c.endswith("end.") for c in chunks) and all(words(c) <= 12 for c in chunks)


def test_consecutive_chunks_overlap_by_one_sentence():
    chunks = chunker(12).chunk("discussion", para("a", 6))
    for prev, nxt in zip(chunks, chunks[1:]):
        assert sentences(nxt)[0] == sentences(prev)[-1]


def test_a_sentence_longer_than_the_cap_splits_at_words():
    chunks = chunker(10).chunk("results", "Long " + " ".join(["w"] * 30) + " end.")
    assert len(chunks) >= 3 and all(words(c) <= 10 for c in chunks)


def test_tables_are_kept_whole_one_chunk_per_table():
    text = "Table 1 Loads\nrow | 1 | 2\nrow | 3 | 4\n" + "x " * 100 + "\nFigure 2 Flow chart of the search"
    chunks = chunker(10).chunk("table", text)  # the table limit is TABLE_MAX_TOKENS, not the prose cap
    assert len(chunks) == 2 and chunks[0].startswith("Table 1") and words(chunks[0]) > 10
    assert split_tables("Table 1 A\nr | 1\nTable 2 B") == [["Table 1 A", "r | 1"], ["Table 2 B"]]


def test_an_over_long_table_splits_at_rows_with_the_caption_on_every_piece():
    rows = ["Table 3 Caption here"] + [f"row{i} | 1 | 2 | 3" for i in range(10)]  # 3 + 10 x 7 words
    pieces = table_chunks(rows, 20, words)
    assert len(pieces) > 1 and all(p.startswith("Table 3 Caption here") for p in pieces)
    assert all(words(p) <= 20 for p in pieces)
    assert sum(p.count("| 3") for p in pieces) == 10  # every row once, none cut


def test_the_header_counts_toward_the_cap():
    header = ingest.contextual_header("Two words", "results")  # "Paper: Two words. Section: results." = 5 words
    chunks = chunker(15).chunk("results", "\n".join([para("a", 2), para("b", 2)]), header=header)
    assert len(chunks) == 2 and all(words(header + c) <= 15 for c in chunks)


def test_sub_headings_join_the_paragraph_after_them():
    assert block_paragraphs("Training volume\nMore sets helped. A lot.\nLoad\nHeavy was similar.") == \
        ["Training volume More sets helped. A lot.", "Load Heavy was similar."]


def test_pdf_paragraphs_end_at_a_short_sentence_ending_line():
    long = "x " * 40
    text = f"{long}\n{long}\nend of the paragraph.\n{long}\n{long}"
    assert len(wrapped_paragraphs(text)) == 2


def test_abbreviations_do_not_end_a_sentence():
    assert sentences("Smith et al. (2019) found gains. Loads vs. sets e.g. More. Done.") == \
        ["Smith et al. (2019) found gains.", "Loads vs. sets e.g. More.", "Done."]


def test_chunks_never_cross_sections_and_keep_their_labels():
    labelled = [("abstract", para("a", 2)), ("results", para("b", 2)), ("table", "Table 1 X\nr | 1")]
    chunks, sections = ingest.chunk_paper(labelled, chunker(100), "xml", "T")
    assert sections == ["abstract", "results", "table"] and chunks[1] == para("b", 2)


def test_default_is_paragraph_200_behind_the_default_alias(monkeypatch):
    assert (config.CHUNKER, config.CHUNK_TOKENS) == ("paragraph", 200)
    assert ingest.make_chunker(count=words).signature()[:2] == ["paragraph", 200]
    monkeypatch.setattr(config, "CHUNKER", config.CHUNKER)
    monkeypatch.setattr(config, "CHUNK_TOKENS", config.CHUNK_TOKENS)
    assert ingest.chunker_alias("paragraph", 200) == config.COLLECTION


def test_other_chunkers_get_their_own_alias_and_chars_stays_selectable(monkeypatch):
    monkeypatch.setattr(config, "CHUNKER", config.CHUNKER)
    monkeypatch.setattr(config, "CHUNK_TOKENS", config.CHUNK_TOKENS)
    assert ingest.chunker_alias("paragraph", 350) == config.COLLECTION + "__para350"
    monkeypatch.setattr(config, "CHUNKER", "paragraph")
    monkeypatch.setattr(config, "CHUNK_TOKENS", 200)
    assert ingest.chunker_alias("chars", 200) == config.COLLECTION + "__chars"
    assert isinstance(ingest.make_chunker(), ingest.Chunker)
    assert ingest.make_chunker().signature() == [config.CHUNK_SIZE, config.CHUNK_OVERLAP]


def test_paragraph_chunking_changes_the_fingerprint(monkeypatch):
    base = ("a", "xml", ["text"], ["results"], {"title": "T"})
    fp = ingest.fingerprint(*base)
    monkeypatch.setattr(config, "CHUNKER", "chars")
    assert ingest.fingerprint(*base) != fp


def test_unknown_chunker_is_refused(monkeypatch):
    monkeypatch.setattr(config, "CHUNKER", "semantic")
    with pytest.raises(ValueError):
        ingest.make_chunker()


def test_an_over_long_paragraph_starts_in_the_current_chunk_not_after_a_tiny_one():
    text = para("a", 2) + "\n" + para("b", 8)  # 10 words, then 40 words; cap 20
    chunks = chunker(20).chunk("results", text)
    assert chunks[0].startswith(para("a", 2)) and "B0" in chunks[0] and min(map(words, chunks)) >= 10


def test_bare_section_numbers_join_the_next_paragraph():
    assert block_paragraphs("3.\nResults 3.1.\nSearch results\nWe found 15 studies in all.") == \
        ["3. Results 3.1. Search results We found 15 studies in all."]
