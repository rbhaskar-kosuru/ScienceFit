"""Citations in an answer: the validator (which tags are retrieved paper IDs) and the sentence split shared by the
claim check (src/claim_check.py) and the error-analysis review (src/answer_review.py)."""
import re

CITATION = re.compile(r"\[([^\[\]]+)\](?!\()")  # [tag] but not markdown links [text](url)
PAREN_CITATION = re.compile(r"\(([^()]+)\)")  # (currier_2026); only paper-ID-shaped tags count
PAPER_ID = re.compile(r"[a-z][a-z0-9]*_\d{4}[a-z]?", re.I)  # citation_key() shape: cribb_2007, Borde_2015
AUTHOR_CITATION = re.compile(r"[A-Z][\w'’-]+.*(?:\bet al\b|\b(?:19|20)\d{2}[a-z]?\b)")  # [Cribb et al.], [Smith 2019]
NOT_CITATION = re.compile(r"[<>=%±]")  # statistics: [P < 0.05], [n = 12], [95% CI 1.1–2.3]
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[*A-Z0-9])")


def sentences(answer: str) -> list[str]:
    """Lines first (lists, tables), then sentence ends inside each line."""
    return [s for line in line_sentences(answer) for s in line]


def line_sentences(answer: str) -> list[list[str]]:
    """The sentences of each line, in order; a blank line is an empty list. Joining each line's sentences with one
    space and the lines with newlines gives the answer back (whitespace inside a line normalised)."""
    return [[s.strip() for s in SENTENCE_END.split(line.strip()) if s.strip()] for line in answer.splitlines()]


def validate_citations(answer: str, allowed: set[str]) -> tuple[set[str], list[str]]:
    """Split citations into retrieved paper IDs and unverified ones. Paper IDs not retrieved and author-style
    citations ([Cribb et al.], [Smith 2019]) are unverified; brackets that aren't citations ([P < 0.05]) are ignored.
    Paper-ID-shaped tags in parentheses, (currier_2026), are checked too; other parenthesised text is not.
    Paper IDs match case-insensitively and are returned lowercase ([Borde_2015] → borde_2015).
    Markdown-escaped underscores count: [grgic\\_2021] renders as [grgic_2021], so it is grgic_2021."""
    answer = answer.replace("\\_", "_")
    allowed = {a.lower() for a in allowed}
    cited, unverified = set(), []
    for group in CITATION.findall(answer):
        tags = [t.strip().removeprefix("paper_id:").strip() for t in re.split(r"[;,]", group)]
        if not any(PAPER_ID.fullmatch(t) for t in tags):
            tags = [group.strip()]  # keep "[Smith and Jones, 2018]" whole instead of splitting at the comma
        for tag in tags:
            if PAPER_ID.fullmatch(tag):
                tag = tag.lower()
            if PAPER_ID.fullmatch(tag) and tag in allowed:
                cited.add(tag)
            elif (PAPER_ID.fullmatch(tag) or (AUTHOR_CITATION.search(tag) and not NOT_CITATION.search(tag))) \
                    and tag not in unverified:
                unverified.append(tag)
    for group in PAREN_CITATION.findall(answer):
        for tag in (t.strip().removeprefix("paper_id:").strip() for t in re.split(r"[;,]", group)):
            if not PAPER_ID.fullmatch(tag):
                continue
            tag = tag.lower()
            if tag in allowed:
                cited.add(tag)
            elif tag not in unverified:
                unverified.append(tag)
    return cited, unverified
