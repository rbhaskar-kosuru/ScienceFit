"""JATS full-text XML (Europe PMC / PubMed Central) → [(label, text)], the same shape as ingest.label_sections.

The publisher marks the parts, so nothing is guessed from layout:
- <abstract> in <front> → "abstract" (graphical abstracts, teasers and highlights are skipped);
- each top-level <sec> in <body> → a label from its <title>, via the same heading mapping the PDF path uses, then
  its sec-type. An unmatched title after the introduction, with no methods/results section still to come, is a
  narrative-review topic section → "discussion", as in the PDF path. Untitled or other unmatched → "unknown";
- <table-wrap> (label, caption, cells, footnotes) and <fig> (label, caption) → "table";
- untitled paragraphs before the first <sec>, in a paper with no Introduction heading but methods or results to
  come → "introduction" (the PDF path does the same for text between the abstract and the first heading);
- the rest of <front>, <ref-list>, <back> (acknowledgements, funding, conflicts) and <supplementary-material>
  are dropped, and so are back-matter sections that sit inside <body> (by sec-type or title: Declarations,
  Acknowledgements, Footnotes, Supplementary material, ...). In-text citations (<xref>: "[12]", "(Smith et al., 2019)") keep their text, so the second-hand
  check works as it does on PDF text.

Uses the standard library's xml.etree (expat): no DTDs or external entities are fetched.
"""
import re
import xml.etree.ElementTree as ET

from . import ingest

MIN_BODY_CHARS = 1000  # a <body> shorter than this is a stub ("full text available as PDF"), not full text
DROP = {"ref-list", "back", "supplementary-material", "tex-math", "processing-meta"}
FLOATS = {"table-wrap", "fig"}
SKIP = DROP | FLOATS
BLOCK = {"p", "title", "sec", "list-item", "disp-quote", "def-item", "statement", "boxed-text", "caption", "tr",
         "table-wrap", "fig", "disp-formula", "label", "table-wrap-foot", "fn", "abstract"}
NOT_MAIN_ABSTRACT = {"graphical", "teaser", "video", "author-highlights", "highlights", "editor-summary"}
SEC_TYPES = {"intro": "introduction", "introduction": "introduction", "background": "introduction",
             "methods": "methods", "materials": "methods", "subjects": "methods", "results": "results",
             "discussion": "discussion", "conclusions": "discussion", "conclusion": "discussion"}
# Back matter that some publishers put inside <body> as an ordinary <sec>: dropped like <back>.
BACK_SEC_TYPES = {"ack", "fn-group", "contrib-info", "ref-list", "associated-data", "supplementary-material",
                  "coi-statement", "funding-information", "data-availability", "author-contributions", "ethics-statement"}
BACK_TITLE = re.compile(r"^(?:\d+\.?\s*)?(?:acknowledge?ments?|funding|declarations?|conflicts? of interest|competing interests?"
                        r"|footnotes|contributor information|authors?['’]? contributions?|ethic|compliance with ethical"
                        r"|data availability|supplementary|electronic supplementary|associated data|publisher['’]?s note"
                        r"|references|abbreviations)", re.I)
LEADING_NUMBER = re.compile(r"^(?:\d{1,3}(?:\.\d{1,2})*\.?|[ivx]{1,4}\.)")  # "2.", "4.3", "ii."


class JATSError(ValueError):
    """The XML can't be used as full text: it doesn't parse, or it has no real <body>."""


def local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""  # comments and PIs have no string tag


def text_of(el: ET.Element, skip: set[str] = SKIP) -> str:
    """Text of an element and its descendants, minus `skip` subtrees (their tail text stays). One line per block."""
    parts: list[str] = []

    def walk(e: ET.Element) -> None:
        tag = local(e.tag)
        block = tag in BLOCK
        if block:
            parts.append("\n")
        if e.text:
            parts.append(e.text)
        for child in e:
            if local(child.tag) not in skip:
                walk(child)
            if child.tail:
                parts.append(child.tail)
        if tag in ("td", "th"):
            parts.append(" | ")
        if block:
            parts.append("\n")

    walk(el)
    lines = (" ".join(line.split()) for line in "".join(parts).split("\n"))
    return "\n".join(line for line in lines if line)


def floats(el: ET.Element) -> list[ET.Element]:
    """Tables and figures under `el`, outermost only, in document order."""
    found = []
    for child in el:
        tag = local(child.tag)
        if tag in FLOATS:
            found.append(child)
        elif tag not in DROP:
            found += floats(child)
    return found


def child(el: ET.Element | None, name: str) -> ET.Element | None:
    return next((c for c in el if local(c.tag) == name), None) if el is not None else None


def article(xml: bytes) -> ET.Element:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        raise JATSError("parse failure") from None
    found = next((e for e in root.iter() if local(e.tag) == "article"), None)
    if found is None:
        raise JATSError("no <article>")
    body = child(found, "body")
    if body is None or len(text_of(body)) < MIN_BODY_CHARS:
        raise JATSError("no <body> (abstract-only record)")
    return found


def check(xml: bytes) -> str | None:
    """None if the XML is usable full text, else why not."""
    try:
        article(xml)
    except JATSError as e:
        return str(e)
    return None


def sec_label(sec: ET.Element) -> str | None:
    title = child(sec, "title")
    name = LEADING_NUMBER.sub("", "".join(text_of(title).split()).lower()).rstrip(":.") if title is not None else ""
    if name and (label := ingest.heading_label(name)):
        return label
    for kind in (sec.get("sec-type") or "").lower().split("|"):
        if kind in SEC_TYPES:
            return SEC_TYPES[kind]
    return None


def is_back_matter(el: ET.Element) -> bool:
    if local(el.tag) != "sec":
        return False
    title = child(el, "title")
    return (el.get("sec-type") or "").lower() in BACK_SEC_TYPES or (title is not None and bool(BACK_TITLE.match(text_of(title))))


def has_title(sec: ET.Element) -> bool:
    title = child(sec, "title")
    return title is not None and bool(text_of(title))


def sections(xml: bytes) -> list[tuple[str, str]]:
    """[(label, text)] in reading order; consecutive pieces with the same label are merged. Raises JATSError."""
    art = article(xml)
    front, body = child(art, "front"), child(art, "body")
    out: list[tuple[str, str]] = []

    def add(label: str, text: str) -> None:
        if not text.strip():
            return
        if out and out[-1][0] == label:
            out[-1] = (label, out[-1][1] + "\n" + text)
        else:
            out.append((label, text))

    meta = child(front, "article-meta")
    abstracts = [a for a in (meta.iter() if meta is not None else []) if local(a.tag) == "abstract"]
    main = [a for a in abstracts if (a.get("abstract-type") or "").lower() not in NOT_MAIN_ABSTRACT]
    for a in main or abstracts[:1]:
        add("abstract", text_of(a))

    parts = [c for c in body if local(c.tag) not in DROP and not is_back_matter(c)]
    labels = [sec_label(c) if local(c.tag) == "sec" else None for c in parts]
    first_sec = next((i for i, c in enumerate(parts) if local(c.tag) == "sec"), len(parts))
    # Untitled opening paragraphs with no Introduction heading, but methods or results to come: the introduction,
    # as the PDF path labels text between the abstract and the first heading.
    untitled_intro = "introduction" not in labels and any(lab in ("methods", "results") for lab in labels)
    seen_intro = False
    for i, (part, label) in enumerate(zip(parts, labels)):
        if i < first_sec and untitled_intro and local(part.tag) not in FLOATS:
            label = "introduction"
        if label == "introduction":
            seen_intro = True
        if local(part.tag) in FLOATS:
            add("table", text_of(part, DROP))
            continue
        if label is None and local(part.tag) == "sec" and has_title(part) and seen_intro \
                and not any(lab in ("methods", "results") for lab in labels[i + 1:]):
            label = "discussion"  # narrative-review topic section
        title = child(part, "title") if local(part.tag) == "sec" else None
        text = text_of(part)
        if title is None or text != text_of(title):  # a heading whose content was all tables/figures adds nothing
            add(label or "unknown", text)
        for f in floats(part):
            add("table", text_of(f, DROP))
    for group in (c for c in art if local(c.tag) == "floats-group"):
        for f in floats(group):
            add("table", text_of(f, DROP))
    return out
