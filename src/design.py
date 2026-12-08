"""Study design as a rule over three sources, with the evidence kept: the title, PubMed publication types, and
counts of design markers in the paper's stored text (XML / PDF / abstract: the text ingest reads).

Order (first that applies wins; a hand-checked override in curate.DESIGN_OVERRIDES beats all of them):
1. a title that declares a narrative review or position stand (PubMed "Meta-Analysis" on it is ignored);
2. a title that states a meta-analysis beats PubMed's generic "Review" and plain "Systematic Review";
3. a title that states a scoping review is a scoping review (maps a field: no appraisal, no pooling); a title that
   states a systematic or umbrella review beats PubMed "Review"; strong meta-analysis markers lift a systematic
   review (not an umbrella review) to meta-analysis;
4. strong meta-analysis markers lift PubMed "Systematic Review" to meta-analysis, and PubMed "Review" too when the
   text also reports a systematic search (a narrative review cites other papers' forest plots, but searches none);
   a PubMed "Review" whose text calls itself a scoping review (twice or more, at least as often as systematic or
   umbrella, and never a narrative review) is a scoping review; one that calls itself a systematic or umbrella
   review that way is a systematic review;
5. PubMed types (curate.PUBMED_DESIGNS);
6. the keyword design curate set from the title and abstract.
The audit (`disagreeing`) lists the sources whose own reading differs from the result; it never changes a label.
"""
import re
from dataclasses import dataclass, field

ALLOWED = ("meta_analysis", "systematic_review", "scoping_review", "rct", "position_stand", "narrative_review",
           "cohort", "observational", "other")
REVIEWS = ("meta_analysis", "systematic_review", "scoping_review", "position_stand")
SEARCHED_REVIEWS = ("meta_analysis", "systematic_review", "scoping_review")  # all report a search

# Counted in the stored text, case-insensitive. The counts go into design_evidence; no text does.
MARKERS = {
    "pooled": r"\bpool(?:ed|ing)\b",
    "effect_size": r"\beffect sizes?\b|standardi[sz]ed mean differences?|\bSMDs?\b|\bhedges'? ?g\b",
    "forest": r"\bforest plots?\b",
    "random_effects": r"\brandom[- ]effects?\b",
    "heterogeneity": r"\bheterogeneity\b|\bI2\s*[=<>]|\bI²",
    "prisma": r"\bPRISMA\b",
    "search": r"search strateg(?:y|ies)|databases? (?:were|was) searched|searched (?:the )?(?:following |electronic )?"
              r"databases|\bSPORTDiscus\b|\bWeb of Science\b|\bScopus\b|\bEMBASE\b|\bMEDLINE\b",
    # the paper says it did not pool: "a systematic review and not a meta-analysis", "meta-analysis was not possible"
    "no_meta": r"\bnot (?:a |to |perform\w* an? |conduct\w* an? )?meta[-‐ ]?analy[sz]\w*"
               r"|meta[-‐ ]?analys[ie]s (?:was|were|could) not|\binstead of an? meta[-‐ ]?analysis",
    "randomized": r"(?<!non-)(?<!non)\brandomi[sz]ed\b|\brandom(?:ly)? (?:allocat|assign)\w*",
    # how the paper names itself: "this scoping review", "our systematic review", "the present narrative review"
    "self_systematic": r"\b(?:this|the present|our) (?:systematic|umbrella) review\b",
    "self_scoping": r"\b(?:this|the present|our) scoping review\b",
    "self_narrative": r"\b(?:this|the present|our) narrative review\b",
}
PATTERNS = {name: re.compile(p, re.I) for name, p in MARKERS.items()}
MIN_EFFECTS = 3  # "pooled" + "effect size" mentions needed, with a forest plot or random effects, to call it an MA

HYPHEN = "[-‐‑ ]?"  # PubMed titles use U+2010 in "meta‐analysis"
TITLE_MA = re.compile(rf"\bmeta{HYPHEN}analy(?:sis|tic)\b|\bmeta{HYPHEN}regressions?\b", re.I)
TITLE_SCOPING = re.compile(r"\bscoping review\b", re.I)
TITLE_SR = re.compile(r"\bsystematic(?:ally)? review\b|\bumbrella review\b", re.I)
TITLE_BROAD_SR = re.compile(r"\b(?:scoping|umbrella) review\b", re.I)  # pools meta-analyses or nothing: never an MA
TITLE_NARRATIVE = re.compile(r"\bnarrative review\b", re.I)
TITLE_POSITION = re.compile(r"\bposition (?:stand|statement)\b|\bconsensus statement\b", re.I)
TITLE_RCT = re.compile(r"(?<!non-)\brandomi[sz]ed\b", re.I)


def count_markers(text: str) -> dict[str, int]:
    return {name: len(pattern.findall(text)) for name, pattern in PATTERNS.items()}


def title_design(title: str) -> str | None:
    """What the title says. Meta-analysis and systematic review are checked first: "A Systematic Review and
    Narrative Synthesis" is a systematic review, not a declared narrative review."""
    checks = ((TITLE_MA, "meta_analysis"), (TITLE_SCOPING, "scoping_review"), (TITLE_SR, "systematic_review"),
              (TITLE_NARRATIVE, "narrative_review"), (TITLE_POSITION, "position_stand"), (TITLE_RCT, "rct"))
    return next((name for pattern, name in checks if pattern.search(title or "")), None)


def strong_ma(counts: dict[str, int]) -> bool:
    """Pooled effect sizes plus a forest plot or random effects, and no "not a meta-analysis"."""
    effects = counts.get("pooled", 0) + counts.get("effect_size", 0)
    models = counts.get("forest", 0) + counts.get("random_effects", 0)
    return effects >= MIN_EFFECTS and models > 0 and not counts.get("no_meta", 0)


def searched(counts: dict[str, int]) -> bool:
    return bool(counts.get("prisma", 0)) or counts.get("search", 0) >= 2


def calls_itself_systematic(counts: dict[str, int]) -> bool:
    return counts.get("self_systematic", 0) >= 2 and not counts.get("self_narrative", 0)


def calls_itself_scoping(counts: dict[str, int]) -> bool:
    scoping = counts.get("self_scoping", 0)
    return scoping >= 2 and scoping >= counts.get("self_systematic", 0) and not counts.get("self_narrative", 0)


def marker_design(counts: dict[str, int]) -> str | None:
    """What the text alone suggests, or None when it says too little (most abstracts)."""
    if strong_ma(counts) and searched(counts):
        return "meta_analysis"
    if calls_itself_scoping(counts):
        return "scoping_review"
    if searched(counts) or calls_itself_systematic(counts):
        return "systematic_review"
    if counts.get("randomized", 0) >= 2:
        return "rct"
    return None


@dataclass
class Evidence:
    """What each source said. `pubmed`: curate.pubmed_design of the types (None = no useful type). `keyword`: the
    design curate read from title + abstract words. `text_source`: where the marker counts come from."""
    title: str | None
    pubmed: str | None
    counts: dict[str, int] = field(default_factory=dict)
    keyword: str = "other"
    text_source: str | None = None
    broad_review: bool = False  # umbrella or scoping review in the title: never lifted to meta-analysis

    @property
    def markers(self) -> str | None:
        return marker_design(self.counts)

    def as_dict(self) -> dict:
        return {"title": self.title, "pubmed": self.pubmed, "markers": self.markers, "keyword": self.keyword,
                "text_source": self.text_source, "counts": self.counts}


def evidence(title: str, pubmed: str | None, text: str, keyword: str, text_source: str | None) -> Evidence:
    return Evidence(title_design(title), pubmed, count_markers(text), keyword, text_source,
                    bool(TITLE_BROAD_SR.search(title or "")))


def decide(ev: Evidence) -> tuple[str, str]:
    """(design, design_source) by the order in the module docstring."""
    return title_rule(ev) or text_rule(ev) or ((ev.pubmed, "pubmed") if ev.pubmed else (ev.keyword, "keyword"))


def title_rule(ev: Evidence) -> tuple[str, str] | None:
    """Steps 1-3: what the title declares, where PubMed doesn't say something more specific."""
    if ev.title in ("narrative_review", "position_stand"):
        return ev.title, "title"
    if ev.title == "meta_analysis" and ev.pubmed in (None, "narrative_review", *SEARCHED_REVIEWS):
        return "meta_analysis", "title"
    if ev.title == "scoping_review" and ev.pubmed in (None, "narrative_review", "systematic_review", "scoping_review"):
        return "scoping_review", "title"
    if ev.title == "systematic_review" and ev.pubmed in (None, "narrative_review", "systematic_review"):
        if strong_ma(ev.counts) and not ev.broad_review:
            return "meta_analysis", "markers"
        return "systematic_review", "title"
    return None


def text_rule(ev: Evidence) -> tuple[str, str] | None:
    """Step 4: markers in the text lift PubMed's systematic review or generic Review."""
    if ev.pubmed == "systematic_review" and strong_ma(ev.counts):
        return "meta_analysis", "markers"
    if ev.pubmed != "narrative_review":
        return None
    if ev.markers == "meta_analysis":
        return "meta_analysis", "markers"
    if calls_itself_scoping(ev.counts):
        return "scoping_review", "markers"
    if calls_itself_systematic(ev.counts):
        return "systematic_review", "markers"
    return None


def disagreeing(ev: Evidence, design: str) -> list[str]:
    """Sources whose own reading differs from the final design ([] = they agree). Not counted as disagreeing:
    - PubMed's catch-all "Review" on a systematic review, meta-analysis or position stand;
    - text that reads as a systematic review or trial on a meta-analysis, systematic or scoping review (an abstract
      seldom shows the pooling, scoping reviews report a search, and reviews of randomized trials say "randomized");
    - a search or trials named in a paper whose title declares a narrative review or position stand."""
    said = {"title": ev.title, "pubmed": ev.pubmed, "markers": ev.markers}
    if ev.pubmed == "narrative_review" and design in REVIEWS:
        said["pubmed"] = None
    if said["markers"] in ("systematic_review", "rct") and design in SEARCHED_REVIEWS:
        said["markers"] = None
    if ev.title in ("narrative_review", "position_stand") and said["markers"] in ("systematic_review", "rct"):
        said["markers"] = None
    return sorted(source for source, label in said.items() if label and label != design)


def stored_text(record: dict, loader_dirs: dict | None = None) -> tuple[list[tuple[str, str]], str | None]:
    """The labelled sections ingest would read for a manifest record (XML, else PDF, else abstract file), and the
    source; ([], None) when nothing is on disk or it can't be read (markers are evidence, not a reason to stop)."""
    from .ingest import PaperLoader  # heavy import, only when there is stored text to read
    loader = PaperLoader(records=[{**record, "included": True}], **(loader_dirs or {}))
    try:
        for paper_id, sections, _ in loader.load():
            return sections, loader.sources[paper_id]
    except Exception as e:  # a broken PDF raises pypdf's own errors
        print(f"Warning: {record.get('paper_id')}: stored text unreadable for design markers ({type(e).__name__}).")
    return [], None


def section_text(sections: list[tuple[str, str]], labels: tuple[str, ...], limit: int) -> str:
    return " ".join(" ".join(text.split()) for label, text in sections if label in labels)[:limit]
