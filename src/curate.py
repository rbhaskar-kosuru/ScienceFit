"""Curation: new OpenAlex candidates (open access or not) + every paper already in the manifest → study design →
relevance gate → score → cutoff → LLM scope check → best available text (Europe PMC XML, else an open-access PDF,
else the abstract), best-first until the library reaches its target size → manifest listing every judged paper as
included or excluded (with the reason)."""
import re
import csv
import sys
import math
import time
import argparse
import dataclasses
import unicodedata
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from urllib.parse import urlparse
from dataclasses import dataclass, asdict, field

import requests

from . import config, design, design_llm, fulltext, jats, manifest
from .redact import redact

OPENALEX = "https://api.openalex.org/works"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
RATE_LIMIT_HINT = "OpenAlex rate limit; check OPENALEX_API_KEY or retry later"
HEADERS = {"User-Agent": "ScienceFit/0.2 (research RAG)"}
FIELDS = ("id,doi,ids,title,publication_year,cited_by_count,authorships,primary_location,"
          "open_access,best_oa_location,locations,is_retracted,abstract_inverted_index")

# Evidence tier of each study design (35% of the score).
DESIGN_WEIGHTS = {
    "meta_analysis": 1.0, "systematic_review": 0.9, "rct": 0.8, "position_stand": 0.6, "cohort": 0.5,
    "scoping_review": 0.5, "narrative_review": 0.4, "observational": 0.4, "other": 0.3,
}
# PubMed publication types → design, first match wins. "Review" therefore means neither systematic nor meta-analysis.
PUBMED_DESIGNS = [
    ("meta_analysis", {"Meta-Analysis", "Network Meta-Analysis"}),
    ("scoping_review", {"Scoping Review"}),
    ("systematic_review", {"Systematic Review"}),
    ("rct", {"Randomized Controlled Trial"}),
    ("position_stand", {"Practice Guideline", "Guideline", "Consensus Development Conference"}),
    ("narrative_review", {"Review"}),
]
# What a title declares the paper to be (src/design.py reads titles for the rule; these feed the keyword fallback).
DECLARED_DESIGNS = [
    (("narrative review",), "narrative_review"),
    (("position stand", "position statement", "consensus statement"), "position_stand"),
]
# Fallback without useful PubMed types: the declared title, or "consensus" in it...
TITLE_DESIGNS = [*DECLARED_DESIGNS, (("consensus",), "position_stand")]
# ...then keywords scanned from the title, then title + abstract, best evidence first.
DESIGN_TIERS = [
    (("meta-analysis", "meta analysis"), "meta_analysis"),
    (("scoping review",), "scoping_review"),
    (("systematic review",), "systematic_review"),
    (("randomized", "randomised", "rct"), "rct"),
    (("cohort", "longitudinal", "prospective"), "cohort"),
    (("cross-sectional", "observational"), "observational"),
]
DEFAULT_DESIGN = "other"
# True exceptions checked by hand, by bare DOI: design labels the rule in src/design.py gets wrong. They beat every
# other source. Empty: behm_2017 (PubMed "Review" only) is now caught by its title.
DESIGN_OVERRIDES: dict[str, str] = {}

# Q1/Q2 sports-science venues (proxy for Scimago quartile without bundling the CSV). Stored normalized.
TRUSTED_JOURNALS = {
    "sports medicine",
    "medicine and science in sports and exercise",
    "journal of strength and conditioning research",
    "european journal of applied physiology",
    "journal of sports sciences",
    "scandinavian journal of medicine and science in sports",
    "frontiers in physiology",
    "peerj",
    "sports",
}

WEIGHTS = {"citations": 0.4, "design": 0.35, "journal": 0.25}

# Relevance gate: see config.CURATE_SCOPE. Pass = >=1 include phrase, after ambiguity guards, and 0 exclude markers.
# Include phrases mean resistance training; lone words ("resistance", "strength", "training") don't: they also mean
# insulin resistance, strength of evidence, endurance training. Tuned on evals/gate_labels.json (tuning split).
INCLUDE_TERMS = {
    "resistance training", "resistance-training", "resistance exercise", "resistance exercises",
    "resistance-exercise", "resistance trained", "resistance-trained", "resistive exercise", "resistive training",
    "resistance program", "resistance programme", "resistance band", "resistance bands", "elastic band",
    "strength training", "strength-training", "strength exercise", "strength exercises", "strength and conditioning",
    "strength program", "strength programme", "strengthening exercises", "muscle-strengthening",
    "weight training", "weight-training", "weightlifting", "weight lifting", "weightlifters", "powerlifting",
    "powerlifters", "bodybuilding", "bodybuilders", "lifting",
    "1rm", "1-rm", "one-repetition maximum", "one repetition maximum", "repetition maximum", "repetitions maximum",
    "repetitions in reserve", "proximity to failure", "muscular failure", "momentary failure", "training to failure",
    "periodization", "periodisation", "inter-set rest", "rest interval", "rest intervals",
    "cluster set", "cluster sets", "velocity-based training", "velocity loss", "blood flow restriction",
    "blood-flow restriction", "blood flow restricted", "blood flow-restricted", "blood-flow restricted", "kaatsu",
    "plyometric", "plyometrics", "plyometric training", "eccentric training", "eccentric exercise",
    "isokinetic training", "isometric training", "power training", "bench press", "back squat", "leg press",
    "squat", "squats", "deadlift", "leg extension",
    "muscle hypertrophy", "muscular hypertrophy", "skeletal muscle hypertrophy", "hypertrophy training",
    # every kind of load (scope v2)
    "free weights", "free-weight", "weight machines", "cable machine", "cable exercises", "cable pulley",
    "elastic resistance", "theraband", "calisthenics",
    "bodyweight training", "bodyweight exercise", "bodyweight exercises", "body weight exercises",
    "body-weight exercises", "bodyweight resistance", "push-up", "push-ups", "pull-up", "pull-ups", "kettlebell",
    "kettlebells", "suspension training", "trx",
    # nutrition and body composition with a muscle outcome (scope v2); exclude markers still drop patient groups
    "muscle protein synthesis", "myofibrillar protein synthesis", "muscle protein balance", "lean mass",
    "lean body mass", "fat-free mass", "fat free mass", "muscle mass", "skeletal muscle mass", "appendicular lean",
}
INCLUDE_REGEX = [
    r"\bhypertroph\w*\W+(?:\w+\W+){0,3}?(?:muscle|muscular|fib(?:er|re)s?|quadriceps|lean)\b",  # near "muscle"
    r"\b(?:muscle|muscular|fib(?:er|re)|quadriceps)\w*\W+(?:\w+\W+){0,3}?hypertroph\w*",
]
# Phrases blanked out before include and exclude terms are matched: they share words with resistance training, or
# (TNF) with an exclude marker.
GUARD_TERMS = {
    "insulin resistance", "vascular resistance", "peripheral resistance", "airway resistance",
    "drug resistance", "antimicrobial resistance", "cardiac hypertrophy", "ventricular hypertrophy",
    "left ventricular hypertrophy", "myocardial hypertrophy", "cardiomyocyte hypertrophy", "prostatic hypertrophy",
    "strength of evidence", "strength of the evidence", "strength of recommendation", "strength of recommendations",
    "strength of association", "lifting the", "heavy lifting",
    "tumor necrosis factor", "tumour necrosis factor", "tnf-α", "tnf-alpha",  # a cytokine, not a "tumor" study
}
# Population and study markers, not bare "clinical" or "therapy": "randomized clinical trial" must not exclude.
EXCLUDE_TERMS = {
    # clinical and rehab populations
    "patients with", "patients undergoing", "patients who", "patients after", "in patients", "of patients",
    "cancer patients", "cancer survivors", "with cancer", "breast cancer", "prostate cancer", "colorectal cancer",
    "lung cancer", "cancer cachexia", "oncology", "tumor", "tumour", "chemotherapy", "hiv", "rheumatoid arthritis",
    "osteoarthritis", "multiple sclerosis",
    "parkinson's", "parkinson", "stroke", "copd", "chronic obstructive", "heart failure", "coronary artery disease",
    "coronary heart disease", "chronic kidney disease", "hemodialysis", "haemodialysis",
    "type 2 diabetes", "type 1 diabetes", "diabetic", "fibromyalgia", "cerebral palsy", "spinal cord injury",
    "acl reconstruction", "anterior cruciate ligament reconstruction", "tendinopathy", "with dementia", "schizophrenia",
    "cardiac rehabilitation", "postoperative", "post-operative", "metformin", "ibuprofen", "mild cognitive impairment",
    "hospitalized", "hospitalised", "hospitalization", "hospitalisation", "geriatric patients", "acutely ill",
    "sarcopenic obesity", "hyperlipidemia", "hyperlipidemic", "dyslipidemia",
    # animal, in-vitro and mechanism-only work
    "rats", "rat model", "mice", "mouse", "murine", "rodent", "rodents", "in vitro", "cell culture",
    "myotubes", "c2c12", "knockout",
}
GATE_RULES = (INCLUDE_TERMS, EXCLUDE_TERMS, GUARD_TERMS, INCLUDE_REGEX)


def term_pattern(terms) -> re.Pattern:
    """Whole-word match that skips negated forms: 'sets' misses 'subsets', 'randomized' misses 'non-randomized'."""
    alternatives = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<!non-)(?<!non )\b(?:{alternatives})\b")


DESIGN_PATTERNS = [(term_pattern(keywords), name) for keywords, name in DESIGN_TIERS]
TITLE_PATTERNS = [(term_pattern(keywords), name) for keywords, name in TITLE_DESIGNS]
REVIEW_TITLE = re.compile(r"\breview\b")
UMBRELLA_REVIEW = re.compile(r"\bumbrella review\b")


def first_match(patterns: list, text: str) -> str | None:
    return next((name for pattern, name in patterns if pattern.search(text)), None)


def keyword_design(title: str, text: str) -> str:
    """Design from words. The title decides first; the abstract of something titled a review mentions the
    meta-analyses it discusses, so it can't turn the review into one."""
    title, text = title.lower(), text.lower()
    if design := first_match(TITLE_PATTERNS, title) or first_match(DESIGN_PATTERNS, title):
        return design
    if REVIEW_TITLE.search(title):
        return "systematic_review" if UMBRELLA_REVIEW.search(title) else "narrative_review"
    return first_match(DESIGN_PATTERNS, text) or DEFAULT_DESIGN


def pubmed_design(pubtypes: list[str]) -> str | None:
    """Design from PubMed publication types, or None if none of them says ("Journal Article" alone)."""
    return next((design for design, types in PUBMED_DESIGNS if types & set(pubtypes)), None)


def normalize_journal(name: str) -> str:
    """'Medicine & Science in Sports & Exercise' -> 'medicine and science in sports and exercise'."""
    name = name.lower().replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", name).split())


@dataclass
class Paper:
    openalex_id: str
    doi: str | None
    title: str
    first_author: str
    year: int | None
    journal: str
    citations: int
    citations_per_year: float
    design: str
    is_oa: bool
    pdf_url: str | None
    retracted: bool
    pdf_urls: list[str] = field(default_factory=list)  # every OA PDF link, best first; fallbacks if one fails
    score: float = 0.0
    paper_id: str = ""
    pdf_file: str | None = None
    included: bool = False
    reason: str | None = None  # why it's excluded; None when included
    pmid: str | None = None
    pubtypes: list[str] = field(default_factory=list)  # PubMed publication types
    design_source: str = "keyword"  # title / markers / pubmed / keyword / llm / override (src/design.py)
    design_evidence: dict = field(default_factory=dict)  # what title, PubMed and text markers said (counts, no text)
    design_conflict: bool = False  # the audit: those sources disagree with the design (design_evidence["disagree"])
    population: str = "unknown"  # best keyword guess: youth / adult / older / mixed / unknown. Metadata only
    gate_pass: bool | None = None  # relevance gate decision; None = not judged yet
    gate_include: list[str] = field(default_factory=list)  # include terms the gate matched
    gate_exclude: list[str] = field(default_factory=list)  # exclude terms the gate matched
    pmcid: str | None = None  # PubMed Central ID: OpenAlex, else the NCBI ID converter, else Europe PMC by DOI
    text_source: str | None = None  # "xml" (data/xml/), "pdf" (data/papers/) or "abstract" (data/abstracts/)
    xml_note: str | None = None  # why an included paper has no XML ("no PMCID", ...); None when it has
    pdf_note: str | None = None  # why a paper read from its abstract has no PDF ("HTTP 403", ...)
    found_by: list[str] = field(default_factory=list)  # the CURATE_QUERIES that returned it this run
    llm_label: str | None = None  # LLM scope check: "in" / "out"; None = not checked
    llm_population: str | None = None
    llm_reason: str | None = None
    keep_note: str | None = None  # set when config.CURATE_KEEP keeps it despite the gate
    llm_override: str | None = None  # "in: <reason>" when config.CURATE_LLM_OVERRIDES sets the label
    title_only: bool = False  # OpenAlex had no abstract: the gate and the LLM check read the title only
    recheck: str | None = None  # abstract-only exception judged on its PubMed abstract: "gate pass, LLM in", ...
    text: str = field(default="", repr=False)  # lowercased title + abstract: what the gate and the LLM read
    abstract: str = field(default="", repr=False)  # OpenAlex abstract as written

    def key(self) -> str:
        return (self.doi or self.openalex_id or self.title).lower()

    def to_record(self) -> dict:
        record = asdict(self)
        record.pop("text")
        record.pop("abstract")
        record.pop("pdf_urls")
        return record


class OpenAlexClient:
    def __init__(self, mailto: str = config.OPENALEX_MAILTO, api_key: str = config.OPENALEX_API_KEY,
                 session: requests.Session | None = None, max_wait: float = config.OPENALEX_MAX_WAIT, sleep=None):
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)
        self.mailto = mailto
        self._api_key = api_key
        self.max_wait, self._sleep = max_wait, sleep or (lambda seconds: time.sleep(seconds))  # patchable in tests

    def search(self, query: str, n: int = 200, from_year: int = config.CURATE_FROM_YEAR) -> list[dict]:
        results, per_page = [], min(n, 200)
        for page in range(1, math.ceil(n / per_page) + 1):
            params = {
                "search": query,
                "filter": f"from_publication_date:{from_year}-01-01,type:article|review",  # open access or not
                "per-page": per_page,
                "page": page,
            }
            batch = self._get(params).get("results", [])
            results.extend(batch)
            if len(batch) < per_page:
                break  # ran out of matches
            self._sleep(0.2)
        return results[:n]

    def search_many(self, queries: list[str], total: int) -> list[dict]:
        """Split `total` evenly across queries. Each result is tagged with its query ("_query"); overlap between
        queries is removed later by dedupe(), which keeps every query that found a paper."""
        per_query, results = math.ceil(total / len(queries)), []
        for i, q in enumerate(queries, 1):
            found = self.search(q, n=per_query)
            print(f"search {i}/{len(queries)}: {len(found)} candidates", flush=True)
            results.extend({**raw, "_query": q} for raw in found)
        return results

    def fetch_known(self, records: list[dict], batch: int = 50) -> list[dict]:
        """Re-fetch manifest papers by DOI (OpenAlex ID if no DOI) so citations are current. No OA/type/year filter."""
        dois = [r["doi"] for r in records if r.get("doi")]
        oa_ids = [r["openalex_id"].rsplit("/", 1)[-1] for r in records if not r.get("doi") and r.get("openalex_id")]
        results = []
        for key, values in (("doi", dois), ("openalex", oa_ids)):
            for i in range(0, len(values), batch):
                params = {"filter": f"{key}:" + "|".join(values[i:i + batch]), "per-page": batch}
                results.extend(self._get(params).get("results", []))
        return results

    def _get(self, params: dict, retries: int = 4) -> dict:
        """The key goes in a header, never the URL; errors name the service and status, never the request."""
        params = {**params, "select": FIELDS}
        if self.mailto:
            params["mailto"] = self.mailto  # OpenAlex "polite pool"
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        for attempt in range(retries):
            try:
                r = self.session.get(OPENALEX, params=params, headers=headers, timeout=30)
            except (requests.RequestException, ValueError) as e:  # ValueError: a key that can't be a header
                raise RuntimeError(f"OpenAlex request failed: {type(e).__name__}") from None
            if r.status_code == 429 or r.status_code >= 500:
                wait = self._retry_after(r.headers.get("Retry-After"), 2 ** attempt)
                if wait > self.max_wait:
                    raise RuntimeError(f"OpenAlex request failed: HTTP {r.status_code}; {RATE_LIMIT_HINT}")
                self._sleep(wait)
                continue
            if r.status_code != 200:
                break
            try:
                return r.json()
            except ValueError:
                raise RuntimeError("OpenAlex request failed: response is not JSON") from None
        if r.status_code == 429:
            raise RuntimeError(f"OpenAlex request failed: HTTP 429; {RATE_LIMIT_HINT}")
        hint = " (check OPENALEX_API_KEY)" if r.status_code in (401, 403) else ""
        raise RuntimeError(f"OpenAlex request failed: HTTP {r.status_code}{hint}")

    @staticmethod
    def _retry_after(value, default: float) -> float:
        """Seconds to wait: Retry-After in seconds, else `default` (an HTTP date or junk counts as too long)."""
        if value is None or value == "":
            return default
        try:
            return max(0.0, float(value))
        except ValueError:
            return math.inf


class PubMedClient:
    """PubMed publication types by PMID (NCBI E-utilities, at most 3 requests a second). Requests are POSTs, so the
    contact email is never in a URL or an error message."""

    def __init__(self, email: str = config.OPENALEX_MAILTO, session: requests.Session | None = None,
                 delay: float = 0.4, batch: int = 200):
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)
        self.email, self.delay, self.batch = email, delay, batch
        self.last_hit = -math.inf

    def find_pmid(self, doi: str) -> str | None:
        doi = bare_doi(doi)
        ids = self._post("esearch.fcgi", {"term": f'"{doi}"[doi]'}).get("esearchresult", {}).get("idlist", [])
        return ids[0] if len(ids) == 1 else None

    def summaries(self, pmids: list[str]) -> dict[str, dict]:
        """{pmid: {"pubtypes": [...], "doi": str | None}} for the PMIDs PubMed knows."""
        out = {}
        for i in range(0, len(pmids), self.batch):
            result = self._post("esummary.fcgi", {"id": ",".join(pmids[i:i + self.batch])}).get("result", {})
            for pmid in result.get("uids", []):
                entry = result.get(pmid) or {}
                if "error" not in entry:
                    doi = next((a["value"] for a in entry.get("articleids", []) if a.get("idtype") == "doi"), None)
                    out[pmid] = {"pubtypes": entry.get("pubtype", []), "doi": doi}
        return out

    def abstract(self, pmid: str) -> str:
        """The PubMed abstract (labelled parts joined), or "" if PubMed has none."""
        xml = self._post("efetch.fcgi", {"id": pmid, "rettype": "abstract", "retmode": "xml"}, parse_json=False)
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            raise RuntimeError("PubMed abstract is not valid XML") from None
        parts = []
        for el in root.iter("AbstractText"):
            text = " ".join("".join(el.itertext()).split())
            label = el.get("Label")
            if text:
                parts.append(f"{label.capitalize()}: {text}" if label else text)
        return "\n".join(parts)

    def _post(self, endpoint: str, data: dict, retries: int = 4, parse_json: bool = True):
        data = {"retmode": "json", **data, "db": "pubmed", "tool": "ScienceFit"}
        if self.email:
            data["email"] = self.email
        for attempt in range(retries):
            time.sleep(max(0.0, self.delay - (time.monotonic() - self.last_hit)))
            self.last_hit = time.monotonic()
            try:
                r = self.session.post(EUTILS + endpoint, data=data, timeout=30)
            except (requests.RequestException, ValueError) as e:
                raise RuntimeError(f"PubMed request failed ({type(e).__name__})") from None
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(self.delay and 2 ** attempt)
                continue
            if r.status_code != 200:
                break
            if not parse_json:
                return r.content
            try:
                return r.json()
            except ValueError:
                raise RuntimeError("PubMed response is not JSON") from None
        raise RuntimeError(f"PubMed HTTP {r.status_code}")


def bare_doi(doi: str | None) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", (doi or "").strip(), flags=re.I).lower()


def set_designs(papers: list[Paper], pubmed: PubMedClient, old: list[dict], dirs: dict | None = None,
                tiebreak=None) -> None:
    """Fetch PubMed types, then set each paper's design by the rule in src/design.py from its title, the types and
    markers in its stored text (the manifest record's XML/PDF/abstract under `dirs`, else the OpenAlex abstract).
    Papers whose sources disagree are flagged; with config.DESIGN_LLM_TIEBREAK (or a `tiebreak`), the LLM's label
    replaces the rule's for them. DESIGN_OVERRIDES beat everything."""
    fetch_pubtypes(papers, pubmed, old)
    if tiebreak is None and config.DESIGN_LLM_TIEBREAK:
        from .design_llm import Tiebreaker
        tiebreak = Tiebreaker()
    cached = {record_key(r): r for r in old}
    for p in papers:
        record = cached.get(p.key(), {})
        sections, source = design.stored_text(record, dirs) if record.get("paper_id") else ([], None)
        assign_design(p, sections or [("abstract", p.abstract)], source or "openalex", tiebreak)


def fetch_pubtypes(papers: list[Paper], pubmed: PubMedClient, old: list[dict]) -> None:
    """PubMed types for each paper. Types already in the manifest are reused. Manifest papers OpenAlex has no PMID for
    are looked up by DOI. A PMID whose DOI is a different paper's is dropped. PubMed errors propagate: a silent
    fallback would change scores."""
    cached = {record_key(r): r for r in old}
    todo = []
    for p in papers:
        record = cached.get(p.key(), {})
        if record.get("pmid") and record.get("pubtypes"):
            p.pmid, p.pubtypes = record["pmid"], record["pubtypes"]
            continue
        if not p.pmid and p.doi and record:
            p.pmid = pubmed.find_pmid(p.doi)
        if p.pmid:
            todo.append(p)
    found = pubmed.summaries([p.pmid for p in todo]) if todo else {}
    for p in todo:
        summary = found.get(p.pmid)
        if not summary or (summary["doi"] and p.doi and bare_doi(summary["doi"]) != bare_doi(p.doi)):
            p.pmid = None
        else:
            p.pubtypes = summary["pubtypes"]


def assign_design(p: Paper, sections: list[tuple[str, str]], text_source: str, tiebreak=None) -> None:
    """Design, source, evidence and conflict flag from the rule; `p.design` comes in as the keyword design."""
    text = " ".join(t for _, t in sections)
    ev = design.evidence(p.title, pubmed_design(p.pubtypes), text, p.design, text_source)
    p.design, p.design_source = design.decide(ev)
    disagree = design.disagreeing(ev, p.design)
    p.design_conflict = bool(disagree)
    p.design_evidence = {**ev.as_dict(), "rule": p.design, "disagree": disagree}
    if disagree and tiebreak is not None:
        query = design_llm.Query(p.paper_id or p.openalex_id, p.title,
                                 design.section_text(sections, ("abstract",), design_llm.MAX_ABSTRACT),
                                 design.section_text(sections, ("methods",), design_llm.MAX_METHODS))
        if answer := tiebreak(query):
            p.design, p.design_source = answer["design"], "llm"
            p.design_evidence["llm"] = answer
    if override := DESIGN_OVERRIDES.get(bare_doi(p.doi)):
        p.design, p.design_source = override, "override"


# Population tag (metadata only; retrieval doesn't use it yet). Youth and older phrases are blanked before adult
# terms are matched, so "older adults" doesn't also count as adults. Generic words ("women", "athletes") only say
# adult when no age group is named: "elderly women" is older, not mixed.
YOUTH_PATTERN = term_pattern({
    "child", "children", "adolescent", "adolescents", "youth", "youths", "boys", "girls", "kids", "pediatric",
    "paediatric", "prepubertal", "pre-pubertal", "pubertal", "schoolchildren", "school-aged", "juvenile", "juniors",
    "young athletes", "youth athletes", "high school",
})
OLDER_PATTERN = term_pattern({
    "older adults", "older adult", "older men", "older women", "older people", "older persons", "older individuals",
    "older participants", "older subjects", "older population", "elderly", "seniors", "senior", "aged adults",
    "nonagenarians", "octogenarians", "septuagenarians", "community-dwelling", "nursing home", "old adults", "old age",
    "middle-aged and older", "aged 60", "aged 65", "aged over 60", "aged over 65", "over 60 years", "over 65 years",
    "postmenopausal",
})
ADULT_PATTERN = term_pattern({  # an adult group named as such: alongside an age group it means mixed
    "young adults", "young adult", "young men", "young women", "college", "collegiate", "university students",
    "middle-aged", "aged 18", "18 to 35", "18-35",
})
ADULT_WEAK_PATTERN = term_pattern({
    "adult", "adults", "men", "women", "males", "females", "trained men", "trained women", "untrained men",
    "untrained women", "resistance-trained", "recreationally trained", "recreationally active", "athletes",
    "bodybuilders", "powerlifters", "soldiers", "military", "healthy volunteers", "participants",
})


def population(text: str) -> str:
    """youth / adult / older / mixed / unknown, from the title + abstract. A best guess from keywords."""
    text = text.lower()
    found = {name for name, pattern in (("youth", YOUTH_PATTERN), ("older", OLDER_PATTERN)) if pattern.search(text)}
    rest = YOUTH_PATTERN.sub(" ", OLDER_PATTERN.sub(" ", text))  # "older adults", "young athletes" counted once
    if ADULT_PATTERN.search(rest) or (not found and ADULT_WEAK_PATTERN.search(rest)):
        found.add("adult")
    return found.pop() if len(found) == 1 else ("mixed" if found else "unknown")


class PaperParser:
    def __init__(self, current_year: int | None = None):
        self.current_year = current_year or date.today().year

    def parse(self, raw: dict) -> Paper:
        year = raw.get("publication_year")
        citations = raw.get("cited_by_count", 0)
        title = raw.get("title") or ""
        abstract = self._abstract(raw.get("abstract_inverted_index"))
        blob = f"{title} {abstract}"
        oa = raw.get("open_access") or {}
        urls = self._pdf_urls(raw)
        return Paper(
            openalex_id=raw.get("id", ""),
            doi=raw.get("doi"),
            title=title,
            first_author=self._first_author(raw),
            year=year,
            journal=self._journal(raw),
            citations=citations,
            citations_per_year=self._per_year(citations, year),
            design=keyword_design(title, blob),
            pmid=self._pmid(raw),
            pmcid=fulltext.pmcid_of((raw.get("ids") or {}).get("pmcid")),
            is_oa=oa.get("is_oa", False),
            pdf_url=urls[0] if urls else None,
            retracted=raw.get("is_retracted", False),
            pdf_urls=urls,
            population=population(blob),
            found_by=[raw["_query"]] if raw.get("_query") else [],
            title_only=not abstract.strip(),
            text=blob.lower(),
            abstract=abstract,
        )

    def _per_year(self, citations: int, year: int | None) -> float:
        if not year:
            return 0.0
        return round(citations / max(self.current_year - year + 1, 1), 2)

    @staticmethod
    def _pdf_urls(raw: dict) -> list[str]:
        """Direct PDF links beat landing pages: best OA location first, then other OA locations, then oa_url."""
        best = raw.get("best_oa_location") or {}
        others = [loc.get("pdf_url") for loc in raw.get("locations") or [] if loc.get("is_oa")]
        candidates = [best.get("pdf_url"), *others, (raw.get("open_access") or {}).get("oa_url")]
        return list(dict.fromkeys(u for u in candidates if u))

    @staticmethod
    def _first_author(raw: dict) -> str:
        authors = raw.get("authorships") or []
        return ((authors[0].get("author") or {}).get("display_name") or "").strip() if authors else ""

    @staticmethod
    def _journal(raw: dict) -> str:
        source = (raw.get("primary_location") or {}).get("source") or {}
        return (source.get("display_name") or "").strip()

    @staticmethod
    def _pmid(raw: dict) -> str | None:
        """OpenAlex gives "https://pubmed.ncbi.nlm.nih.gov/12345"."""
        m = re.search(r"(\d+)/?$", (raw.get("ids") or {}).get("pmid") or "")
        return m.group(1) if m else None

    @staticmethod
    def _abstract(inverted: dict | None) -> str:
        if not inverted:
            return ""
        positions = [(pos, word) for word, locs in inverted.items() for pos in locs]
        return " ".join(word for _, word in sorted(positions))


@dataclass
class GateResult:
    passed: bool
    include: list[str]  # include terms found (after ambiguity guards)
    exclude: list[str]  # exclude terms found


def matches(pattern: re.Pattern, text: str) -> list[str]:
    return sorted({m.group(0) for m in pattern.finditer(text)})


class RelevanceFilter:
    """Pass = at least one include term and no exclude term. Guard phrases ("insulin resistance", "tumor necrosis
    factor") are blanked out before terms are matched, so they can't make a paper pass or fail. Deterministic and
    offline."""

    def __init__(self, include=INCLUDE_TERMS, exclude=EXCLUDE_TERMS, guards=GUARD_TERMS, include_regex=INCLUDE_REGEX):
        self.include = re.compile("|".join([term_pattern(include).pattern, *include_regex]))
        self.exclude = term_pattern(exclude)
        self.guards = term_pattern(guards) if guards else None

    def check(self, text: str) -> GateResult:
        unguarded = self.guards.sub(" ", text) if self.guards else text
        include, exclude = matches(self.include, unguarded), matches(self.exclude, unguarded)
        return GateResult(bool(include) and not exclude, include, exclude)

    def judge(self, p: Paper) -> bool:
        """Records the decision and the matched terms on the paper."""
        result = self.check(p.text)
        p.gate_pass, p.gate_include, p.gate_exclude = result.passed, result.include, result.exclude
        return result.passed

    def apply(self, papers: list[Paper]) -> list[Paper]:
        return [p for p in papers if self.judge(p)]

    def relevant(self, p: Paper) -> bool:
        return self.check(p.text).passed


AUDIT_COLUMNS = ["openalex_id", "doi", "paper_id", "title", "year", "journal", "design", "score", "gate_pass",
                 "gate_include", "gate_exclude", "population", "found_by", "llm_label", "llm_population", "llm_reason",
                 "text_source", "included", "reason", "text"]


def write_gate_audit(papers: list[Paper], path: Path) -> Path:
    """Every gate decision of a run, rejections included. Holds abstracts, so it belongs in a gitignored folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        for p in papers:
            row = {c: getattr(p, c) for c in AUDIT_COLUMNS}
            for c in ("gate_include", "gate_exclude", "found_by"):
                row[c] = "; ".join(getattr(p, c))
            writer.writerow(row)
    return path


class Scorer:
    def __init__(self, weights: dict = WEIGHTS, citation_cap: float = config.CITATION_CAP):
        self.weights = weights
        self.citation_cap = citation_cap

    def score_all(self, papers: list[Paper]) -> list[Paper]:
        for p in papers:
            p.score = round(self._score(p), 4)
        return sorted(papers, key=lambda p: p.score, reverse=True)

    def _score(self, p: Paper) -> float:
        # Fixed log scale, not relative to the pool, so a score means the same thing on every run.
        citation = min(math.log1p(p.citations_per_year) / math.log1p(self.citation_cap), 1.0)
        design = DESIGN_WEIGHTS.get(p.design, DESIGN_WEIGHTS[DEFAULT_DESIGN])
        journal = 1.0 if normalize_journal(p.journal) in TRUSTED_JOURNALS else 0.5
        return (
            self.weights["citations"] * citation
            + self.weights["design"] * design
            + self.weights["journal"] * journal
        )


class IdAssigner:
    """Readable, stable citation keys: schoenfeld_2017, schoenfeld_2017b, ... Same paper keeps its ID across runs."""

    def __init__(self, existing: dict[str, str], taken: set[str] = frozenset()):
        self.existing = existing  # paper key (DOI or OpenAlex ID) -> paper_id
        self.taken = set(existing.values()) | set(taken)  # also PDF names on disk, so a new ID never hits a manual file

    def assign(self, p: Paper) -> str:
        if p.key() in self.existing:
            return self.existing[p.key()]
        base = citation_key(p.first_author, p.year, p.title)
        pid, suffix = base, ord("b")
        while pid in self.taken:
            pid, suffix = f"{base}{chr(suffix)}", suffix + 1
        self.taken.add(pid)
        self.existing[p.key()] = pid
        return pid


def citation_key(author: str, year: int | None, title: str) -> str:
    words = _ascii(author or title).split()
    name = re.sub(r"[^a-z0-9]", "", words[-1 if author else 0].lower()) if words else ""
    name = name or "paper"
    return f"{name}_{year}" if year else name


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def record_key(record: dict) -> str:
    """Same key as Paper.key(), for manifest records."""
    return (record.get("doi") or record.get("openalex_id") or record.get("title", "")).lower()


def dedupe(papers: list[Paper]) -> list[Paper]:
    """First copy of each paper wins; it keeps every query that found any copy."""
    seen: dict[str, Paper] = {}
    for p in papers:
        if first := seen.get(p.key()):
            first.found_by += [q for q in p.found_by if q not in first.found_by]
        else:
            seen[p.key()] = p
    return list(seen.values())


def valid_pdf(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return f.read(5) == b"%PDF-"


class PDFDownloader:
    def __init__(self, out_dir=config.PAPERS_DIR, session: requests.Session | None = None, host_delay: float = 1.0):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)
        self.host_delay = host_delay  # seconds between hits on the same host; publishers block bursts
        self.last_hit: dict[str, float] = {}

    def fetch(self, p: Paper) -> str | None:
        """Try each PDF link in turn. Returns None on success, else why the last link failed."""
        target = self.out_dir / f"{p.paper_id}.pdf"
        reason = "no PDF link"
        for url in p.pdf_urls:
            self._wait(url)
            try:
                r = self.session.get(url, timeout=30)
            except (requests.RequestException, ValueError) as e:
                reason = type(e).__name__
                continue
            if not r.ok:
                reason = f"HTTP {r.status_code}"
            elif r.content[:5] != b"%PDF-":  # landing pages and paywalls return HTML
                reason = "not a PDF"
            else:
                target.write_bytes(r.content)
                p.pdf_file = target.name
                return None
        return reason

    def _wait(self, url: str) -> None:
        host = urlparse(url).netloc
        gap = time.monotonic() - self.last_hit.get(host, -math.inf)
        if gap < self.host_delay:
            time.sleep(self.host_delay - gap)
        self.last_hit[host] = time.monotonic()


ABSTRACT_MIN_CHARS = 200  # shorter "abstracts" (a sentence, a placeholder) are not worth a library entry


class TextFinder:
    """The best available text for a paper, in this order: Europe PMC JATS XML → open-access PDF (OpenAlex's links,
    then Unpaywall's) → abstract (OpenAlex, else PubMed). Saved files are reused: data/xml/, data/papers/,
    data/abstracts/. Sets text_source, pmcid, pdf_file, xml_note and pdf_note on the paper.

    Online (a FullTextClient, a PDFDownloader and a PubMedClient given) it also fetches; offline it only uses what is
    already on disk. A service error on one paper only skips that source for that paper (its note says why), so
    one bad record can't stop a long run; the next run tries again."""

    def __init__(self, papers_dir: Path = config.PAPERS_DIR, xml_dir: Path = config.XML_DIR,
                 abstracts_dir: Path = config.ABSTRACTS_DIR, full: fulltext.FullTextClient | None = None,
                 downloader: "PDFDownloader | None" = None, pubmed: "PubMedClient | None" = None):
        self.papers_dir, self.xml_dir, self.abstracts_dir = papers_dir, xml_dir, abstracts_dir
        self.full, self.downloader, self.pubmed = full, downloader, pubmed

    def __call__(self, p: Paper) -> str | None:
        """None when the paper has text, else why it has none."""
        if valid_pdf(self.papers_dir / f"{p.paper_id}.pdf"):
            p.pdf_file = f"{p.paper_id}.pdf"
        p.xml_note = self._xml(p)
        if p.xml_note is None:
            p.text_source, p.pdf_note = "xml", None
            return None
        p.pdf_note = self._pdf(p)
        if p.pdf_note is None:
            p.text_source = "pdf"
            return None
        abstract_note = self._abstract(p)
        if abstract_note is None:
            p.text_source = "abstract"
            return None
        p.text_source = None
        if p.xml_note == p.pdf_note == abstract_note == "not fetched":
            return "nothing on disk; not fetched"
        return f"XML: {p.xml_note}; PDF: {p.pdf_note}; abstract: {abstract_note}"

    def _xml(self, p: Paper) -> str | None:
        path = self.xml_dir / f"{p.paper_id}.xml"
        if path.is_file() and jats.check(path.read_bytes()) is None:
            return None
        if self.full is None:
            return "not fetched"
        try:
            p.pmcid = fulltext.pmcid_of(p.pmcid) or self.full.find_pmcid(p.pmid, p.doi)
            if not p.pmcid:
                return "no PMCID"
            xml = self.full.full_text(p.pmcid)
        except RuntimeError as e:  # names the service and status only
            return str(e)
        problem = "no open-access full text in Europe PMC" if xml is None else jats.check(xml)
        if problem:
            return problem
        self.xml_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(xml)
        return None

    def _pdf(self, p: Paper) -> str | None:
        if p.pdf_file:
            return None
        if self.downloader is None:
            return "not fetched"
        error = self.downloader.fetch(p) if p.pdf_urls else "no open-access PDF link in OpenAlex"
        if error is None:
            return None
        try:
            extra = [u for u in self.full.unpaywall_pdfs(p.doi) if u not in p.pdf_urls] if self.full else []
        except RuntimeError as e:
            return f"{error}; {e}"
        if not extra:
            return f"{error}; no other link in Unpaywall"
        tried, p.pdf_urls = p.pdf_urls, extra
        unpaywall_error = self.downloader.fetch(p)
        p.pdf_urls = tried + extra
        return None if unpaywall_error is None else f"{error}; Unpaywall link: {unpaywall_error}"

    def _abstract(self, p: Paper) -> str | None:
        path = self.abstracts_dir / f"{p.paper_id}.txt"
        if path.is_file() and len(path.read_text().strip()) >= ABSTRACT_MIN_CHARS:
            p.abstract = p.abstract or path.read_text().strip()  # a title-only paper's abstract came from PubMed
            return None
        if self.downloader is None:  # offline
            return "not fetched"
        text = p.abstract.strip()
        if len(text) < ABSTRACT_MIN_CHARS and p.pmid and self.pubmed is not None:
            try:
                text = self.pubmed.abstract(p.pmid).strip() or text
            except RuntimeError as e:
                return str(e)
        if len(text) < ABSTRACT_MIN_CHARS:
            return "none in OpenAlex or PubMed"
        self.abstracts_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
        p.abstract = text
        return None


def judge(ranked: list[Paper], target: int, cutoff: float | None, find_text, assign_id, check=None,
          existing: set[str] = frozenset(), max_attempts: int | None = None, keep: dict | None = None,
          abstract_min: float | None = None, overrides: dict | None = None) -> int:
    """Walk papers best-first and set `included`/`reason` on each. A paper needs: not retracted, the relevance gate,
    the score cutoff, the LLM check ("in"; skipped when `check` is None) and some text (`find_text(p)` → None, or
    why there's none). `target` is the library size: `existing` papers (keys of papers already included) stay
    while they pass the gate and cutoff, even if the LLM says "out" (the label is kept for review); new papers are
    added until the library reaches `target`. At most `max_attempts` new papers are tried for text (default
    CURATE_ATTEMPTS_PER_NEEDED x the papers still needed). Papers in `keep` (paper_id -> decision; default
    config.CURATE_KEEP) skip the gate and count as existing.

    Full text first: a new paper whose only text is its abstract enters only if its score is at least
    `abstract_min` (default CURATE_ABSTRACT_MIN_SCORE). If such a paper was judged on its title only (OpenAlex had
    no abstract), the gate and the LLM check run again on the abstract it was given (PubMed's) and must both still
    say in. `overrides` (OpenAlex ID -> {"label", "reason"}; default CURATE_LLM_OVERRIDES) replace the LLM's label.
    Returns the number of new papers tried."""
    gate, keep = RelevanceFilter(), config.CURATE_KEEP if keep is None else keep
    abstract_min = config.CURATE_ABSTRACT_MIN_SCORE if abstract_min is None else abstract_min
    overrides = config.CURATE_LLM_OVERRIDES if overrides is None else overrides
    existing = set(existing) | {p.key() for p in ranked if p.paper_id in keep}
    for p in ranked:
        p.included, p.reason = False, None
        gate.judge(p)  # every paper gets a logged decision, retracted ones too
        p.keep_note = keep.get(p.paper_id) if p.paper_id else None
        if p.retracted:
            p.reason = "retracted"
        elif not p.gate_pass and not p.keep_note:
            p.reason = "failed relevance gate"
        elif cutoff is not None and p.score < cutoff:
            p.reason = f"score {p.score:.3f} below {cutoff}"
    passing = [p for p in ranked if p.reason is None]
    room = max(target - sum(p.key() in existing for p in passing), 0)
    if max_attempts is None:
        max_attempts = config.CURATE_ATTEMPTS_PER_NEEDED * room
    added = attempts = 0
    for p in passing:
        old = p.key() in existing
        if not old and added >= room:
            p.reason = f"library target of {target} reached"
            continue
        if check is not None:
            label = check(p)
            if override := overrides.get(p.openalex_id):
                label, p.llm_override = override["label"], f"{override['label']}: {override['reason']}"
            if label is None and not old:
                p.reason = "LLM check not run (daily limit; run again to resume)"
                continue
            if label == "unparseable" and not old:
                p.reason = "LLM check: unparseable reply"
                continue
            if label == "out" and not old:
                p.reason = f"LLM check: out ({p.llm_reason})"
                continue
        if not old:
            if attempts >= max_attempts:
                p.reason = "text attempt cap reached"
                continue
            attempts += 1
        p.paper_id = p.paper_id or assign_id(p)  # IDs only for papers we actually try
        error = find_text(p)
        if error:
            p.reason = f"no text ({error})"
            print(f"  skip {p.paper_id}: {error}")
            continue
        if p.text_source == "abstract" and not old:
            if p.score < abstract_min:
                p.reason = f"abstract only, score {p.score:.3f} < {abstract_min}"
                continue
            if p.title_only and (why := recheck(p, gate, check, overrides)):
                p.reason = why
                continue
        p.included = True
        added += not old
    if added < room:
        print(f"Warning: only {added}/{room} new papers added after {attempts} tried; the library is short of {target}.")
    return attempts


def llm_in(p: Paper) -> bool:
    return (p.llm_override or "").startswith("in") or (p.llm_label == "in" and not p.llm_override)


def recheck(p: Paper, gate: RelevanceFilter, check, overrides: dict) -> str | None:
    """Gate and LLM check again on the abstract a title-only paper was given. None if both still say in, else why
    not. The LLM label is cached under "<OpenAlex ID>#abstract", so the title-only label stays as it was."""
    text = f"{p.title} {p.abstract}".lower()
    passed = gate.check(text).passed
    if not passed:
        p.recheck = "gate fail (on the PubMed abstract)"
        return "abstract re-check: failed relevance gate"
    label = "in"
    if check is not None and p.openalex_id not in overrides:
        probe = dataclasses.replace(p, openalex_id=f"{p.openalex_id}#abstract", text=text)
        label = check(probe) or "not run"
    p.recheck = f"gate pass, LLM {label} (on the PubMed abstract)"
    if label != "in":
        return f"abstract re-check: LLM {label}"
    return None


def funnel(raw: list[Paper], papers: list[Paper], cutoff: float | None, queries: list[str]) -> list[str]:
    """Report lines: candidates → after dedupe → gate pass → score cutoff → LLM in → included; then per search."""
    passed = [p for p in papers if p.gate_pass and not p.retracted]
    above = [p for p in passed if cutoff is None or p.score >= cutoff]
    lines = [f"Funnel: {len(raw)} candidates fetched → {len(papers)} after dedupe (incl. manifest papers) → "
             f"{len(passed)} gate pass → {len(above)} score >= {cutoff} → "
             f"{sum(llm_in(p) for p in above)} LLM in ({sum(p.llm_label == 'out' and not llm_in(p) for p in above)} "
             f"out, {sum(p.llm_label is None for p in above)} not checked; {sum(bool(p.llm_override) for p in above)} "
             f"overridden) → {sum((p.reason or '').startswith('abstract only') for p in papers)} abstract-only "
             f"skipped, {sum((p.reason or '').startswith('abstract re-check') for p in papers)} failed the abstract "
             f"re-check → {sum(p.included for p in papers)} included",
             f"{'search':52s} {'cand':>5s} {'gate':>5s} {'incl':>5s}"]
    for q in queries:
        found = [p for p in papers if q in p.found_by]
        lines.append(f"{q[:52]:52s} {sum(q == r for p in raw for r in p.found_by):5d} "
                     f"{sum(bool(p.gate_pass) for p in found):5d} {sum(p.included for p in found):5d}")
    return lines


def curate(queries: list[str], candidates: int = config.CURATE_CANDIDATES, target: int = config.CURATE_TARGET_TOTAL,
           download: bool = True, search: bool = True, save: bool = True, client: OpenAlexClient | None = None,
           pubmed: PubMedClient | None = None, papers_dir: Path = config.PAPERS_DIR, manifest_path: Path = config.MANIFEST_PATH,
           audit_dir: Path | None = None, xml: fulltext.FullTextClient | None = None,
           xml_dir: Path = config.XML_DIR, abstracts_dir: Path = config.ABSTRACTS_DIR, check=None) -> list[Paper]:
    """Judge new candidates (if `search`) and every manifest paper together. With `download`, text is fetched
    (Europe PMC XML through `xml`, PDFs, Unpaywall through `xml`, abstracts); without it, only files already on disk
    count. `check` is the LLM scope check (scope_check.ScopeChecker); None skips it. The manifest is written (if
    `save`) only at the very end, so any error before that leaves the previous one in place. Every gate decision,
    dry runs included, goes to `audit_dir`/gate_audit_<date>.csv (default config.GATE_AUDIT_DIR)."""
    client, parser = client or OpenAlexClient(), PaperParser()
    pubmed = pubmed or PubMedClient()
    old = manifest.load(manifest_path)
    known = [parser.parse(r) for r in client.fetch_known(old)]
    print(f"Manifest papers re-fetched: {len(known)}/{len(old)}.")
    fresh = []
    if search:
        fresh = [parser.parse(r) for r in client.search_many(queries, total=candidates)]
        print(f"New candidates: {len(fresh)}, {sum(p.is_oa for p in fresh)} open access, "
              f"{sum(not p.abstract for p in fresh)} without an abstract in OpenAlex.")

    ids = IdAssigner({record_key(r): r["paper_id"] for r in old}, taken={f.stem for f in papers_dir.glob("*.pdf")})
    papers = dedupe(known + fresh)
    previous = {record_key(r): r for r in old}
    for p in papers:
        p.paper_id = ids.existing.get(p.key(), "")
        if p.paper_id and valid_pdf(papers_dir / f"{p.paper_id}.pdf"):
            p.pdf_file = f"{p.paper_id}.pdf"  # listed for excluded papers too, so ingest doesn't call it unknown
        if not search:  # no search this run: keep which searches found it last time
            p.found_by = list(previous.get(p.key(), {}).get("found_by") or [])
    set_designs(papers, pubmed, old, {"papers_dir": papers_dir, "xml_dir": xml_dir, "abstracts_dir": abstracts_dir})
    ranked = Scorer().score_all(papers)
    finder = TextFinder(papers_dir, xml_dir, abstracts_dir, full=xml if download else None,
                        downloader=PDFDownloader(papers_dir) if download else None,
                        pubmed=pubmed if download else None)
    # Papers already in the library with full text stay; an earlier abstract-only entry is judged again as new.
    existing = {record_key(r) for r in manifest.included(old) if r.get("text_source") != "abstract"}
    attempts = judge(ranked, target, config.CURATE_MIN_SCORE, finder, ids.assign, check, existing)

    listed = [p for p in ranked if p.paper_id]  # manifest papers + every paper we tried to get text for
    found = {p.key() for p in known}
    missing = [{**r, "included": False, "reason": "not found in OpenAlex"} for r in old if record_key(r) not in found]
    records = sorted([p.to_record() for p in listed] + missing, key=lambda r: (not r["included"], -r.get("score", 0)))
    n_in = n_in_of(records)
    sources = {s: sum(r.get("text_source") == s for r in records if r["included"]) for s in ("xml", "pdf", "abstract")}
    print(f"Judged {len(papers)} papers, {attempts} new papers tried for text. Included: {n_in} "
          f"(xml {sources['xml']}, pdf {sources['pdf']}, abstract {sources['abstract']}). Excluded: {len(records) - n_in}.")
    print("\n".join(funnel(fresh, ranked, config.CURATE_MIN_SCORE, queries)))
    flagged = [p for p in ranked if p.included and p.key() in existing and p.llm_label == "out"]
    for p in flagged:
        print(f"  kept, LLM says out: {p.paper_id}: {p.llm_reason}")
    name = f"gate_audit_{date.today()}{'' if search else '_rejudge'}.csv"  # a rejudge never overwrites a search's audit
    audit = write_gate_audit(ranked, (audit_dir or config.GATE_AUDIT_DIR) / name)
    n_pass = sum(bool(p.gate_pass) for p in ranked)
    print(f"Relevance gate: {n_pass} passed, {len(ranked) - n_pass} rejected. Audit: {audit}")
    if not save:
        print("Dry run: manifest untouched.")
        return listed
    manifest.save(records, manifest_path)
    print(f"Manifest: {manifest_path} ({len(records)} papers)")
    return listed


def n_in_of(records: list[dict]) -> int:
    return sum(bool(r.get("included")) for r in records)


CONFLICT_COLUMNS = ["paper_id", "included", "design", "design_source", "title_says", "pubmed_says", "markers_says",
                    "disagree", "llm_says"]


def conflict_rows(records: list[dict]) -> list[dict]:
    """One row per flagged paper with a paper_id: ids, labels and which sources disagree. No title or text."""
    rows = []
    for r in records:
        ev = r.get("design_evidence") or {}
        if not (r.get("design_conflict") and r.get("paper_id")):
            continue
        rows.append({"paper_id": r["paper_id"], "included": bool(r.get("included")), "design": r["design"],
                     "design_source": r.get("design_source"), "title_says": ev.get("title"),
                     "pubmed_says": ev.get("pubmed"), "markers_says": ev.get("markers"),
                     "disagree": "; ".join(ev.get("disagree", [])), "llm_says": (ev.get("llm") or {}).get("design")})
    return sorted(rows, key=lambda row: (not row["included"], row["paper_id"]))


def design_report(records: list[dict], path: Path | None = None) -> list[dict]:
    """The design audit: print a short conflict list and write it to `path` (default config.DESIGN_CONFLICTS, CSV).
    Returns the rows."""
    path = path or config.DESIGN_CONFLICTS
    rows = conflict_rows(records)
    print(f"Design audit: {len(rows)} papers where title, PubMed and text markers disagree "
          f"({sum(r['included'] for r in rows)} included). List: {path}")
    for r in rows:
        print(f"  {'IN ' if r['included'] else 'out'} {r['paper_id']:24s} {r['design']:18s} ({r['design_source']}); "
              f"disagree: {r['disagree']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CONFLICT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


@dataclass
class DesignChange:
    paper_id: str
    included: bool
    old: str
    new: str
    source: str
    old_score: float
    new_score: float


def paper_of(record: dict) -> Paper:
    names = {f.name for f in dataclasses.fields(Paper)}
    return Paper(**{k: v for k, v in record.items() if k in names})


def keyword_of(record: dict, text: str) -> str:
    """The keyword design curate stored (in the evidence, or as the design when it decided), else from `text`."""
    if keyword := (record.get("design_evidence") or {}).get("keyword"):
        return keyword
    if record.get("design_source") == "keyword":
        return record["design"]
    return keyword_design(record.get("title") or "", text)


def redesign(records: list[dict], dirs: dict | None = None, tiebreak=None) -> list[DesignChange]:
    """Re-run design detection on manifest records offline: stored PubMed types, stored text, no network (only the
    LLM tiebreaker if given). Updates design, design_source, design_evidence, design_conflict and score in place;
    included flags are left alone. Returns the papers whose design changed."""
    changes = []
    for r in records:
        p = paper_of(r)
        sections, source = design.stored_text(r, dirs)
        abstract = design.section_text(sections, ("abstract",), 5000)
        p.design = keyword_of(r, f"{p.title} {abstract}")
        assign_design(p, sections, source or "none", tiebreak)
        p.score = round(Scorer()._score(p), 4)
        if p.design != r.get("design"):
            changes.append(DesignChange(r["paper_id"], bool(r.get("included")), r.get("design"), p.design,
                                        p.design_source, r.get("score", 0.0), p.score))
        r.update(design=p.design, design_source=p.design_source, design_evidence=p.design_evidence,
                 design_conflict=p.design_conflict, score=p.score)
    return changes


def fetch_xml_only(manifest_path: Path = config.MANIFEST_PATH, client: OpenAlexClient | None = None,
                   xml: fulltext.FullTextClient | None = None, xml_dir: Path = config.XML_DIR) -> list[dict]:
    """Full text for the current library only: no search, no re-scoring, no PDF downloads, included flags unchanged.
    Reads each included paper's PMCID from OpenAlex, falls back to the NCBI ID converter, saves the XML and the
    manifest's pmcid / text_source / xml_note. Any error before the save leaves the previous manifest in place."""
    records = manifest.load(manifest_path)
    included = manifest.included(records)
    parser = PaperParser()
    pmcids = {p.key(): p.pmcid for p in (parser.parse(r) for r in (client or OpenAlexClient()).fetch_known(included))}
    for r in included:
        r["pmcid"] = r.get("pmcid") or pmcids.get(record_key(r))
    fulltext.attach_xml(records, xml or fulltext.FullTextClient(), xml_dir)
    manifest.save(records, manifest_path)
    for r in included:
        print(f"{r['text_source']:3s} {r['paper_id']:22s} {r.get('pmcid') or '-':12s} {r.get('xml_note') or ''}")
    print(f"Full text: {sum(r['text_source'] == 'xml' for r in included)} of {len(included)} from XML. "
          f"Manifest: {manifest_path}")
    return records


def run_redesign(manifest_path: Path = config.MANIFEST_PATH, conflicts: Path | None = None) -> list:
    records = manifest.load(manifest_path)
    changes = redesign(records)
    for c in changes:
        print(f"{'IN ' if c.included else 'out'} {c.paper_id:24s} {c.old} -> {c.new} ({c.source}); "
              f"score {c.old_score:.4f} -> {c.new_score:.4f}")
    print(f"Design changed: {len(changes)} of {len(records)} ({sum(c.included for c in changes)} included).")
    design_report(records, conflicts)
    manifest.save(records, manifest_path)
    print(f"Manifest: {manifest_path}. Run python -m src.ingest to update the payloads (no re-embedding).")
    return changes


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate resistance-training papers from OpenAlex.")
    ap.add_argument("query", nargs="?", help="single search query (default: config.CURATE_QUERIES)")
    ap.add_argument("--candidates", type=int, default=config.CURATE_CANDIDATES, help="papers to fetch from OpenAlex")
    ap.add_argument("--target", type=int, default=config.CURATE_TARGET_TOTAL, help="library size to reach")
    ap.add_argument("--no-download", action="store_true",
                    help="dry run: no text fetched, no LLM calls (cached labels only), manifest untouched")
    ap.add_argument("--rejudge", action="store_true",
                    help="no search or downloads: re-fetch manifest papers, re-score, update included flags")
    ap.add_argument("--fetch-xml", action="store_true",
                    help="only fetch Europe PMC full-text XML for the current library: no search, scoring or downloads")
    ap.add_argument("--redesign", action="store_true",
                    help="offline: re-run design detection on the manifest (stored PubMed types and text), re-score, "
                         "write the design audit; no search, downloads or included-flag changes")
    args = ap.parse_args()

    if args.redesign:
        run_redesign()
        return
    if args.fetch_xml:
        try:
            fetch_xml_only()
        except Exception as e:
            print(f"Full-text fetch failed ({type(e).__name__}: {redact(e)}). Previous manifest kept.", file=sys.stderr)
            sys.exit(1)
        return
    from .scope_check import ScopeChecker
    queries = [args.query] if args.query else config.CURATE_QUERIES
    try:
        check = ScopeChecker(live=not args.no_download)
        papers = curate(queries, candidates=args.candidates, target=args.target,
                        download=not (args.no_download or args.rejudge), search=not args.rejudge,
                        save=not args.no_download, xml=fulltext.FullTextClient(), check=check)
    except Exception as e:
        print(f"Curation failed ({type(e).__name__}: {redact(e)}). Previous manifest kept.", file=sys.stderr)
        sys.exit(1)
    design_report([p.to_record() for p in papers])
    for p in papers:
        status = "IN " if p.included else "out"
        print(f"{status} [{p.score:.3f}] {p.paper_id:22s} {(p.text_source or '-'):8s} {p.title[:55]:55s} {p.reason or ''}")
    s = check.stats
    print(f"LLM check: {s['labelled']} labelled this run, {s['cache_hits']} from cache, {s['unparseable']} unparseable, "
          f"{s['not_labelled']} not labelled; {s['tokens']} tokens this run, {check.tokens_today()} today"
          + (f". Stopped: {check.stopped}" if check.stopped else ""))


if __name__ == "__main__":
    main()
