"""RAG: search (config.SEARCH_MODE: dense, bm25 or hybrid) → rerank → refuse or generate → validate citations."""
import re
import math
import argparse

from . import config, llm, logs
from .ingest import contextual_header
from .store import VectorStore
from .prompts import get_prompt
from .trace import AskRecord

log = logs.get("rag")

# Every refusal ends with one referral line, whatever the question (no keyword filter): a refused health question
# should still point to a professional.
REFERRAL = ("If this is about a health condition, an injury, pain, medication or a diet, please see a doctor or "
            "physiotherapist (a registered dietitian for diets).")
NO_EVIDENCE = (
    "I couldn't find evidence for that in the ScienceFit library. "
    "Try rephrasing, or ask about a topic the ingested papers cover.\n\n" + REFERRAL
)

CITATION = re.compile(r"\[([^\[\]]+)\](?!\()")  # [tag] but not markdown links [text](url)
PAREN_CITATION = re.compile(r"\(([^()]+)\)")  # (currier_2026); only paper-ID-shaped tags count
PAPER_ID = re.compile(r"[a-z][a-z0-9]*_\d{4}[a-z]?", re.I)  # citation_key() shape: cribb_2007, Borde_2015
AUTHOR_CITATION = re.compile(r"[A-Z][\w'’-]+.*(?:\bet al\b|\b(?:19|20)\d{2}[a-z]?\b)")  # [Cribb et al.], [Smith 2019]
NOT_CITATION = re.compile(r"[<>=%±]")  # statistics: [P < 0.05], [n = 12], [95% CI 1.1–2.3]
SOURCE_FIELDS = ("title", "first_author", "year", "journal", "doi", "design", "curated", "text_source")
WORD = re.compile(r"[a-z0-9]+")
# Summarise other studies by design: labelled as such
LABELLED_DESIGNS = ("narrative_review", "scoping_review", "position_stand")


class RAG:
    def __init__(self, store=None, reranker=None, generate=llm.generate, prompt_version: str | None = None):
        self.store = store or VectorStore()
        if reranker is None:
            from .rerank import Reranker  # the model loads on the first score()
            reranker = Reranker()
        self.reranker = reranker
        self.generate = generate
        self.prompt = get_prompt(prompt_version or config.LLM_PROMPT_VERSION)

    def ask(self, question: str, top_k: int = config.TOP_K, record: AskRecord | None = None) -> dict:
        """`record` (the API's trace) gets step times, the candidates, the hits, the validator result and the
        provider's token usage. Nothing else changes with it."""
        rec = record if record is not None else AskRecord()
        res = self.retrieve(question, top_k, rec)
        rec.reranked, rec.hits, rec.refused = res["reranked"], res["hits"], res["refused"]
        hits = res["hits"]
        if not hits:
            log.debug("refused: %s", res["refused"])
            return response(NO_EVIDENCE, refused=True)
        answer = self._generate(question, hits, rec)
        with rec.step("citation_check"):
            cited, unverified = validate_citations(answer, {h["paper"] for h in hits})
        rec.validator = validator_result(cited, unverified)
        log.debug("answered: %d hits, %d cited, %d unverified", len(hits), len(cited), len(unverified))
        return response(answer, sources=sources(hits, cited), unverified=unverified)

    def _generate(self, question: str, hits: list[dict], rec: AskRecord) -> str:
        """The LLM step; the token usage is read even when the call fails (BudgetedGenerate keeps it per thread)."""
        try:
            with rec.step("llm"):
                return normalise_brackets(self.generate(self.prompt.system, self.prompt.build(question, hits)))
        finally:
            rec.usage = dict(getattr(self.generate, "usage", None) or {})

    def retrieve(self, question: str, top_k: int = config.TOP_K, record: AskRecord | None = None) -> dict:
        """The search path ask() uses, every stage kept (the retrieval eval scores them): "pool" (vector search),
        "reranked" (the capped candidates, reranked, before the threshold and the top-k cut) and "hits" (what the
        LLM gets). "refused": "off_topic", "no_relevant" or None. "no_relevant": nothing above MIN_RERANK_SCORE and,
        if MIN_SEARCH_SCORE is set and the top search score reaches it, nothing above MIN_FALLBACK_RERANK either.
        Settings are read at call time, so the eval can override them at run time. `record` gets the search and
        rerank times."""
        rec = record if record is not None else AskRecord()
        if off_topic(question):
            return {"pool": [], "reranked": [], "hits": [], "refused": "off_topic"}
        with rec.step("search"):
            pool = self.store.query(question, k=config.CANDIDATE_POOL, mode=config.SEARCH_MODE)
        with rec.step("rerank"):
            reranked = self.rerank(question, select(pool, config.CANDIDATE_K, config.CANDIDATE_PER_PAPER))
        relevant = [h for h in reranked if h["relevance"] >= config.MIN_RERANK_SCORE]
        if not relevant and close_match(pool):
            relevant = [h for h in reranked if h["relevance"] >= config.MIN_FALLBACK_RERANK]
        hits = select(relevant, top_k, config.MAX_CHUNKS_PER_PAPER)
        return {"pool": pool, "reranked": reranked, "hits": hits, "refused": None if hits else "no_relevant"}

    def candidates(self, question: str) -> list[dict]:
        """Top CANDIDATE_POOL chunks from the search (config.SEARCH_MODE), then best-first with at most
        CANDIDATE_PER_PAPER per paper, up to CANDIDATE_K. Contextual headers make every chunk of a title-matching paper look close, so without
        the cap one paper fills all the reranker's slots."""
        pool = self.store.query(question, k=config.CANDIDATE_POOL, mode=config.SEARCH_MODE)
        return select(pool, config.CANDIDATE_K, config.CANDIDATE_PER_PAPER)

    def rerank(self, question: str, hits: list[dict]) -> list[dict]:
        """Rank by logit + QUALITY_WEIGHT x curation score - INTRO_PENALTY (introduction chunks). The reranker reads
        the same contextual header the chunk was embedded with. "relevance" is the sigmoid, for the threshold."""
        passages = [contextual_header(h.get("title"), h.get("section")) + h["text"] for h in hits]
        for h, logit in zip(hits, self.reranker.score(question, passages)):
            h["logit"] = round(logit, 4)
            h["relevance"] = round(1 / (1 + math.exp(-logit)), 4)
            penalty = config.INTRO_PENALTY if h.get("section") == "introduction" else 0.0
            h["rank_score"] = logit + config.QUALITY_WEIGHT * h.get("score", 0.5) - penalty
        return sorted(hits, key=lambda h: h["rank_score"], reverse=True)


def select(hits: list[dict], top_k: int = config.TOP_K, per_paper: int = config.MAX_CHUNKS_PER_PAPER) -> list[dict]:
    """Best-first, at most `per_paper` chunks from any one paper, so one paper can't crowd out the rest."""
    chosen, counts = [], {}
    for h in hits:
        if counts.get(h["paper"], 0) < per_paper:
            chosen.append(h)
            counts[h["paper"]] = counts.get(h["paper"], 0) + 1
            if len(chosen) == top_k:
                break
    return chosen


def close_match(pool: list[dict]) -> bool:
    """Combined refusal rule: the top dense (cosine) score reaches MIN_SEARCH_SCORE. Off when it is None, and in the
    bm25 / hybrid modes, whose scores are not cosine similarities."""
    if config.MIN_SEARCH_SCORE is None or config.SEARCH_MODE != "dense" or not pool:
        return False
    return max(h.get("search_score") or 0.0 for h in pool) >= config.MIN_SEARCH_SCORE


def off_topic(question: str) -> bool:
    """Under 3 words and no fitness term ("hi", "thanks"): refuse without searching. Plurals count ("sets")."""
    words = WORD.findall(question.lower())
    stems = {w for word in words for w in (word, word.removesuffix("s"), word.removesuffix("es"))}
    return len(words) < 3 and not stems & config.FITNESS_TERMS


def normalise_brackets(answer: str) -> str:
    """Some models cite as 【grgic_2021】; turn it into [grgic_2021] for the validator and the UI."""
    return answer.replace("【", "[").replace("】", "]")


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


def validator_result(cited: set[str], unverified: list[str]) -> dict:
    """For the trace: "valid" = retrieved paper IDs cited; "invalid" = paper-ID-shaped tags not retrieved;
    "unverified" = every citation that failed (invalid + author-style, e.g. [Smith 2019])."""
    return {"valid": sorted(cited), "invalid": [t for t in unverified if PAPER_ID.fullmatch(t)],
            "unverified": list(unverified), "no_citations": not cited}


def sources(hits: list[dict], cited: set[str]) -> list[dict]:
    by_paper = {}
    for h in hits:
        src = by_paper.setdefault(h["paper"], {
            "paper_id": h["paper"],
            **{k: h[k] for k in SOURCE_FIELDS if k in h},
            "cited": h["paper"] in cited,
            "relevance": h["relevance"],
            "chunks": [],
        })
        src["chunks"].append({"index": h["chunk_index"], "section": h.get("section", "unknown"),
                              "secondhand": bool(h.get("secondhand", False))})
        src["relevance"] = max(src["relevance"], h["relevance"])
    for src in by_paper.values():
        src["evidence"] = evidence(src.get("design"))
        src["secondhand_passage"] = src["evidence"] == "primary" and any(c["secondhand"] for c in src["chunks"])
    return sorted(by_paper.values(), key=lambda s: (not s["cited"], -s["relevance"]))


def evidence(design: str | None) -> str:
    """Paper-level label from the study design only, so one paper gets the same label in every answer:
    "narrative_review", "scoping_review", "position_stand", or "primary" (everything else, including meta-analyses
    and systematic reviews, which pool data). Which passages were sent varies per answer: that is
    `secondhand_passage`."""
    return design if design in LABELLED_DESIGNS else "primary"


def cites_nothing(res: dict) -> bool:
    """True for an answer (not a refusal) that has sources but cites none of them: the UI warns about it."""
    return not res.get("refused") and bool(res.get("sources")) and not any(s.get("cited") for s in res["sources"])


def response(answer: str, refused: bool = False, sources: list | None = None, unverified: list | None = None) -> dict:
    res = {"answer": answer, "refused": refused, "sources": sources or [], "unverified_citations": unverified or []}
    res["no_citations"] = cites_nothing(res)
    return res


def main() -> None:
    """Print reranker scores for a question without calling the LLM. Use it to tune MIN_RERANK_SCORE.
    Rows are in rank order (logit + quality - intro penalty); keep/drop compares the 0-1 relevance."""
    ap = argparse.ArgumentParser(description="Show reranker relevance scores for a question.")
    ap.add_argument("question")
    question = ap.parse_args().question
    rag = RAG(generate=None)
    if off_topic(question):
        print("Refused before searching: under 3 words and no fitness term.")
        return
    print("logit   relev  rank    verdict  paper (section)")
    for h in rag.rerank(question, rag.candidates(question))[:10]:
        verdict = "keep" if h["relevance"] >= config.MIN_RERANK_SCORE else "drop"
        print(f"{h['logit']:+6.2f}  {h['relevance']:.3f}  {h['rank_score']:+6.2f}  {verdict}     "
              f"[{h['paper']}] ({h.get('section', 'unknown')}) {h['text'][:60]}")


if __name__ == "__main__":
    main()
