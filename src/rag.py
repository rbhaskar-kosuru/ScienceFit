"""RAG: search (config.SEARCH_MODE: dense, bm25 or hybrid) → rerank → refuse or generate → validate citations."""
import re
import math
import argparse

from . import config, llm, logs
from .citations import PAPER_ID, validate_citations
from .claim_check import ClaimChecker
from .health_mention import mentions_health, mentions_own_health, with_referral
from .ingest import contextual_header
from .store import VectorStore
from .prompts import get_prompt
from .rewrite import Rewriter
from .small_talk import OFF_TOPIC_TEXT, UNSAFE_TEXT, small_talk_text, word_stems
from .trace import AskRecord

log = logs.get("rag")

# A refusal ends with the referral line only when the message has a health cue (src/health_mention.py
# mentions_health): a refused health question still points to a professional, "how many sets for biceps" doesn't.
REFERRAL = ("If this is about a health condition, an injury, pain, medication or a diet, please see a doctor or "
            "physiotherapist (a registered dietitian for diets).")
NO_EVIDENCE = (
    "I couldn't find evidence for that in the ScienceFit library. "
    "Try rephrasing, or ask about a topic the ingested papers cover."
)
# rec.refused stage → (refusal text, reply_type). /ask's `reply_type`: answer, small_talk or one of these.
REFUSALS = {"no_relevant": (NO_EVIDENCE, "no_evidence"), "claims_unsupported": (NO_EVIDENCE, "no_evidence"),
            "off_topic": (OFF_TOPIC_TEXT, "off_topic"), "unsafe": (UNSAFE_TEXT, "unsafe")}

SOURCE_FIELDS = ("title", "first_author", "year", "journal", "doi", "design", "curated", "text_source")
WORD = re.compile(r"[a-z0-9]+")
# Summarise other studies by design: labelled as such
LABELLED_DESIGNS = ("narrative_review", "scoping_review", "position_stand")


class RAG:
    def __init__(self, store=None, reranker=None, generate=llm.generate, prompt_version: str | None = None,
                 sorter=None):
        self.store = store or VectorStore()
        if reranker is None:
            from .rerank import Reranker  # the model loads on the first score()
            reranker = Reranker()
        self.reranker = reranker
        self.generate = generate
        self.prompt = get_prompt(prompt_version or config.LLM_PROMPT_VERSION)
        self.claim_checker = ClaimChecker()  # runs when config.CLAIM_CHECK_ENABLED (read per answer)
        self.rewriter = Rewriter()  # runs when config.REWRITE_ENABLED (read per question) and nothing passed
        # src/small_talk.py Sorter, when config.SMALL_TALK_ENABLED (read per message). None = not sorted (the old
        # word rule): the API passes one; evals opt in, so their runs stay comparable.
        self.sorter = sorter

    def ask(self, question: str, top_k: int = config.TOP_K, record: AskRecord | None = None,
            small_talk_turns: int = 0) -> dict:
        """`record` (the API's trace) gets step times, the sort, the candidates, the hits, the validator result and
        the provider's token usage. Nothing else changes with it. `small_talk_turns`: small-talk replies in a row
        before this message (the page counts them); from SMALL_TALK_NUDGE_AFTER on, small talk adds examples."""
        rec = record if record is not None else AskRecord()
        sorted_as = self._sort(question, rec)
        if sorted_as is not None and sorted_as.type == "small_talk":
            return response(small_talk_text(sorted_as.reply, small_talk_turns), reply_type="small_talk")
        if sorted_as is not None and sorted_as.type in ("off_topic", "unsafe"):
            rec.refused = sorted_as.type
            return refusal(question, sorted_as.type)
        res = self.retrieve(question, top_k, rec, word_rule=sorted_as is None or sorted_as.type is None)
        rec.reranked, rec.hits, rec.refused = res["reranked"], res["hits"], res["refused"]
        hits = res["hits"]
        if not hits:
            log.debug("refused: %s", res["refused"])
            return refusal(question, res["refused"])
        answer = self._generate(question, hits, rec)
        allowed = {h["paper"] for h in hits}
        with rec.step("citation_check"):
            cited, unverified = validate_citations(answer, allowed)
        rec.validator = validator_result(cited, unverified)
        checked = self._check_claims(question, answer, hits, rec)
        if checked is not None and checked.all_removed:
            rec.refused = "claims_unsupported"
            return refusal(question, rec.refused)
        if checked is not None and checked.result.removed:
            answer, before = checked.answer, cited
            cited, unverified = validate_citations(answer, allowed)
            rec.validator = validator_result(cited, unverified)
            return response(self._referred(question, answer, rec), sources=pruned(sources(hits, cited), before),
                            unverified=unverified)
        log.debug("answered: %d hits, %d cited, %d unverified", len(hits), len(cited), len(unverified))
        return response(self._referred(question, answer, rec), sources=sources(hits, cited), unverified=unverified)

    def _sort(self, question: str, rec: AskRecord):
        """The sorter's SortResult when SMALL_TALK_ENABLED and a sorter is set, else None. Its `type` is None when
        sorting failed (fail open: the question path, with the word rule). A spent daily budget raises."""
        if not config.SMALL_TALK_ENABLED or self.sorter is None:
            return None
        with rec.step("sort"):
            result = self.sorter.sort(question)
        rec.sort = result.trace()
        return result

    @staticmethod
    def _referred(question: str, answer: str, rec: AskRecord) -> str:
        """An answer to a question about the asker's own condition, medication or injury ends with the referral
        line (added once, after the claim check, so the check never removes it). Refusals already carry it."""
        if not mentions_own_health(question):
            return answer
        answer, rec.referral_added = with_referral(answer, REFERRAL)
        return answer

    def _check_claims(self, question: str, answer: str, hits: list[dict], rec: AskRecord):
        """The claim check (src/claim_check.py) when CLAIM_CHECK_ENABLED, else None. It never raises: a failed
        check keeps the answer and says so in rec.claim_check["error"]."""
        if not config.CLAIM_CHECK_ENABLED or self.claim_checker is None:
            return None
        with rec.step("claim_check"):
            checked = self.claim_checker.check(question, answer, hits)
        rec.claim_check = checked.result.trace()
        return checked

    def _generate(self, question: str, hits: list[dict], rec: AskRecord) -> str:
        """The LLM step; the token usage is read even when the call fails (BudgetedGenerate keeps it per thread)."""
        try:
            with rec.step("llm"):
                return normalise_brackets(self.generate(self.prompt.system, self.prompt.build(question, hits)))
        finally:
            rec.usage = dict(getattr(self.generate, "usage", None) or {})

    def retrieve(self, question: str, top_k: int = config.TOP_K, record: AskRecord | None = None,
                 word_rule: bool = True) -> dict:
        """The search path ask() uses, every stage kept (the retrieval eval scores them): "pool" (vector search),
        "reranked" (the capped candidates, reranked, before the threshold and the top-k cut) and "hits" (what the
        LLM gets). "refused": "off_topic", "no_relevant" or None. "no_relevant": nothing above MIN_RERANK_SCORE and,
        if MIN_SEARCH_SCORE is set and the top search score reaches it, nothing above MIN_FALLBACK_RERANK either.
        If REWRITE_ENABLED, a "no_relevant" question gets one more try with a rewritten search query (_rescue);
        "rewrite" is its trace, None when it didn't run. Settings are read at call time, so the eval can override
        them at run time. `record` gets the search, rerank and rewrite times. `word_rule` False: the message sorter
        already said "question", so the under-3-words rule is skipped."""
        rec = record if record is not None else AskRecord()
        if word_rule and off_topic(question):
            return {"pool": [], "reranked": [], "hits": [], "refused": "off_topic", "rewrite": None}
        with rec.step("search"):
            pool = self.store.query(question, k=config.CANDIDATE_POOL, mode=config.SEARCH_MODE)
        with rec.step("rerank"):
            reranked = self.rerank(question, select(pool, config.CANDIDATE_K, config.CANDIDATE_PER_PAPER))
        relevant = passing(reranked, pool)
        if not relevant and config.REWRITE_ENABLED and self.rewriter is not None:
            reranked = self._rescue(question, reranked, rec)
            relevant = passing(reranked, pool)
        hits = select(relevant, top_k, config.MAX_CHUNKS_PER_PAPER)
        return {"pool": pool, "reranked": reranked, "hits": hits, "refused": None if hits else "no_relevant",
                "rewrite": rec.rewrite}

    def _rescue(self, question: str, reranked: list[dict], rec: AskRecord) -> list[dict]:
        """Search again with the rewritten query; its new candidates (deduped by chunk, the per-paper cap counted
        over both searches) are reranked against the ORIGINAL question and merged in. The rewrite only adds
        candidates: the same cutoff then decides, and the dense fallback still looks at the original pool only.
        Any rewrite failure leaves `reranked` as it was."""
        with rec.step("rewrite"):
            result = self.rewriter.rewrite(question)
        rec.rewrite = result.trace()
        if not result.used:
            return reranked
        with rec.step("rewrite_search"):
            extra = self.store.query(result.query, k=config.CANDIDATE_POOL, mode=config.SEARCH_MODE)
        seen = {chunk_key(h) for h in reranked}
        merged = select(reranked + select(extra, config.CANDIDATE_K, config.CANDIDATE_PER_PAPER),
                        2 * config.CANDIDATE_K, config.CANDIDATE_PER_PAPER)
        new = [h for h in merged if chunk_key(h) not in seen]
        rec.rewrite["new_candidates"] = len(new)
        if not new:
            return reranked
        with rec.step("rewrite_rerank"):
            scored = self.rerank(question, new)
        return sorted(reranked + scored, key=lambda h: h["rank_score"], reverse=True)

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


def chunk_key(hit: dict) -> tuple:
    return hit["paper"], hit.get("chunk_index")


def passing(reranked: list[dict], pool: list[dict]) -> list[dict]:
    """Chunks at or above MIN_RERANK_SCORE; if none and the original question's pool is a close match (fallback B),
    those at or above MIN_FALLBACK_RERANK."""
    relevant = [h for h in reranked if h["relevance"] >= config.MIN_RERANK_SCORE]
    if not relevant and close_match(pool):
        relevant = [h for h in reranked if h["relevance"] >= config.MIN_FALLBACK_RERANK]
    return relevant


def close_match(pool: list[dict]) -> bool:
    """Combined refusal rule: the top dense (cosine) score reaches MIN_SEARCH_SCORE. Off when it is None, and in the
    bm25 / hybrid modes, whose scores are not cosine similarities."""
    if config.MIN_SEARCH_SCORE is None or config.SEARCH_MODE != "dense" or not pool:
        return False
    return max(h.get("search_score") or 0.0 for h in pool) >= config.MIN_SEARCH_SCORE


def off_topic(question: str) -> bool:
    """Under 3 words and no fitness term ("hi", "thanks"): refuse without searching. Plurals count ("sets")."""
    words = WORD.findall(question.lower())
    return len(words) < 3 and not word_stems(question) & config.FITNESS_TERMS


def normalise_brackets(answer: str) -> str:
    """Some models cite as 【grgic_2021】; turn it into [grgic_2021] for the validator and the UI."""
    return answer.replace("【", "[").replace("】", "]")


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


def pruned(srcs: list[dict], cited_before: set[str]) -> list[dict]:
    """Sources without the papers the claim check took out: cited before it, not after. Papers that were never
    cited stay, as "retrieved, not cited"."""
    return [s for s in srcs if s["cited"] or s["paper_id"].lower() not in cited_before]


def evidence(design: str | None) -> str:
    """Paper-level label from the study design only, so one paper gets the same label in every answer:
    "narrative_review", "scoping_review", "position_stand", or "primary" (everything else, including meta-analyses
    and systematic reviews, which pool data). Which passages were sent varies per answer: that is
    `secondhand_passage`."""
    return design if design in LABELLED_DESIGNS else "primary"


def cites_nothing(res: dict) -> bool:
    """True for an answer (not a refusal) that has sources but cites none of them: the UI warns about it."""
    return not res.get("refused") and bool(res.get("sources")) and not any(s.get("cited") for s in res["sources"])


def refusal(question: str, stage: str) -> dict:
    """The fixed refusal for a refusal stage; it ends with the referral line only when the message has a health cue
    (condition, injury, pain, medication, diet problem), whoever it is about."""
    text, reply_type = REFUSALS[stage]
    if mentions_health(question):
        text = text + "\n\n" + REFERRAL
    return response(text, refused=True, reply_type=reply_type)


def response(answer: str, refused: bool = False, sources: list | None = None, unverified: list | None = None,
             reply_type: str | None = None) -> dict:
    """`reply_type`: answer, small_talk, no_evidence, off_topic or unsafe; by default answer, or no_evidence for a
    refusal."""
    res = {"answer": answer, "refused": refused, "sources": sources or [], "unverified_citations": unverified or []}
    res["no_citations"] = cites_nothing(res)
    res["reply_type"] = reply_type or ("no_evidence" if refused else "answer")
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
