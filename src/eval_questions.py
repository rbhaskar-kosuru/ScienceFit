"""Question sets for the retrieval eval (evals/retrieval/).

    python -m src.eval_questions generate       # Part A: 80 generated questions -> questions.jsonl
    python -m src.eval_questions review         # Part B: real set + LLM candidate papers -> gold_review.md
    python -m src.eval_replace                  # B13: swap unsuitable generated questions (see that module)
    python -m src.eval_questions apply-review   # after ticking gold_review.md: gold -> real_questions_v1.jsonl

Generated questions: 80 chunks of corpus v1, stratified by (text_source, design), at most 2 per paper. Call 1 writes
a question answerable from the chunk, call 2 rewrites it as a gym-goer would type it; questions that still point at
the paper are dropped and the next chunk of the same stratum is tried. Gold = the source paper, anchored as
paper_id + section + relative position in the section (0-1), never a chunk ID, so the set survives re-chunking.

Every LLM output is cached in evals/runs/ (a rerun costs no tokens). A rate-limit error (Groq's quota spent) stops
the run; progress stays in the cache and the next run resumes. Committed files hold questions, paper IDs, sections,
positions and titles, never chunk or abstract text.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import config

EVAL_DIR = config.ROOT / "evals" / "retrieval"
QUESTIONS = EVAL_DIR / "questions.jsonl"
REAL_QUESTIONS = EVAL_DIR / "real_questions_v1.jsonl"
GOLD_REVIEW = EVAL_DIR / "gold_review.md"
SPOT_CHECK = EVAL_DIR / "spot_check.json"
REPLACEMENTS = EVAL_DIR / "replacements.json"  # B13 log, written by src/eval_replace.py
LLM_CACHE = config.ROOT / "evals" / "runs" / "retrieval_llm_cache.json"
CANDIDATES_CACHE = config.ROOT / "evals" / "runs" / "retrieval_candidates.json"  # holds reasons; review rebuilds from it

SEED = 42
N_QUESTIONS = 80
N_TUNING = 60
PER_PAPER = 2
MIN_CHARS = 400            # shorter chunks are too thin to ask about
CANDIDATE_BATCH = 20       # papers per candidate call: keeps each request under Groq's 8K tokens/minute
ABSTRACT_CHARS = 400       # abstract cut sent with each title for the candidate calls
MAX_CANDIDATES = 8
SPOT_CHECK_N = 8
LLM_PARAMS = {"reasoning_effort": "low"}  # gpt-oss: fewer reasoning tokens per call

REAL_SET = [
    "Low repetitions or high repetitions: which are better for muscle hypertrophy?",
    "In a cutting phase, what is the ideal number of sets to do for muscle retention?",
    "Does strength training help in losing body fat in a cutting phase?",
    "Are free weights better than machines for a beginner?",
    "Does creatine really help with getting extra reps in beginners?",
    "Will there be any loss of strength if creatine usage is stopped?",
    "Doing ab crunches or core exercises really helps with fat loss in the midsection area?",
    "For really obese older people, are there any benefits of strength training?",
    "Obese people should prioritize strength training for fat loss or cardio?",
    "Is tricep overhead extension better than tricep pushdown to train my long head of triceps?",
]

# --- prompts ---

ASK_SYSTEM = "You write test questions for a search engine over resistance-training research papers."
ASK_PROMPT = """Section of the paper: {section}
Passage:
<<<
{text}
>>>

Write ONE question that this passage answers: a finding, recommendation or fact about training, nutrition,
supplements or their effects. The question must make sense on its own to someone who has not seen the passage.
Do not ask about the paper itself, its authors, its search strategy, statistics or reference numbers.
If the passage contains nothing a reader could ask about (references, affiliations, funding, bare numbers),
reply with the single word SKIP. Otherwise reply with the question only."""

PLAIN_SYSTEM = "You rewrite questions the way a regular gym-goer would type them into a fitness chatbot."
PLAIN_PROMPT = """Rewrite this question in plain gym-goer words: one short question, casual but clear.
No "this study", "the authors", "the review", "the participants", no author names, no abbreviations or study
jargon a gym-goer wouldn't use (say it simply instead). Keep the meaning, so the same evidence still answers it.

Question: {question}

Reply with the rewritten question only."""

CANDIDATE_SYSTEM = "You match fitness questions to research papers that could answer them. You reply with JSON only."
CANDIDATE_PROMPT = """Questions:
{questions}

Papers (paper_id | title | start of abstract):
{papers}

For each question, pick the papers from THIS list whose findings would help answer it (at most {k} per question,
none if no paper fits). Give each a strength: 3 = directly answers it, 2 = clearly relevant, 1 = partly relevant,
and a one-line reason (max 15 words). Reply with JSON only, every question id as a key:
{{"R1": [{{"paper_id": "...", "strength": 3, "reason": "..."}}], "R2": [], ...}}"""

POINTS_AT_PAPER = re.compile(
    r"\b(?:this|the|these|that|present|current)\s+(?:study|studies|paper|article|review|meta-?analys[ie]s|analysis|"
    r"trial|investigation|passage|text|research|authors?|researchers|participants|sample|cohort|data)\b"
    r"|\bet al\b|\bauthors?\b|\bpassage\b|\bSKIP\b", re.I)
FIGURE_CAPTION = re.compile(r"^\s*(?:fig(?:ure)?\.?|table|supplementary)\s*[a-z]?\d", re.I)
REFERENCE_MARKS = re.compile(r"\b(?:19|20)\d{2}\s*;\s*\d+|\bdoi\b|https?://|\bPMID\b", re.I)


class QuotaSpent(RuntimeError):
    """The LLM provider refused for rate or quota: stop, keep progress, resume on the next run."""


# --- anchors and positions ---

def anchor(paper_id: str, section: str, position: float) -> str:
    """"paper_id#section@0.50": where a question's answer sits, independent of chunk IDs."""
    return f"{paper_id}#{section}@{position:.2f}"


def parse_anchor(text: str) -> tuple[str, str, float]:
    m = re.fullmatch(r"([^#@\s]+)#([a-z_]+)@([01](?:\.\d+)?)", text)
    if not m:
        raise ValueError(f"not an anchor: {text!r}")
    return m.group(1), m.group(2), float(m.group(3))


def with_positions(chunks: list[dict]) -> list[dict]:
    """Add "position": the chunk's place among its paper's chunks with the same section label, 0 (first) to 1 (last)."""
    groups = defaultdict(list)
    for c in chunks:
        groups[(c["paper"], c["section"])].append(c)
    for group in groups.values():
        group.sort(key=lambda c: c["chunk_index"])
        for i, c in enumerate(group):
            c["position"] = round(i / (len(group) - 1), 2) if len(group) > 1 else 0.0
    return chunks


def eligible(chunk: dict) -> bool:
    """Prose worth asking about: not a table, figure caption or reference list, and long enough."""
    text = chunk["text"].strip()
    if chunk["section"] == "table" or len(text) < MIN_CHARS or FIGURE_CAPTION.match(text):
        return False
    if len(REFERENCE_MARKS.findall(text)) >= 2:
        return False
    letters = sum(ch.isalpha() for ch in text)
    return letters / len(text) >= 0.6  # digit-heavy: an unlabelled table


def points_at_paper(question: str, first_author: str | None = None) -> bool:
    if POINTS_AT_PAPER.search(question):
        return True
    surname = (first_author or "").split()[-1:] or [""]
    return len(surname[0]) > 2 and re.search(rf"\b{re.escape(surname[0])}\b", question, re.I) is not None


# --- sampling ---

def quotas(papers_per_stratum: dict, n: int = N_QUESTIONS, total_papers: int | None = None) -> dict:
    """Questions per stratum, proportional to its papers (largest remainder), at least 1, at most PER_PAPER x papers."""
    total = total_papers or sum(papers_per_stratum.values())
    raw = {s: n * c / total for s, c in papers_per_stratum.items()}
    q = {s: max(1, min(int(r), PER_PAPER * papers_per_stratum[s])) for s, r in raw.items()}
    for s in sorted(raw, key=lambda s: raw[s] - int(raw[s]), reverse=True):
        if sum(q.values()) >= n:
            break
        if q[s] < PER_PAPER * papers_per_stratum[s] and q[s] <= raw[s]:
            q[s] += 1
    while sum(q.values()) > n:  # the minimum of 1 can overshoot: take from the largest
        q[max(q, key=q.get)] -= 1
    return q


def stratum_queue(chunks: list[dict], rng: random.Random) -> list[dict]:
    """Eligible chunks of one stratum in try order: one per paper (papers shuffled), then a second per paper from
    a different section where possible, then the rest."""
    by_paper = defaultdict(list)
    for c in chunks:
        if eligible(c):
            by_paper[c["paper"]].append(c)
    papers = sorted(by_paper)
    rng.shuffle(papers)
    for p in papers:
        rng.shuffle(by_paper[p])
        first = by_paper[p][0]
        rest = sorted(by_paper[p][1:], key=lambda c: c["section"] == first["section"])  # other sections first
        by_paper[p] = [first] + rest
    queue, depth = [], max((len(v) for v in by_paper.values()), default=0)
    for i in range(depth):
        queue += [by_paper[p][i] for p in papers if i < len(by_paper[p])]
    return queue


def split_ids(ids: list[str], n_tuning: int = N_TUNING, seed: int = SEED) -> dict[str, str]:
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    return {qid: "tuning" if i < n_tuning else "heldout" for i, qid in enumerate(shuffled)}


# --- LLM with a cache ---

class CachedLLM:
    """generate(system, prompt) through LLMClient, cached by a hash of model + params + messages."""

    def __init__(self, client=None, path: Path = LLM_CACHE, usage_log: Path | None = None, step: str = ""):
        if client is None:
            from .llm import LLMClient
            client = LLMClient(extra_params={**config.LLM_EXTRA_PARAMS, **LLM_PARAMS})
        self.client, self.path = client, path
        self.usage_log, self.step = usage_log, step  # one JSON line per real call: step + token counts
        self.cache = json.loads(path.read_text()) if path.is_file() else {}
        self.calls = self.hits = self.tokens = self.prompt_tokens = self.completion_tokens = 0

    def key(self, system: str, prompt: str) -> str:
        blob = json.dumps([getattr(self.client, "model", ""), getattr(self.client, "extra_params", {}),
                           config.LLM_TEMPERATURE, config.LLM_SEED, system, prompt], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def count_usage(self, usage: dict) -> None:
        counts = {f: int(usage.get(f) or 0) for f in ("prompt_tokens", "completion_tokens", "total_tokens")}
        self.prompt_tokens += counts["prompt_tokens"]
        self.completion_tokens += counts["completion_tokens"]
        self.tokens += counts["total_tokens"]
        if self.usage_log:
            self.usage_log.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_log.open("a") as fh:
                fh.write(json.dumps({"step": self.step, "model": getattr(self.client, "model", ""), **counts}) + "\n")

    def generate(self, system: str, prompt: str) -> str:
        k = self.key(system, prompt)
        if k in self.cache:
            self.hits += 1
            return self.cache[k]
        from .eval_claim_check import pace
        from .llm import LLMError
        pace(getattr(self.client, "model", "?"))
        try:
            out = self.client.generate(system, prompt)
        except LLMError as e:
            if "HTTP 429" in str(e) or "HTTP 413" in str(e):
                raise QuotaSpent(str(e)[:200]) from None
            raise
        self.calls += 1
        self.count_usage(getattr(self.client, "last_usage", {}) or {})
        self.cache[k] = out
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, indent=0))
        tmp.replace(self.path)
        return out


# --- corpus access ---

def load_chunks() -> list[dict]:
    """Every chunk of corpus v1 (local Qdrant), with the payload fields the sampler needs."""
    from .store import connect
    client = connect()
    fields = ["paper", "chunk_index", "section", "text_source", "design", "title", "first_author", "text"]
    out, offset = [], None
    try:
        while True:
            points, offset = client.scroll(config.COLLECTION, limit=2048, offset=offset, with_vectors=False,
                                           with_payload=fields)
            out += [dict(p.payload) for p in points]
            if offset is None:
                break
    finally:
        client.close()
    return with_positions(out)


def papers_from(chunks: list[dict]) -> dict[str, dict]:
    papers = {}
    for c in chunks:
        papers.setdefault(c["paper"], {k: c.get(k) for k in ("title", "first_author", "design", "text_source")})
    return papers


def abstract_of(paper_id: str, chunks: list[dict]) -> str:
    """Saved abstract file, else the paper's abstract chunks in order, else its first chunk."""
    path = config.ABSTRACTS_DIR / f"{paper_id}.txt"
    if path.is_file() and path.read_text().strip():
        return path.read_text().strip()
    own = sorted((c for c in chunks if c["paper"] == paper_id), key=lambda c: c["chunk_index"])
    abstract = [c["text"] for c in own if c["section"] == "abstract"]
    return " ".join(abstract) if abstract else (own[0]["text"] if own else "")


# --- Part A ---

def make_question(llm: CachedLLM, chunk: dict) -> str | None:
    """Two calls: a question from the chunk, then plain wording. None if skipped or still pointing at the paper."""
    first = llm.generate(ASK_SYSTEM, ASK_PROMPT.format(section=chunk["section"], text=chunk["text"].strip()))
    first = first.strip().strip('"')
    if not first or first.upper().startswith("SKIP"):
        return None
    plain = llm.generate(PLAIN_SYSTEM, PLAIN_PROMPT.format(question=first)).strip().strip('"')
    plain = " ".join(plain.split())
    if not plain.endswith("?") or len(plain) > 250 or points_at_paper(plain, chunk.get("first_author")):
        return None
    return plain


def generate(chunks: list[dict], llm: CachedLLM, n: int = N_QUESTIONS, seed: int = SEED) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    papers = papers_from(chunks)
    strata = defaultdict(list)
    for c in chunks:
        strata[(c["text_source"], c["design"])].append(c)
    papers_per = Counter((p["text_source"], p["design"]) for p in papers.values())
    want = quotas(dict(papers_per), n)
    rows, stats = [], {"dropped": 0, "short_strata": {}}
    for stratum in sorted(want):
        queue, taken, used = stratum_queue(strata[stratum], rng), 0, Counter()
        for chunk in queue:
            if taken == want[stratum]:
                break
            if used[chunk["paper"]] >= PER_PAPER:
                continue
            question = make_question(llm, chunk)
            if question is None:
                stats["dropped"] += 1
                continue
            used[chunk["paper"]] += 1
            taken += 1
            rows.append({"question": question, "paper_id": chunk["paper"], "section": chunk["section"],
                         "position": chunk["position"], "text_source": chunk["text_source"],
                         "design": chunk["design"]})
        if taken < want[stratum]:
            stats["short_strata"]["/".join(stratum)] = want[stratum] - taken
    for i, r in enumerate(rows, 1):
        r["id"] = f"G{i:03d}"
    splits = split_ids([r["id"] for r in rows], n_tuning=round(len(rows) * N_TUNING / N_QUESTIONS))
    rows = [{"id": r["id"], **{k: v for k, v in r.items() if k != "id"},
             "anchor": anchor(r["paper_id"], r["section"], r["position"]), "split": splits[r["id"]]} for r in rows]
    return rows, stats


# --- Part B ---

def real_rows() -> list[dict]:
    return [{"id": f"R{i}", "question": q} for i, q in enumerate(REAL_SET, 1)]


def parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def propose_candidates(questions: list[dict], papers: dict[str, dict], abstracts: dict[str, str], llm: CachedLLM,
                       k: int = MAX_CANDIDATES) -> dict[str, list[dict]]:
    """All questions against batches of CANDIDATE_BATCH papers; per question the best k by strength (then order)."""
    qtext = "\n".join(f"{q['id']}: {q['question']}" for q in questions)
    ids = sorted(papers)
    found = defaultdict(list)
    for b in range(0, len(ids), CANDIDATE_BATCH):
        batch = ids[b:b + CANDIDATE_BATCH]
        listing = "\n".join(f"{pid} | {papers[pid]['title']} | {' '.join(abstracts.get(pid, '').split())[:ABSTRACT_CHARS]}"
                            for pid in batch)
        data = parse_json(llm.generate(CANDIDATE_SYSTEM, CANDIDATE_PROMPT.format(questions=qtext, papers=listing, k=k)))
        for q in questions:
            for item in data.get(q["id"]) or []:
                if not isinstance(item, dict) or item.get("paper_id") not in batch:
                    continue
                try:
                    strength = int(item.get("strength", 1))
                except (TypeError, ValueError):
                    strength = 1
                found[q["id"]].append({"paper_id": item["paper_id"], "strength": strength,
                                       "reason": " ".join(str(item.get("reason", "")).split())[:160]})
    out = {}
    for q in questions:
        seen, ranked = set(), []
        for item in sorted(found[q["id"]], key=lambda x: -x["strength"]):  # stable: batch order breaks ties
            if item["paper_id"] not in seen:
                seen.add(item["paper_id"])
                ranked.append(item)
        out[q["id"]] = ranked[:k]
    return out


def write_review(real: list[dict], candidates: dict, papers: dict, spot: list[dict]) -> str:
    lines = ["# Gold review (retrieval eval, corpus v1)", "",
             "Tick `[x]` every paper that would help answer the question (leave unticked otherwise). A question with no",
             "ticks counts as `no_gold` (a corpus gap). Then fill the spot check, save, and reply \"continue\".", ""]
    for q in real:
        lines += [f"## {q['id']}: {q['question']}", ""]
        cands = candidates.get(q["id"], [])
        lines += [f"- [ ] {c['paper_id']} — {papers[c['paper_id']]['title']} — {c['reason']}" for c in cands] \
            or ["(no candidates proposed)"]
        lines.append("")
    lines += ["## Spot check (generated questions)", "",
              "Is each question a fair, plain-language question that its source paper answers? Replace `ok / bad:`",
              "with `ok`, or `bad: <why>`.", ""]
    for g in spot:
        lines += [f"- {g['id']}: {g['question']}", f"  - source: {g['paper_id']} — {papers[g['paper_id']]['title']}",
                  "  - verdict: ok / bad:"]
    return "\n".join(lines) + "\n"


TICK = re.compile(r"^- \[([ xX])\] ([a-z][a-z0-9]*_\d{4}[a-z]?) — ")
HEADING = re.compile(r"^## (R\d+):")
VERDICT_Q = re.compile(r"^- (G\d{3}):")
VERDICT = re.compile(r"^\s+- verdict:\s*(.*)$")


def parse_review(text: str) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """Ticked papers per real question, and the spot check: {G id: {"verdict": ok|bad|unfilled, "note": ...}}."""
    gold, spot, current, current_g = {}, {}, None, None
    for line in text.splitlines():
        if m := HEADING.match(line):
            current, current_g = m.group(1), None
            gold[current] = []
        elif line.startswith("## "):
            current = None
        elif current and (m := TICK.match(line)):
            if m.group(1).lower() == "x":
                gold[current].append(m.group(2))
        elif m := VERDICT_Q.match(line):
            current_g = m.group(1)
        elif current_g and (m := VERDICT.match(line)):
            value = m.group(1).strip()
            if value.lower().startswith("ok") and "bad" not in value.lower():
                spot[current_g] = {"verdict": "ok", "note": value[2:].strip(" :-")}
            elif value.lower().startswith("bad") and value.lower() != "ok / bad:":
                spot[current_g] = {"verdict": "bad", "note": value[3:].strip(" :-")}
            else:
                spot[current_g] = {"verdict": "unfilled", "note": ""}
            current_g = None
    return gold, spot


def mark_replaced(spot: dict[str, dict], replaced: set[str]) -> dict[str, dict]:
    """Spot-check items whose question was replaced under B13 keep their verdict, flagged "replaced"."""
    return {gid: {**v, "replaced": gid in replaced} for gid, v in spot.items()}


def replaced_ids() -> set[str]:
    if not REPLACEMENTS.is_file():
        return set()
    return {item["id"] for item in json.loads(REPLACEMENTS.read_text())["replaced"]}


def apply_review(real: list[dict], gold: dict[str, list[str]]) -> list[dict]:
    out = []
    for q in real:
        papers = gold.get(q["id"], [])
        out.append({"id": q["id"], "question": q["question"], "gold": papers, "no_gold": not papers, "split": "real"})
    return out


# --- files ---

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the retrieval-eval question sets.")
    ap.add_argument("step", choices=["generate", "review", "apply-review"])
    args = ap.parse_args(argv)
    if args.step == "apply-review":
        gold, spot = parse_review(GOLD_REVIEW.read_text())
        spot = mark_replaced(spot, replaced_ids())
        rows = apply_review(read_jsonl(REAL_QUESTIONS), gold)
        write_jsonl(REAL_QUESTIONS, rows)
        counts = Counter(v["verdict"] for v in spot.values())
        SPOT_CHECK.write_text(json.dumps({"ok": counts["ok"], "bad": counts["bad"], "unfilled": counts["unfilled"],
                                          "items": spot}, indent=2) + "\n")
        print(f"gold: {sum(len(r['gold']) for r in rows)} papers over {sum(not r['no_gold'] for r in rows)} questions; "
              f"no_gold: {', '.join(r['id'] for r in rows if r['no_gold']) or '-'}; spot check: {dict(counts)}")
        return
    chunks = load_chunks()
    llm = CachedLLM()
    try:
        if args.step == "generate":
            rows, stats = generate(chunks, llm)
            if len(rows) < N_QUESTIONS:
                print(f"only {len(rows)} questions; short strata: {stats['short_strata']}", file=sys.stderr)
            write_jsonl(QUESTIONS, rows)
            print(f"{len(rows)} questions ({Counter(r['split'] for r in rows)}), dropped {stats['dropped']}; "
                  f"LLM calls {llm.calls}, cache hits {llm.hits}, tokens {llm.tokens}")
        else:
            papers = papers_from(chunks)
            abstracts = {pid: abstract_of(pid, chunks) for pid in papers}
            real = real_rows()
            candidates = propose_candidates(real, papers, abstracts, llm)
            if not REAL_QUESTIONS.is_file() or not any(r.get("gold") for r in read_jsonl(REAL_QUESTIONS)):
                write_jsonl(REAL_QUESTIONS, real)
            generated = read_jsonl(QUESTIONS)
            spot = random.Random(SEED).sample(generated, min(SPOT_CHECK_N, len(generated)))
            GOLD_REVIEW.write_text(write_review(real, candidates, papers, spot))
            print(f"gold_review.md: {sum(map(len, candidates.values()))} candidates for {len(real)} questions; "
                  f"LLM calls {llm.calls}, cache hits {llm.hits}, tokens {llm.tokens}")
    except QuotaSpent as e:
        print(f"Stopped: LLM quota or rate limit ({e}). Progress is cached; run the same command again later.",
              file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
