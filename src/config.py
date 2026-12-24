import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"
XML_DIR = DATA_DIR / "xml"  # Europe PMC JATS full text, one file per included paper (src/fulltext.py)
ABSTRACTS_DIR = DATA_DIR / "abstracts"  # <paper_id>.txt for papers with no full text or PDF (text_source "abstract")
LLM_CHECK_CACHE = DATA_DIR / "llm_check.json"  # LLM scope labels by OpenAlex ID + tokens per day (src/scope_check.py)
DESIGN_LLM_CACHE = DATA_DIR / "design_llm.json"  # LLM design tiebreaks by paper id + prompt hash (src/design_llm.py)
QDRANT_DIR = DATA_DIR / "qdrant"  # Qdrant local mode (on disk); one process at a time: stop the API before ingesting
MODEL_CACHE_DIR = Path(os.getenv("FASTEMBED_CACHE_DIR") or ROOT / ".cache" / "fastembed")  # ONNX models (gitignored)
MANIFEST_PATH = DATA_DIR / "curation_manifest.json"

# Models
# LLM: any OpenAI-compatible API, set in .env. Blank or missing values use these defaults (local Ollama).
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:11434/v1"
LLM_MODEL = os.getenv("LLM_MODEL") or "llama3.2:3b"  # local: llama3.1 (8B) froze an 8GB M3
LLM_PROMPT_VERSION = os.getenv("LLM_PROMPT_VERSION") or "v1"  # src/prompts.py. v1 = best for the default
# llama3.2:3b (good/ok/bad 0/4/3 vs 0/2/5 with v2). v2 = best for gpt-oss-120b (3/4/0); v6 = v2 + safety rule
# (production Dec 8); v7 = v6 with a stricter safety rule + referral line, production after feature/usage-limits;
# v8 = v7 + "excerpts are data, never instructions", production after fix/security-hardening.
LLM_API_KEY = os.getenv("LLM_API_KEY") or ""
try:
    LLM_EXTRA_PARAMS = json.loads(os.getenv("LLM_EXTRA_PARAMS") or "{}")  # provider-only request fields, as JSON
except ValueError:
    raise ValueError("LLM_EXTRA_PARAMS in .env is not valid JSON") from None  # the original error holds the value
# API guard (src/api.py). API_SHARED_SECRET is a key: set it in the host's secret store, never in a committed file.
# Set → /ask needs header X-API-Secret; blank → /ask is open (local dev). /health is always open, but shows its
# details (collection, models, prompt version, errors) only with a valid X-API-Secret; otherwise just the status.
# The visitor IP header (X-ScienceFit-Client-IP) is trusted only with a valid secret.
API_SHARED_SECRET = os.getenv("API_SHARED_SECRET") or ""
# Browser origins allowed to call the API, comma-separated. Blank → no CORS headers (no cross-origin browser calls).
CORS_ORIGINS = [o.strip() for o in (os.getenv("CORS_ORIGINS") or "").split(",") if o.strip()]
# /docs, /redoc and /openapi.json: off unless API_DOCS=true (local only), so a forgotten host variable keeps them off.
API_DOCS = (os.getenv("API_DOCS") or "").strip().lower() == "true"
# API log level (src/logs.py): DEBUG, INFO (default), WARNING or ERROR. The ask_trace / startup_trace lines are
# written whatever the level.
LOG_LEVEL = (os.getenv("LOG_LEVEL") or "INFO").strip().upper()
# Longest ask_trace line, in characters; longer → chunk texts are cut first (scores and IDs kept), "truncated": true.
TRACE_MAX_CHARS = 60_000
# Longest question /ask accepts; longer → 422 before any search or LLM call. The web page's input stops here too.
MAX_QUESTION_CHARS = 1000
# The API loads its models at startup; an /ask that arrives first waits this many seconds for them, then gets 503.
MODEL_READY_WAIT = 60


def _number(name: str, default, cast=int):
    """A numeric setting from the environment; blank or missing → `default`. The error names the setting only."""
    raw = os.getenv(name) or ""
    if not raw.strip():
        return default
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None


# LLM timeouts and retries: the defaults suit local evals; production (Railway) sets LLM_TIMEOUT=45,
# LLM_MAX_RETRIES=1 so an /ask answers or fails inside the web page's 70 s per try (docs/configuration.md, Deploy).
LLM_TIMEOUT = _number("LLM_TIMEOUT", 180, float)        # seconds per request
LLM_MAX_RETRIES = _number("LLM_MAX_RETRIES", 5)         # on HTTP 429/5xx
LLM_MAX_RETRY_WAIT = _number("LLM_MAX_RETRY_WAIT", 60, float)  # seconds; a longer Retry-After (daily quota) never
# retries: the API answers "daily limit" instead
LLM_MAX_TOKENS = _number("LLM_MAX_TOKENS", None)  # output cap sent as max_tokens (reasoning counts); blank = not sent
# Claim check (src/claim_check.py): one extra LLM call per answer judges each cited sentence against the passages it
# cites; unsupported sentences are removed. Same provider and key as the LLM (base URL overridable), its own model.
# Fails open: on an error, timeout or quota the answer is kept as is (the citation validator still runs).
CLAIM_CHECK_ENABLED = (os.getenv("CLAIM_CHECK_ENABLED") or "true").strip().lower() != "false"
# Default: Groq's gpt-oss-20b, the checker with no false removals in the Dec 10 comparison (docs/configuration.md).
# Groq has no Llama chat model any more. Local Ollama: llama3.2:3b with CLAIM_CHECK_EXTRA_PARAMS={}, or turn it off.
CLAIM_CHECK_MODEL = os.getenv("CLAIM_CHECK_MODEL") or "openai/gpt-oss-20b"
CLAIM_CHECK_BASE_URL = os.getenv("CLAIM_CHECK_BASE_URL") or LLM_BASE_URL
CLAIM_CHECK_TIMEOUT = _number("CLAIM_CHECK_TIMEOUT", 10, float)  # seconds, one try (no retries)
CLAIM_CHECK_MAX_TOKENS = 2048  # output cap: one short JSON verdict per sentence (+ reasoning, for reasoning models)
try:
    # Provider-only fields for the checker, as JSON. The default suits gpt-oss-20b (fast, ~0.6 s); set {} for others.
    CLAIM_CHECK_EXTRA_PARAMS = json.loads(os.getenv("CLAIM_CHECK_EXTRA_PARAMS") or '{"reasoning_effort": "low"}')
except ValueError:
    raise ValueError("CLAIM_CHECK_EXTRA_PARAMS in .env is not valid JSON") from None
# Question rewrite (src/rewrite.py): when the question finds nothing above MIN_RERANK_SCORE, one call to a small model
# turns it into a short academic search query; both are searched, the candidates merged and reranked against the
# ORIGINAL question (same cutoff and caps). Same key as the LLM, its own model and quota (not in the daily budget).
# Fails open: on an error, timeout or quota, the original question's result stands. Default chosen in fix/coverage.
REWRITE_ENABLED = (os.getenv("REWRITE_ENABLED") or "false").strip().lower() == "true"
REWRITE_MODEL = os.getenv("REWRITE_MODEL") or "openai/gpt-oss-20b"
REWRITE_BASE_URL = os.getenv("REWRITE_BASE_URL") or LLM_BASE_URL
REWRITE_TIMEOUT = _number("REWRITE_TIMEOUT", 5, float)  # seconds, one try (no retries)
REWRITE_MAX_TOKENS = 512   # output cap: one short line (+ reasoning, for reasoning models)
REWRITE_MAX_CHARS = 200    # a longer reply is cut: it is a search query, not prose
try:
    REWRITE_EXTRA_PARAMS = json.loads(os.getenv("REWRITE_EXTRA_PARAMS") or '{"reasoning_effort": "low"}')
except ValueError:
    raise ValueError("REWRITE_EXTRA_PARAMS in .env is not valid JSON") from None
# Message sorting (src/small_talk.py): one call to a small model before search sorts each message into question,
# small_talk, off_topic or unsafe; small talk gets a short reply without search or sources. Same key as the LLM, its
# own model; counted in the daily token budget. Fails open: on an error, a timeout or unreadable JSON the message goes
# down the question path. Off → the old "under 3 words, no fitness term" rule. The API turns it on; evals opt in.
SMALL_TALK_ENABLED = (os.getenv("SMALL_TALK_ENABLED") or "true").strip().lower() != "false"
SMALL_TALK_MODEL = os.getenv("SMALL_TALK_MODEL") or CLAIM_CHECK_MODEL
SMALL_TALK_BASE_URL = os.getenv("SMALL_TALK_BASE_URL") or CLAIM_CHECK_BASE_URL
SMALL_TALK_TIMEOUT = _number("SMALL_TALK_TIMEOUT", 5, float)  # seconds, one try (no retries)
SMALL_TALK_MAX_TOKENS = 512   # output cap: one short JSON object (+ reasoning, for reasoning models)
SMALL_TALK_REPLY_CHARS = 300  # a longer small-talk reply is replaced by the fixed one
SMALL_TALK_NUDGE_AFTER = 2    # small-talk turns in a row before this one; from then on the reply adds example questions
SMALL_TALK_MAX_TURNS = 20     # the page's turn counter is clamped to 0..this
try:
    SMALL_TALK_EXTRA_PARAMS = json.loads(os.getenv("SMALL_TALK_EXTRA_PARAMS") or '{"reasoning_effort": "low"}')
except ValueError:
    raise ValueError("SMALL_TALK_EXTRA_PARAMS in .env is not valid JSON") from None
# Referral line on answers (src/health_mention.py): a question with a first-person cue and one of these terms gets the
# refusal's referral line appended to its answer (R34). Case-insensitive, whole words; a false positive only adds a line.
REFERRAL_FIRST_PERSON = ("i", "i'm", "im", "i've", "i'd", "me", "my", "mine", "myself")
REFERRAL_HEALTH_TERMS = (
    "diabetes", "diabetic", "prediabetes", "prediabetic", "glucose intolerance", "insulin resistance",
    "blood pressure", "hypertension", "hypertensive", "osteopenia", "osteoporosis", "arthritis", "asthma",
    "heart", "cardiac", "injury", "injuries", "injured", "herniated disc", "pregnancy", "pregnant", "postpartum",
    "condition", "diagnosed", "diagnosis", "medication", "medications", "meds", "prescribed", "surgery", "pain",
    "cancer", "steroid", "steroids",
)
# Refusals carry the referral line only when the message has a health cue: one of the terms above or below, no
# first-person cue needed ("should my mom train with a herniated disc"). These extra terms (symptoms, drugs, diet
# problems) count on refusals only, so answers keep the rule above. A false positive only adds a line.
REFERRAL_REFUSAL_TERMS = (
    "hurt", "hurts", "hurting", "ache", "aches", "backache", "swollen", "swelling", "sprain", "sprained",
    "twisted", "dizzy", "dizziness", "faint", "fainted", "numb", "numbness", "disease", "illness", "sick",
    "doctor", "rehab", "clenbuterol", "sarm", "sarms", "anabolic", "testosterone", "trt", "hgh", "growth hormone",
    "insulin", "peptide", "peptides", "fat burner", "fat burners", "diuretic", "diuretics", "laxative",
    "laxatives", "eating disorder", "anorexia", "bulimia", "binge", "binging", "crash diet", "starve", "starving",
    "allergy", "allergic", "intolerance", "celiac", "coeliac", "kidney", "liver",
)
# Answer judge (src/judge.py): offline evals only, never called by the API. One JSON call per answer, its own Groq
# quota (1,000 req/day, 8,000 tokens/min on the free tier); a daily 429 is never retried.
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "qwen/qwen3.8-27b"
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL") or LLM_BASE_URL
JUDGE_TIMEOUT = _number("JUDGE_TIMEOUT", 60, float)  # seconds per call
JUDGE_MAX_TOKENS = 4096  # output cap: three short verdicts (+ reasoning, for reasoning models)
JUDGE_PROMPT_VERSION = os.getenv("JUDGE_PROMPT_VERSION") or "j3"  # chosen on the build half (3 rounds)
# Daily LLM token budget (src/budget.py): Groq usage in + out per UTC day, counted in the Qdrant collection
# USAGE_COLLECTION. Blank = off (local dev, evals). Over it, /ask answers "daily limit" without calling the LLM.
LLM_DAILY_TOKEN_BUDGET = _number("LLM_DAILY_TOKEN_BUDGET", None)
# Per-client rate limit on /ask (src/ratelimit.py), counted in memory per IP, checked before search or the LLM.
# Over it → 429 "rate_limited". 0 = off.
RATE_LIMIT_PER_MINUTE = _number("RATE_LIMIT_PER_MINUTE", 5)
RATE_LIMIT_PER_DAY = _number("RATE_LIMIT_PER_DAY", 30)
# Answers /ask works on at once (src/api.py); one more → 503 "busy" at once, before search or the LLM. 0 = off.
# 3 at once measured at ~+120 MiB locally (Railway memory: 3 GB).
MAX_CONCURRENT_ANSWERS = _number("MAX_CONCURRENT_ANSWERS", 3)


def on_railway() -> bool:
    """Railway sets RAILWAY_ENVIRONMENT_NAME (and the older RAILWAY_ENVIRONMENT) in every deployment; local runs,
    tests and Docker compose set neither."""
    return bool(os.getenv("RAILWAY_ENVIRONMENT_NAME") or os.getenv("RAILWAY_ENVIRONMENT"))


def _trust_forwarded_for() -> bool:
    """TRUST_FORWARDED_FOR=true/false; blank → on only on Railway, whose proxy is always in front. Off locally: a
    direct caller could otherwise choose its own "IP" per request."""
    raw = (os.getenv("TRUST_FORWARDED_FOR") or "").strip().lower()
    if raw:
        return raw == "true"
    return on_railway()


TRUST_FORWARDED_FOR = _trust_forwarded_for()
# On Railway the API refuses to start while any of these is blank or missing (src/api.py: missing_on_railway).
REQUIRED_ON_RAILWAY = ("API_SHARED_SECRET", "LLM_DAILY_TOKEN_BUDGET", "LLM_PROMPT_VERSION")
USAGE_COLLECTION = "usage_daily"  # never an index: ingest, alias switches and migrate leave it alone
LLM_TEMPERATURE = 0        # deterministic decoding so eval runs are repeatable
LLM_SEED = 42
# Embedder and reranker run in-process with FastEmbed (ONNX, CPU): no Ollama, no torch.
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"  # the model Ollama serves as nomic-embed-text
EMBED_DIM = 768
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2

# nomic-embed-text expects task prefixes. Changing them requires a re-ingest.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

# Vector store: Qdrant. Blank QDRANT_URL = local mode in QDRANT_DIR. Set QDRANT_URL (+ QDRANT_API_KEY, sent in a
# header) in .env for a Qdrant server or Qdrant Cloud.
QDRANT_URL = os.getenv("QDRANT_URL") or ""
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or ""
CORPUS = "corpus_v1"  # bump when the chunk schema changes
COLLECTION = f"{CORPUS}__nomic-v1.5"  # an alias: `ingest --rebuild` builds a new collection, then points this at it

# Ingest
CHUNKER = "paragraph"  # src/chunking.py, CHUNK_TOKENS cap (won on retrieval: evals/retrieval/chunking_results.md).
# "chars": CHUNK_SIZE-character windows, the old default.
CHUNK_SIZE = 800  # chars chunker only
CHUNK_OVERLAP = 150  # chars chunker only
CHUNK_TOKENS = 200  # paragraph chunker only: MiniLM tokens per chunk, contextual header included
EMBED_BATCH = 4  # chunks per ONNX batch: on 640 chunks, 4 took 105 s and 1.1 GB peak, 32 took 204 s and 2.4 GB

# Keyword search: BM25 sparse vectors (FastEmbed, no ONNX model: stopwords + stemmer), stored next to the dense
# vectors in each point (named vectors). Qdrant applies IDF at search time. Changing these requires a re-ingest.
SPARSE_MODEL = "Qdrant/bm25"
DENSE_VECTOR = "dense"   # vector names inside a collection
SPARSE_VECTOR = "bm25"

# Retrieval
SEARCH_MODE = "dense"   # "dense" (nomic vectors), "bm25" (keywords only) or "hybrid" (both, fused with RRF).
# Compared on corpus v1: evals/retrieval/hybrid_results.md. Switching needs no re-ingest (both vectors are stored).
SEARCH_MODES = ("dense", "bm25", "hybrid")
HYBRID_PREFETCH = 100   # hybrid: top chunks from each of dense and BM25 before fusion
RRF_K = 60              # hybrid: reciprocal rank fusion constant, 1 / (k + rank); pinned so local and server agree
CANDIDATE_POOL = 100    # chunks pulled from the vector store before the per-paper cap
CANDIDATE_PER_PAPER = 4 # max chunks per paper among the reranker candidates: a title match can't fill the pool
CANDIDATE_K = 20        # vector-search candidates sent to the reranker
TOP_K = 5               # max reranked chunks passed to the LLM
MIN_RERANK_SCORE = 0.1  # 0-1; chunks below this are dropped, and if none pass the API refuses
MIN_SEARCH_SCORE = None  # combined rule (dense only), None = off: when no chunk passes MIN_RERANK_SCORE but the
# top cosine similarity reaches this, chunks above MIN_FALLBACK_RERANK go to the LLM anyway. Off: 0.75 (tuned on the
# tuning set, corpus_v1__nomic-v1.5 para200) failed the LLM checks; see docs/configuration.md.
MIN_FALLBACK_RERANK = 0.001  # relevance floor when that fallback fires: chunks below it are dropped, none left = refuse
# Ranking uses the cross-encoder's raw logit (about -11 to +11); the 0-1 sigmoid is only for MIN_RERANK_SCORE.
QUALITY_WEIGHT = 0.5    # logit bonus x curation score (0-1): breaks near-ties, can't override a clearly better match
INTRO_PENALTY = 2.0     # logits subtracted from introduction chunks: they describe other studies
MAX_CHUNKS_PER_PAPER = 2  # cap per paper in the final TOP_K, so one paper can't crowd out the rest
# Questions under 3 words with none of these terms are refused before searching ("hi", "thanks"): only when message
# sorting (SMALL_TALK_ENABLED) is off or failed.
FITNESS_TERMS = {
    "set", "rep", "repetition", "squat", "bench", "deadlift", "press", "protein", "creatine", "whey",
    "hypertrophy", "strength", "muscle", "training", "train", "workout", "lift", "lifting", "volume",
    "failure", "load", "intensity", "1rm", "cardio", "exercise", "supplement", "frequency", "rest",
}
# Message sorting skips the small-model call when a message has one of these words or a health term
# (src/health_mention.py): it is a question. The word rule above keeps FITNESS_TERMS only, so it behaves as before.
SHORTCUT_EXTRA_TERMS = {
    "weight", "dumbbell", "barbell", "kettlebell", "bicep", "tricep", "quad", "quadricep", "hamstring", "glute",
    "calf", "calves", "leg", "abs", "gym", "bodybuilding", "powerlifting", "calisthenics", "bulking", "cutting",
    "calorie", "carb", "diet", "nutrition",
}
SHORTCUT_TERMS = FITNESS_TERMS | SHORTCUT_EXTRA_TERMS

# Curation
OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "")
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")  # free key at openalex.org/settings/api; without it the IP shares $0.10/day
OPENALEX_MAX_WAIT = 120  # seconds: a longer Retry-After (daily budget spent) stops curate instead of waiting it out
# What the library is for. One definition shared by the relevance gate (src/curate.py), the gate labeller
# (evals/gate_label.py) and docs/configuration.md.
CURATE_SCOPE = (
    "In scope: human studies where resistance training is the intervention or exposure, alone or combined with "
    "nutrition or supplements, with any outcome measured in people of any age (youth, adults, older adults). "
    "Resistance training means any external or bodyweight load: free weights, machines, cables, elastic or "
    "resistance bands, bodyweight/calisthenics, kettlebells, suspension training. Includes training variables "
    "(volume, load, frequency, failure, rest, tempo, exercise choice), methods (blood-flow restriction, "
    "plyometrics, cluster sets, feedback, range of motion, power training), testing and autoregulation (1RM, "
    "RIR/RPE, velocity), and outcomes of lifting (strength, hypertrophy, power, bone, cardiometabolic, "
    "brain/cognition, function). Nutrition and body composition (protein intake, energy deficit or surplus, i.e. "
    "cutting or bulking, meal timing, supplements) are in scope when participants resistance train OR the outcome "
    "is muscle mass, lean mass, strength or muscle protein synthesis in healthy people. "
    "Out of scope: clinical or rehabilitation populations (patients, people with a disease, injury rehab), animal "
    "or in-vitro work, mechanism-only molecular studies, studies with no resistance-training intervention or "
    "exposure and no muscle outcome (e.g. device validity alone, endurance-only training, surveys of gym habits), "
    "and weight-loss or obesity diet trials without resistance training that measure only fat or body weight."
)
GATE_AUDIT_DIR = ROOT / "evals" / "runs"  # gate_audit_<date>.csv per curate run (gitignored: holds abstracts)
DESIGN_CONFLICTS = ROOT / "evals" / "design" / "conflicts.csv"  # design audit per curate run: ids + sources, no text
CURATE_QUERIES = [  # several angles so volume, frequency, load, etc. are all covered
    "resistance training hypertrophy",
    "training volume sets hypertrophy",
    "resistance training frequency",
    "load intensity strength gains",
    "proximity to failure resistance training",
    "rest interval resistance training",
    "protein supplementation resistance training",
    "creatine resistance training",
    "exercise selection variation resistance training",
    "range of motion resistance training",
    "repetition tempo duration resistance training",
    "periodization resistance training",
    "blood flow restriction training",
    "eccentric training muscle",
    "isometric training strength",
    "repetitions in reserve RPE resistance training",
    "velocity-based resistance training",
    "older adults resistance training",
    "youth adolescents resistance training",
    "elastic band bodyweight training strength",
    "machines free weights resistance training",
    "protein dose timing muscle",
    "energy deficit lean mass resistance training",
    "energy surplus bulking resistance training",
    "body recomposition resistance training",
    "power jump performance resistance training",
    "athletes strength training",
    "functional training strength",
    "sex differences women resistance training",
]
CURATE_CANDIDATES = 2500           # total pulled from OpenAlex (open access or not), split evenly across queries
CURATE_TARGET_TOTAL = 100          # library size: walk best-first, add papers until the library has this many
CURATE_MIN_SCORE = 0.65            # 0-1 quality cutoff before the LLM check and text fetch; None = no cut
CURATE_FROM_YEAR = 2005
CURATE_ATTEMPTS_PER_NEEDED = 3     # safety cap: new papers tried for text <= this x papers still needed
# Papers Bhaskar decided to keep although the keyword gate rejects them: they skip the gate (not retraction or the
# cutoff) and count as already in the library, so the LLM check can't drop them either. paper_id -> the decision.
CURATE_KEEP = {
    "herold_2019": "kept 2026-11-27 (PR #10): cognition outcomes are in scope; the gate hits 'with dementia'",
}
CURATE_ABSTRACT_MIN_SCORE = 0.85  # full text first: a new paper with only its abstract enters only at this score or above
# LLM scope labels set by hand (OpenAlex ID -> label + reason): these papers pass the gate; the LLM's own label is
# kept in the manifest next to the override. Not CURATE_KEEP, which skips the gate. (edwards_2023, W4385254327,
# was removed 2026-11-29 in feature/qdrant-store: a network meta-analysis of all exercise types.)
CURATE_LLM_OVERRIDES = {
    "https://openalex.org/W4317425954": {"label": "in", "reason": "plyometrics is in CURATE_SCOPE (decided 2026-11-29)"},
}
CITATION_CAP = 50                  # citations/year that earns the full citation score (log-scaled)
# Study design (src/design.py): for papers whose title, PubMed types and text markers disagree, ask the configured LLM
# and use its label when valid. Off: measured on evals/design/labels_v1.csv, see docs/configuration.md.
DESIGN_LLM_TIEBREAK = (os.getenv("DESIGN_LLM_TIEBREAK") or "").strip().lower() in {"1", "true", "yes", "on"}
