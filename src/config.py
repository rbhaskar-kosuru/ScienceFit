import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"
XML_DIR = DATA_DIR / "xml"  # Europe PMC JATS full text, one file per included paper (src/fulltext.py)
CHROMA_DIR = DATA_DIR / "chroma"
MANIFEST_PATH = DATA_DIR / "curation_manifest.json"

# Models
# LLM: any OpenAI-compatible API, set in .env. Blank or missing values use these defaults (local Ollama).
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:11434/v1"
LLM_MODEL = os.getenv("LLM_MODEL") or "llama3.2:3b"  # local: llama3.1 (8B) froze an 8GB M3
LLM_PROMPT_VERSION = os.getenv("LLM_PROMPT_VERSION") or "v1"  # src/prompts.py. v1 = best for the default
# llama3.2:3b (good/ok/bad 0/4/3 vs 0/2/5 with v2). v2 = best for gpt-oss-120b (3/4/0): set it in .env.
LLM_API_KEY = os.getenv("LLM_API_KEY") or ""
try:
    LLM_EXTRA_PARAMS = json.loads(os.getenv("LLM_EXTRA_PARAMS") or "{}")  # provider-only request fields, as JSON
except ValueError:
    raise ValueError("LLM_EXTRA_PARAMS in .env is not valid JSON") from None  # the original error holds the value
LLM_TIMEOUT = 180          # seconds per request
LLM_MAX_RETRIES = 5        # on HTTP 429/5xx
LLM_MAX_RETRY_WAIT = 60    # seconds; a longer Retry-After (e.g. daily quota used up) fails straight away
LLM_TEMPERATURE = 0        # deterministic decoding so eval runs are repeatable
LLM_SEED = 42
EMBED_MODEL = "nomic-embed-text"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# nomic-embed-text expects task prefixes. Changing them requires a re-ingest.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

# Ingest
COLLECTION = "sciencefit_v5"  # bump when the chunk schema or embedding scheme changes
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
EMBED_BATCH = 32

# Retrieval
CANDIDATE_POOL = 100    # chunks pulled from Chroma before the per-paper cap
CANDIDATE_PER_PAPER = 4 # max chunks per paper among the reranker candidates: a title match can't fill the pool
CANDIDATE_K = 20        # vector-search candidates sent to the reranker
TOP_K = 5               # max reranked chunks passed to the LLM
MIN_RERANK_SCORE = 0.1  # 0-1; chunks below this are dropped, and if none pass the API refuses
# Ranking uses the cross-encoder's raw logit (about -11 to +11); the 0-1 sigmoid is only for MIN_RERANK_SCORE.
QUALITY_WEIGHT = 0.5    # logit bonus x curation score (0-1): breaks near-ties, can't override a clearly better match
INTRO_PENALTY = 2.0     # logits subtracted from introduction chunks: they describe other studies
MAX_CHUNKS_PER_PAPER = 2  # cap per paper in the final TOP_K, so one paper can't crowd out the rest
# Questions under 3 words with none of these terms are refused before searching ("hi", "thanks").
FITNESS_TERMS = {
    "set", "rep", "repetition", "squat", "bench", "deadlift", "press", "protein", "creatine", "whey",
    "hypertrophy", "strength", "muscle", "training", "train", "workout", "lift", "lifting", "volume",
    "failure", "load", "intensity", "1rm", "cardio", "exercise", "supplement", "frequency", "rest",
}

# Curation
OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "")
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")  # free key at openalex.org/settings/api; without it the IP shares $0.10/day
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
CURATE_QUERIES = [  # several angles so volume, frequency, load, etc. are all covered
    "resistance training hypertrophy",
    "training volume sets hypertrophy",
    "resistance training frequency",
    "load intensity strength gains",
    "proximity to failure resistance training",
    "rest interval resistance training",
    "protein supplementation resistance training",
    "creatine resistance training",
]
CURATE_CANDIDATES = 1000           # total pulled from OpenAlex, split evenly across queries
CURATE_TARGET_PDFS = 20            # new PDFs downloaded per run, best first; not a cap on the library
CURATE_MIN_SCORE = 0.65            # 0-1 quality cutoff before download; None = no cut
CURATE_FROM_YEAR = 2005
CURATE_MAX_DOWNLOAD_ATTEMPTS = 100 # safety cap on papers tried
CITATION_CAP = 50                  # citations/year that earns the full citation score (log-scaled)
