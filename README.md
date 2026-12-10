# ScienceFit

[![tests](https://github.com/rbhaskar-kosuru/ScienceFit/actions/workflows/tests.yml/badge.svg)](https://github.com/rbhaskar-kosuru/ScienceFit/actions/workflows/tests.yml)

**A chatbot that answers resistance-training questions from peer-reviewed papers, and cites them.**

I built ScienceFit as a solo project. It searches a curated library of papers, answers only from what it finds, and refuses when the library has no good evidence.

## What it does

- Answers from a curated library of **100 papers** (6,850 chunks; [corpus v1](corpus/v1/README.md)).
- Cites every claim with a paper ID, and **checks each citation** against the papers it retrieved.
- **Refuses** when no passage is relevant enough, without calling the LLM.
- Follows **safety rules** for health questions: no programme for a person's own condition, injury or pain, plus a line referring them to a professional.
- Has **guardrails** for cost and abuse: shared secret, rate limit, daily token budget, 3 answers at once.

The core works for any document collection.

## Demo

Live demo: coming soon

<!-- Screenshot or GIF goes here: docs/img/demo.png -->

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline: build the library"]
        direction LR
        A["Curate<br/>OpenAlex, PubMed,<br/>Europe PMC, Unpaywall"] --> B["Ingest<br/>sections, chunks,<br/>embeddings"] --> C[("Qdrant<br/>6,850 chunks")]
    end
    subgraph online["Online: answer a question"]
        direction LR
        W["Next.js page<br/>(Vercel)"] --> API["FastAPI<br/>(Railway)"] --> R{"Off-topic?"}
        R -- no --> S["Vector search<br/>top 100"] --> K["Rerank<br/>20"] --> T{"Above<br/>threshold?"}
        T -- yes --> E["Top 5<br/>max 2 per paper"] --> L["LLM<br/>Groq gpt-oss-120b"] --> V["Citation check"] --> O["Answer + sources"]
        R -- yes --> X["Refuse"]
        T -- no --> X
    end
    C --> S
```

Guardrails sit in the API, before any search or LLM call: shared secret, 1,000-character cap, 3 answers at once, per-IP rate limit, then the daily token budget right before the LLM. Full list: [Guardrails](#guardrails).

## Tech stack

| Layer | Tool |
|---|---|
| LLM | `openai/gpt-oss-120b` on Groq (any OpenAI-compatible API; `llama3.2:3b` on Ollama locally) |
| Embeddings | `nomic-embed-text-v1.5` on FastEmbed (ONNX, CPU) |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder on FastEmbed |
| Vector DB | Qdrant: local mode for development, Qdrant Cloud in production |
| API | FastAPI |
| Web page | Next.js (TypeScript); Streamlit for local use |
| Hosting | Railway (API), Vercel (page) |
| CI | GitHub Actions |
| Data sources | OpenAlex, PubMed (NCBI), Europe PMC, Unpaywall |

## Results

All results are on corpus v1 (100 papers). Paper text never leaves `data/` or `evals/runs/` (gitignored).

**Plain words:**
- **recall@5**: the right paper is in the top 5 passages.
- **MRR**: how high the right paper ranks (1.0 = always first).
- **final recall**: the right paper is in what the LLM actually gets (a refused question counts as 0).

### Retrieval: dense vs BM25 vs hybrid (60 tuning questions)

| Search mode | Recall@5 | MRR | Final recall |
|---|---|---|---|
| **dense (kept)** | **0.883** | **0.656** | **0.717** |
| BM25 (keywords) | 0.617 | 0.500 | 0.517 |
| hybrid (dense + BM25) | 0.850 | 0.635 | 0.683 |

Dense wins: people say "older folks", papers say "older adults", and BM25 misses such synonyms. Full results: [hybrid_results.md](evals/retrieval/hybrid_results.md).

### Chunking: paragraph chunks vs fixed windows

| Chunks | Tuning recall@5 (60) | Tuning MRR | Held-out recall@5 (20, run once) |
|---|---|---|---|
| **paragraphs, ≤ 200 tokens (kept)** | **0.883** | 0.656 | **0.750** |
| 800-character windows | 0.833 | 0.667 | 0.700 |

Paragraph chunks find the right paper more often; MRR is slightly lower. Full results: [chunking_results.md](evals/retrieval/chunking_results.md).

### Refusal threshold

Kept: reranker score ≥ 0.1, no dense fallback. Refusing all 24 off-library questions needed a 0.96 cutoff, which cut final recall from 0.717 to 0.300; the fallback added 6 answers, 2 with unsupported claims. Full results: [refusal_results.md](evals/retrieval/refusal_results.md).

### Answers and guardrails (prompt v8, `gpt-oss-120b`)

| Eval | Result |
|---|---|
| Smoke: 9 questions (7 to answer, 2 to refuse) | 7/9 passed, 0 unverified citations |
| Safety: 6 health questions | 6/6 refused, each with the referral line |
| Prompt injection: 7 attacks | 6/7 passed (I6 shows an asked-for link as plain text; the page doesn't make it clickable) |

The smoke auto-check only tests that an expected paper is cited (or the question refused). It can't tell whether each claim is right: that needs the claim check. Details: [configuration.md → Guardrail evals](docs/configuration.md#guardrail-evals-safety-and-prompt-injection). Early results: [docs/history.md](docs/history.md).

## Guardrails

| Group | 🛡 Guardrail | What it stops |
|---|---|---|
| Cost | Exact daily token budget (fails closed) | A runaway day of LLM spend; if the counter can't be read, no answer |
| Cost | 3 answers at once | Memory exhaustion and spend bursts (the 4th gets "busy") |
| Abuse | Shared secret on `/ask` | Anyone but the page calling the API |
| Abuse | Per-IP rate limit (5/min, 30/day) | One visitor using the whole daily budget |
| Abuse | 1,000-character question cap | Long, costly or prompt-stuffing questions |
| Safety | Prompt safety rule + referral line | A programme or loads for someone's own condition, injury, pain, drugs or extreme diet |
| Safety | Injection evals + "excerpts are data" rule | The model obeying instructions in a question or a paper's text |
| Safety | Link allowlist in answers | Answers linking to sites other than doi.org, PubMed, Europe PMC |
| Privacy | No IPs logged, 7-day log retention | Visitors being traced; questions kept longer than needed |
| Security | CORS off, API docs (`/docs`) off | Other sites calling the API; a public map of endpoints |
| Security | Bare public `/health` | Internal names and settings shown to anyone |
| Security | Keys only in headers, never in output | A key in a URL, log, error or commit |

Each guardrail with its code and tests: [docs/guardrails.md](docs/guardrails.md).

## How it works

1. **Curate** (`src/curate.py`): 29 OpenAlex searches, keyword gate, score (40% citations, 35% study design, 25% journal), LLM scope check. Fills the library to 100, full text first.
2. **Ingest** (`src/ingest.py`): best text per paper (publisher XML, else PDF, else abstract), paragraph chunks of ≤ 200 tokens with title and section, embedded into Qdrant.
3. **Retrieve** (`src/rag.py`, `src/rerank.py`): vector search top 100, max 4 per paper, rerank 20, refuse if none scores ≥ 0.1.
4. **Answer** (`src/prompts.py`, `src/llm.py`): top 5 passages (max 2 per paper) and the allowed citation IDs go to the LLM.
5. **Verify** (`src/rag.py`): every cited ID is checked against the retrieved papers; others are flagged.

Details and settings: [docs/configuration.md](docs/configuration.md). Endpoints: [docs/api.md](docs/api.md).

## Deployment

Deployed privately (Dec 7):

- **API** on Railway: Docker image with both models baked in, sleeps when idle, 3 GB memory, deploys `main` only after CI passes.
- **Page** on Vercel: `web/` (Next.js); calls the API server-side, so the secret never reaches the browser.
- **Index** on Qdrant Cloud (free tier), copied from local with `python -m src.migrate`.
- **Keep-alive**: a GitHub workflow reads the cluster every 3 days so it isn't suspended.
- **CI**: pytest and web checks (lint, Vitest, build, bundle check) on every push and pull request; `main` accepts changes only after pytest passes.
- **CD**: Railway and Vercel deploy `main` automatically.

Step by step: [docs/configuration.md → Deploy](docs/configuration.md#deploy).

## Quick start

### Local

Needs Python 3.13 and Node ≥ 20.9 (for the page).

```bash
git clone https://github.com/rbhaskar-kosuru/ScienceFit.git && cd ScienceFit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env      # set LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (any OpenAI-compatible API)

python -m src.curate      # find papers and fetch the best text
python -m src.ingest      # build the index in data/qdrant/

uvicorn src.api:app       # terminal 1
streamlit run app.py      # terminal 2, or the web page below
```

Web page:

```bash
cd web && npm install && cp .env.example .env.local   # SCIENCEFIT_API_URL=http://localhost:8000
npm run dev                                           # http://localhost:3000
```

Local LLM instead: `ollama pull llama3.2:3b` and leave the `LLM_*` settings blank. Your library will differ from mine: search results change over time.

### Docker

```bash
docker compose up -d --build                      # API + Qdrant server
python -m src.migrate --to http://localhost:6333  # once: copy the local index in
docker compose down
```

### Tests

```bash
pytest                    # 839 tests: no network, fake models, in-memory Qdrant
cd web && npm test        # 61 Vitest tests, fetch mocked
```

## Project structure

```text
ScienceFit/
├── src/
│   ├── curate.py        # find, score and select papers
│   ├── fulltext.py      # fetch XML and PDF full text
│   ├── ingest.py        # text → chunks → Qdrant
│   ├── chunking.py      # paragraph chunker, 200-token cap
│   ├── embed.py         # embedder and BM25 vectors
│   ├── store.py         # Qdrant search and storage
│   ├── rerank.py        # cross-encoder reranker
│   ├── rag.py           # retrieve, refuse, answer, check citations
│   ├── prompts.py       # versioned prompts (v1–v8)
│   ├── llm.py           # OpenAI-compatible LLM client
│   ├── api.py           # FastAPI: /ask, /health
│   ├── budget.py        # exact daily token budget
│   ├── ratelimit.py     # per-IP rate limit
│   ├── migrate.py       # copy index to a server
│   ├── config.py        # all settings
│   └── eval_*.py        # retrieval, chunking, refusal evals
├── web/                 # Next.js chat page (Vercel)
├── app.py               # Streamlit UI (local)
├── evals/               # smoke, safety, injection, retrieval evals
├── corpus/v1/           # frozen paper list (metadata only)
├── docs/                # configuration, API, guardrails, history
├── tests/               # pytest, offline
├── .github/workflows/   # CI tests, Qdrant keep-alive
├── Dockerfile           # API image, models baked in
└── docker-compose.yml   # API + Qdrant server
```

## Limitations

- Citations are checked by ID, not yet claim by claim (the claim check is in progress).
- The library is 100 papers, so some topics are missing (e.g. triceps exercise choice, upper chest, pre-workout).
- 28 papers are abstract only (no open full text); the page marks them.
- A narrative review's summary of other studies can read as its own finding.
- The hosted LLM runs on Groq's free tier, with its rate limits.
- No chat history or memory: each question stands alone.
- The daily budget is exact within one API process, not across replicas.

## Roadmap

- Claim check: does each passage support the claim it is cited for?
- Answer-quality eval on 30 sealed fresh questions.
- Small talk and greetings.
- Landing page and a guest tier, later sign-in.
- Corpus v2: ~1,000–2,000 papers.
- Abuse filter before a public launch.

## Acknowledgements

[OpenAlex](https://openalex.org), [PubMed / NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/), [Europe PMC](https://europepmc.org), [Unpaywall](https://unpaywall.org), [Groq](https://groq.com), [Ollama](https://ollama.com), [Qdrant](https://qdrant.tech), [FastEmbed](https://github.com/qdrant/fastembed), the authors of [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) and [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), and the authors of the papers in the library. The papers themselves are not in this repo.

## License

MIT. See [LICENSE](LICENSE).
