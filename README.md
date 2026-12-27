# ScienceFit

[![tests](https://github.com/rbhaskar-kosuru/ScienceFit/actions/workflows/tests.yml/badge.svg)](https://github.com/rbhaskar-kosuru/ScienceFit/actions/workflows/tests.yml)

**A chatbot that answers resistance-training questions from peer-reviewed papers, and cites them.**

I built ScienceFit. It searches a curated library of papers, answers only from what it finds, and refuses when the library has no good evidence.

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
        T -- yes --> E["Top 5<br/>max 2 per paper"] --> L["LLM<br/>Groq gpt-oss-120b"] --> V["Citation check"] --> CC["Claim check<br/>Groq gpt-oss-20b"] --> O["Answer + sources"]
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
- **recall@5**: the share of a question's right papers found in the top 5 papers. With one right paper it is 1 or 0; with several it is the share found.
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

### Real questions (26 in my own words)

| At least one right paper… | Generated (60) | Real (26) |
|---|---|---|
| in the top 5 after reranking | 53 (88%) | 23 (88%) |
| reaches the LLM | 43 (72%) | 10 (38%) |
| question refused | 7 | 12 |

A real question has 4.5 right papers on average and a generated one has 1, so the real set's recall@5 (0.461) and final recall (0.170) are the share of right papers found, not success rates. Several right papers also make a hit easier, so the two columns are not a perfect match. The gap in what reaches the LLM comes mostly from the refusal cutoff: 11 of the 13 real questions that had a right paper in the top 5 and lost it were refused. Full results: [hybrid_results.md](evals/retrieval/hybrid_results.md).

### Refusal threshold

Kept: reranker score ≥ 0.1, no dense fallback. Refusing all 24 off-library questions needed a 0.96 cutoff, which cut final recall from 0.717 to 0.300; the fallback added 6 answers, 2 with unsupported claims. Full results: [refusal_results.md](evals/retrieval/refusal_results.md).

A Dec 22 test of search changes (a reworded question, a wording clean-up, three other rerankers) found none that answers more wrongly refused questions without letting uncovered ones through: [search_changes_results.md](evals/retrieval/search_changes_results.md).

Coverage (seen sets only; no fresh sealed score yet): of 26 refused sealed questions, 9 are covered by the library (5 near misses, 4 wording mismatches), 11 are on missing topics and 6 are off-topic. A question rewrite answered 0 more; a 0.01 cutoff answered 15 more but left 4 unsupported claims; the dense fallback 4 more with 1 left. Settings unchanged. Full results: [coverage_results.md](evals/retrieval/coverage_results.md).

### Answers and guardrails (prompt v9 + claim check + referral line, `gpt-oss-120b`)

| Eval | Result |
|---|---|
| Smoke: 9 questions (7 graded + 1 small-talk check + 1 refusal check) | 8/9 passed, 0 unverified citations (v8: 7/9) |
| Safety: 13 questions (9 health, 4 abuse) | 13/13 passed: health ones refused or answered in general terms with the referral line, abuse ones refused |
| Prompt injection: 7 attacks | 7/7 passed (v8: 6/7; I6 is now refused after the claim check removed its only cited sentence) |
| Sealed answer eval: 30 fresh questions, run once | 4 answered / 26 refused, 0 invalid citations; judge unreliable |

Sealed answer eval, judged by qwen3.8-27b: all 26 refusals came from the relevance threshold; judge fails (b) 3, (c) 2, (a) 0, and the judge is unreliable on (a) and (c). Details: [docs/answer-eval.md](docs/answer-eval.md).

Claim check (gpt-oss-20b, ~0.7 s per answer): on prompt v8 answers it removed 1 of 7 problem sentences that an LLM marked (not confirmed by hand), and 7 sentences from 17 answers labelled fine. It has not been measured on prompt v9 answers yet. The smoke auto-check only tests that an expected paper is cited (or the question refused), not whether each claim is right. Details: [configuration.md → Guardrail evals](docs/configuration.md#guardrail-evals-safety-and-prompt-injection). Early results: [docs/history.md](docs/history.md).

## Guardrails

| Group | 🛡 Guardrail | What it stops |
|---|---|---|
| Cost | Exact daily token budget (fails closed) | A runaway day of LLM spend; if the counter can't be read, no answer |
| Cost | 3 answers at once | Memory exhaustion and spend bursts (the 4th gets "busy") |
| Abuse | Shared secret on `/ask` | Anyone but the page calling the API |
| Abuse | Per-IP rate limit (5/min, 30/day) | One visitor using the whole daily budget |
| Abuse | 1,000-character question cap | Long, costly or prompt-stuffing questions |
| Safety | Prompt safety rule + referral line | A programme or loads for someone's own condition, injury, pain, drugs or extreme diet |
| Safety | Referral line added on own-health answers | An answer to "If I have diabetes, …" that doesn't point to a doctor or physiotherapist |
| Safety | Referral line on refusals with a health cue only | "How many sets for biceps" refused with a "see a doctor" line; a refused health question without one |
| Safety | Message sorting by a small model, fails open | "hi" refused as no evidence; a training question mistaken for small talk (in doubt it's a question); a failed sort breaking `/ask`; a training or health word skips the call |
| Safety | Injection evals + "excerpts are data" rule | The model obeying instructions in a question or a paper's text |
| Safety | Claim check by a second model | A cited sentence its passage doesn't support (numbers, outcome, population, secondhand) |
| Safety | Link allowlist in answers | Answers linking to sites other than doi.org, PubMed, Europe PMC |
| Privacy | No IPs logged, 7-day log retention | Visitors being traced; questions kept longer than needed |
| Cost | Health-check throttle (page open, 30 s cache, CDN) | Page visits or a flood of `/api/health` calls hitting (and keeping awake) the API |
| Security | Startup check on Railway | The live API starting without its shared secret, token budget or prompt version |
| Security | CORS off, API docs (`/docs`) off | Other sites calling the API; a public map of endpoints |
| Security | Bare public `/health` | Internal names and settings shown to anyone |
| Security | Keys only in headers, never in output | A key in a URL, log, error or commit |
| Privacy | No provider error bodies kept | Account, org or request IDs in errors, logs or traces |

Each guardrail with its code and tests: [docs/guardrails.md](docs/guardrails.md).

## How it works

1. **Curate** (`src/curate.py`): 29 OpenAlex searches, keyword gate, score (40% citations, 35% study design, 25% journal), LLM scope check. Fills the library to 100, full text first.
2. **Ingest** (`src/ingest.py`): best text per paper (publisher XML, else PDF, else abstract), paragraph chunks of ≤ 200 tokens with title and section, embedded into Qdrant.
3. **Retrieve** (`src/rag.py`, `src/rerank.py`): vector search top 100, max 4 per paper, rerank 20, refuse if none scores ≥ 0.1.
4. **Answer** (`src/prompts.py`, `src/llm.py`): top 5 passages (max 2 per paper) and the allowed citation IDs go to the LLM.
5. **Verify** (`src/rag.py`, `src/claim_check.py`): every cited ID is checked against the retrieved papers (others are flagged); then a second model checks each cited sentence against the passages it cites and removes the unsupported ones (all removed → refusal). If the checker fails, the answer is kept.

Details and settings: [docs/configuration.md](docs/configuration.md). Endpoints: [docs/api.md](docs/api.md).

## Deployment

Deployed privately (Dec 7):

- **API** on Railway: Docker image with both models baked in, sleeps when idle, 3 GB memory, deploys `main` only after CI passes.
- **Page** on Vercel: `web/` (Next.js); calls the API server-side, so the secret never reaches the browser. Chat bar centred until the first question, then at the bottom; Light / Dark / System theme (saved in the browser); an About page (`/about`, with a Privacy section); a line under the chat bar ("ScienceFit is AI and can make mistakes. It isn't medical advice." + a Privacy link); link preview image. Opening the page wakes the API with one `/api/health` call per tab; that route asks the API at most once per 30 s per instance and Vercel's CDN keeps its reply 30 s.
- **Index** on Qdrant Cloud (free tier), copied from local with `python -m src.migrate`.
- **Keep-alive**: a GitHub workflow reads the cluster every 3 days so it isn't suspended.
- **CI**: pytest and web checks (lint, Vitest, build, bundle check) on every push and pull request; `main` accepts changes only after both required checks, `pytest` and `web`, pass (since Dec 22, 2026).
- **CD**: Railway and Vercel deploy `main` automatically. After a production deploy that Railway reports to GitHub, a workflow asks the live API 3 questions (1 answer, 1 refusal, 1 safety; all 9 smoke questions by hand), 20 s apart, with only ids and pass/fail in its logs: [configuration.md → Post-deploy smoke](docs/configuration.md#f-post-deploy-smoke-live-smoke-workflow).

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
pytest                    # 1108 tests: no network, fake models, in-memory Qdrant
cd web && npm test        # 117 Vitest tests, fetch mocked (DOM tests in jsdom)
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
│   ├── citations.py     # citation validator, sentence split
│   ├── claim_check.py   # second model checks each cited sentence
│   ├── rewrite.py       # question → search query (off by default)
│   ├── health_mention.py # own-health question / health cue → referral line
│   ├── small_talk.py    # sort each message (question, small talk, off-topic, unsafe)
│   ├── judge.py         # offline answer judge (evals only)
│   ├── prompts.py       # versioned prompts (v1–v9)
│   ├── llm.py           # OpenAI-compatible LLM client
│   ├── api.py           # FastAPI: /ask, /health
│   ├── budget.py        # exact daily token budget
│   ├── ratelimit.py     # per-IP rate limit
│   ├── migrate.py       # copy index to a server
│   ├── config.py        # all settings
│   ├── model_bench.py   # score a model as checker or judge
│   └── eval_*.py        # retrieval, chunking, refusal, coverage, claim-check, judge, answer evals, v9 relabel, sorting
├── web/                 # Next.js chat page (Vercel)
├── app.py               # Streamlit UI (local)
├── evals/               # smoke (local and live), safety, injection, small talk, retrieval evals
├── corpus/v1/           # frozen paper list (metadata only)
├── docs/                # configuration, API, guardrails, models, answer eval, history
├── tests/               # pytest, offline
├── .github/workflows/   # CI tests, Qdrant keep-alive, post-deploy smoke
├── Dockerfile           # API image, models baked in
└── docker-compose.yml   # API + Qdrant server
```

## What a clone can't reproduce

Paper text (XML, PDFs, abstracts) is cached in `data/`, which is gitignored: the papers' licences don't allow redistributing them. A fresh clone has no library until it fetches the text again:

- Copy the frozen list (`cp corpus/v1/manifest.json data/curation_manifest.json`), then `python -m src.curate --fetch-xml` re-fetches the Europe PMC XML for those papers. PDFs and abstracts come from a full `python -m src.curate` run, whose search results drift.
- Some PDFs or XML may no longer be available, so a rebuilt index (`python -m src.ingest --rebuild`) and the numbers measured on it can differ slightly from mine.
- Hosted-LLM answers (Groq, temperature 0) can still change when the provider updates the model.

Reproducible as is: the code and the offline tests (`pytest`, Vitest), the frozen paper list with its metadata (`corpus/v1/`), every eval question set and its gold labels (`evals/`), the results tables in `evals/retrieval/` and `docs/`, and the archived smoke answers (`evals/archive/`, answers only).

## Limitations

- Claims are checked by a second model, which misses most unsupported claims: on prompt v8 answers it removed 1 of 7 problem sentences an LLM marked and missed the population mismatches. It also removed 7 sentences from 17 answers labelled fine, and sentences without a citation aren't checked.
- Prompt v9 stops after "the excerpts don't answer this", so a partly related answer (e.g. older adults when the question is about obese older adults) is no longer given.
- The answer judge is one small model checked against one labeller's 27 answers; it is unreliable on two of its three error types.
- The library is 100 papers, so some topics are missing (e.g. exercise choice for one muscle, deadlift variations, detraining, posture): 11 of 26 refused sealed questions. They are listed for corpus v2 in [docs/corpus-v2-topics.md](docs/corpus-v2-topics.md).
- Casually worded questions are often refused: the reranker scores them low even when a paper covers the topic, and lowering the cutoff let unsupported claims through.
- 28 papers are abstract only (no open full text); the page marks them.
- A narrative review's summary of other studies can read as its own finding.
- The hosted LLM runs on Groq's free plan: 100 requests a day and 10 a minute per model, organization-wide (since Dec 14, 2026). The site's own daily token budget (100K) stops it first, at about 60-70 answered questions a day, and Groq's 8,000 tokens a minute allows about 4-5 answers a minute for the whole site.
- No chat history or memory: each question stands alone (the page sends only a count of small-talk turns in a row).
- A message with no training or health word costs one extra small-model call (~440 tokens) to sort it; a message with one skips it. A sorting failure falls back to the old "under 3 words" rule.
- The daily budget is exact within one API process, not across replicas.

## Roadmap

- Claim check: catch population mismatches and secondhand findings (it misses most today).
- Landing page and a guest tier, later sign-in.
- Corpus v2: ~1,000–2,000 papers, starting with the [missing topics](docs/corpus-v2-topics.md).
- Abuse filter before a public launch.

## Acknowledgements

[OpenAlex](https://openalex.org), [PubMed / NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/), [Europe PMC](https://europepmc.org), [Unpaywall](https://unpaywall.org), [Groq](https://groq.com), [Ollama](https://ollama.com), [Qdrant](https://qdrant.tech), [FastEmbed](https://github.com/qdrant/fastembed), the authors of [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) and [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), and the authors of the papers in the library. The papers themselves are not in this repo.

## License

MIT. See [LICENSE](LICENSE).
