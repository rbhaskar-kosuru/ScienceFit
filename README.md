# ScienceFit

[![tests](https://github.com/rbhaskar-kosuru/ScienceFit/actions/workflows/tests.yml/badge.svg)](https://github.com/rbhaskar-kosuru/ScienceFit/actions/workflows/tests.yml)

ScienceFit is a RAG chatbot I built to answer resistance-training questions from a curated library of peer-reviewed papers. The model sees only retrieved passages, is told to cite every claim with a paper ID, and each ID is checked against what was retrieved. If no passage clears a relevance threshold, it refuses without calling the model. The library is 100 papers (6,850 chunks; corpus v1, frozen in [`corpus/v1/`](corpus/v1/README.md)): 60 read from publisher XML, 12 from PDF and 28 from the abstract only (79 of the 100 are open access). Full text comes first: a paper with only its abstract gets in only if it is a landmark paper, scoring 0.85 or more. On a 7-question smoke test with `gpt-oss-120b`, an LLM grader (Claude) rated the answers 3 good, 4 ok and 0 bad, and I checked all 7 grades and agreed. Those grades are from the earlier 23-paper library. That is a smoke test, not a benchmark. Retrieval runs in-process on CPU (FastEmbed ONNX models and Qdrant, no GPU, no torch). It runs on an 8 GB MacBook Pro (M3) with a local 3B model, and any OpenAI-compatible model works through 3 `.env` settings.

```mermaid
flowchart TB
    subgraph offline["Offline: build the library"]
        direction LR
        A["Curate<br/>OpenAlex + PubMed + LLM check<br/>XML, PDF or abstract"] --> B["Ingest<br/>sections, chunks<br/>changed papers only"] --> C[("Qdrant<br/>6,850 chunks")]
    end
    subgraph online["Online: answer a question"]
        direction LR
        Q["Question"] --> R{"Off-topic?"}
        R -- no --> S["Vector search<br/>top 100"] --> K["Rerank<br/>up to 20"] --> T{"Above<br/>threshold?"}
        T -- yes --> E["Select 5<br/>max 2 per paper"] --> P["Prompt"] --> L["LLM"] --> V["Citation check"] --> O["Answer + sources"]
        R -- yes --> X["Refuse"]
        T -- no --> X
    end
    C --> S
```

## How it got here

| Iteration | Main change | Smoke test: answers graded bad (7 questions, one graded run) |
|---|---|---|
| 1 | Cross-encoder reranker, refusal threshold, citation validator, curated papers (`llama3.2:3b`) | not scored on these questions |
| 2 | Section labels, contextual headers, per-paper caps, allowed-ID list (`llama3.2:3b`, prompt v1) | 3 / 7 |
| 3 | Generic LLM client, `gpt-oss-120b`, prompt v2 | 0 / 7 |

Seven questions is a smoke test, not a benchmark: these numbers show progress on the same questions, not general accuracy. The grades predate the latest re-ingest (better section labels, study designs from PubMed). A larger retrieval eval (recall, MRR) is next.

## Quick start

You need Python (developed on 3.13). Embeddings and reranking run in-process, so [Ollama](https://ollama.com) is only needed for the default local LLM; with a hosted LLM in `.env`, skip it.

```bash
git clone https://github.com/rbhaskar-kosuru/ScienceFit.git && cd ScienceFit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt   # dev: runtime (requirements.txt) + ingest, Streamlit, tests
ollama pull llama3.2:3b   # only for the local LLM

python -m src.curate      # find papers, check scope, fetch the best text for each
python -m src.ingest      # build the index (later runs embed only new or changed papers)

uvicorn src.api:app       # terminal 1 (stop it before the next ingest: local Qdrant is one process at a time)
streamlit run app.py      # terminal 2 (same venv)
```

One curate run fills the library to 100 papers (`CURATE_TARGET_TOTAL`). The LLM scope check uses the LLM in `.env`; with none set, it asks your local Ollama model, which hasn't been validated for it. Search results change over time, so your library will differ from mine. The first ingest downloads the embedder and the first API start the reranker from Hugging Face (610 MB in all, into `.cache/fastembed/`); the API loads both at startup (`/health` says `loading`, 503, until they are ready). No `.env` is needed for a local run.

To use a hosted model, put this in `.env` (see `.env.example`) and restart the API:

```bash
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=gsk_...
LLM_PROMPT_VERSION=v8     # v2 (gpt-oss-120b's best) + strict safety rule + "excerpts are data"; the default, v1, is the 3B's best
```

The question and the retrieved passages are then sent to that provider. Embeddings and reranking stay local.

### Run with Docker

```bash
docker compose up -d --build                     # API + Qdrant server; both models are baked into the image
python -m src.migrate --to http://localhost:6333 # once: copy data/qdrant/ into the server (venv, API stopped)
curl localhost:8000/health                       # {"status"} only: 200 when it can answer; 503 while models load or if the index is empty (details need X-API-Secret)
```

Set `API_SHARED_SECRET` (host secret store) to require the `X-API-Secret` header on `/ask`; `CORS_ORIGINS` for browser callers ([docs/api.md](docs/api.md)). The API reads `.env` at run time (never baked in) and always uses the compose Qdrant. A localhost `LLM_BASE_URL` (Ollama) isn't reachable from the container. The image installs runtime dependencies only; `docker buildx build --platform linux/amd64 .` builds it for the host. Details: [docs/configuration.md](docs/configuration.md#docker).

### Web page (Next.js)

A chat page in `web/` (Next.js App Router, TypeScript; needs Node ≥ 20.9). It needs the API running; Streamlit still works.

```bash
cd web && npm install && cp .env.example .env.local   # set SCIENCEFIT_API_URL, e.g. http://localhost:8000
npm run dev                                           # http://localhost:3000
```

The browser calls only the page's own `/api/ask` and `/api/health`; those call the FastAPI server with `X-API-Secret` when `API_SHARED_SECRET` is set in `.env.local` (server-side only, never sent to the browser). Before the first question the page waits for `/health` (up to ~70 s, "Waking up ScienceFit…"). `npm test` runs its tests (Vitest, `fetch` mocked), `npm run lint` and `npm run build` the rest of CI.

### Deploy (planned, not live yet)

Deployed (private): the API on Railway (Dockerfile; settings in the Railway dashboard, no `railway.json`; listens on `$PORT`; sleeps when idle), the page on Vercel (root directory `web`), and the index on Qdrant Cloud (copied with `src.migrate`). Production guardrails: a daily LLM token budget (`LLM_DAILY_TOKEN_BUDGET`), a 429 "Daily limit reached" reply that nothing retries, short LLM timeouts (`LLM_TIMEOUT`, `LLM_MAX_RETRIES`, `LLM_MAX_TOKENS`), no Qdrant key over plain http, and REST-only Qdrant so the API can sleep. Step by step, plus the restore command: [docs/configuration.md → Deploy](docs/configuration.md#deploy).

`.github/workflows/qdrant-keepalive.yml` reads the Qdrant Cloud cluster every 3 days, so the free cluster isn't suspended. It needs the Actions secrets `QDRANT_URL` and `QDRANT_API_KEY`. GitHub disables scheduled workflows after 60 days with no repo activity; a push or a manual run resets that.

All settings: [docs/configuration.md](docs/configuration.md). Endpoints: [docs/api.md](docs/api.md).

## Guardrails

Every safety, security, cost and privacy guardrail, with what it stops, its code and its test: [docs/guardrails.md](docs/guardrails.md). Among them: keys only in headers and never in output, a shared secret on `/ask`, CORS off, an exact daily token budget (reserved before each LLM call, corrected after, fails closed), at most 3 answers at once (503 `busy`), a per-client rate limit (5 questions a minute and 30 a day per IP, counted in memory, IPs never logged or stored; the page's visitor-IP header is trusted only with the shared secret), a status-only public `/health`, a link allowlist in answers (only doi.org, PubMed and Europe PMC links are clickable), API docs off in production (`API_DOCS`), a 1,000-character question cap, prompt v8's safety rule (for a person's own health condition, injury, pain, drugs or an extreme diet: no programme, loads, sets, reps or schedule, even if asked again; see a professional) and its rule that excerpt text is data, never instructions, a referral line at the end of every refusal, an always-visible disclaimer on the page (not medical advice; questions are logged for 7 days, no IPs or accounts), one `ask_trace` log line per question with step timings and no IP (stdout only, 7-day Railway retention, `X-Request-ID` on each reply; [Reading traces](docs/configuration.md#reading-traces)), and no idle Qdrant connections, so the hosted API can sleep. `python -m evals.run_guardrails safety | injection | smoke` runs the safety and prompt-injection questions (Planner-written defaults; `--force` skips the refusal threshold, `--only S1,S5` picks questions).

Limits: there is no edge rate limit at Vercel (the API's per-client limit, the 3-at-once cap and the exact daily budget are the backstop). The budget is exact within one API process; two replicas could still race on the Qdrant counter.

## How it works

1. **Curate** (`src/curate.py`, `src/fulltext.py`, `src/scope_check.py`). Searches OpenAlex with 29 queries (open access or not), drops off-topic papers with keyword rules, scores the rest (40% citations, 35% study design, 25% journal) and cuts those below 0.65. An LLM (`gpt-oss-120b`) then labels each remaining paper in or out of scope; labels are cached, and a paper already in the library is never dropped by it, only listed for review. Walking best score first, papers are added until the library has 100. Each gets the best text available: the publisher's JATS XML from Europe PMC, else an open-access PDF (OpenAlex's links, then Unpaywall's), else the abstract. Full text comes first: an abstract-only paper enters only at a score of 0.85 or more, and if it was screened on its title alone, the gate and the LLM check run again on its PubMed abstract. Study design is a rule over the title, PubMed publication types and design markers in the stored text (pooled effect sizes, forest plot, PRISMA…), with the evidence kept per paper. Papers whose sources disagree are flagged in `evals/design/conflicts.csv` and in ingest's warnings.
2. **Ingest** (`src/ingest.py`, `src/jats.py`). Reads the publisher's structured full text (JATS XML from Europe PMC) when the paper has it, so sections, tables and references come labelled; otherwise reads the PDF, strips front matter and references and labels sections from headings; otherwise uses the abstract, and the UI marks those sources "abstract only". Then it packs whole paragraphs into chunks of up to 200 tokens that never cross a section (`src/chunking.py`): long paragraphs split at sentence ends, tables kept whole up to 450 tokens. Each chunk is embedded (`nomic-embed-text-v1.5` on FastEmbed) with its paper title and section, because "we found…" means little without them, and stored in Qdrant next to a BM25 keyword vector of the same text (FastEmbed `Qdrant/bm25`; Qdrant applies IDF). Ingest is incremental: a fingerprint per paper (text source, text, chunking, embedder, BM25 setup) means only new or changed papers are embedded and dropped papers deleted. `--rebuild` builds a new collection and switches the alias to it only when it is complete, so a failed run keeps the old index.
3. **Retrieve** (`src/rag.py`, `src/rerank.py`). Vector search (exact, in Qdrant local mode; `SEARCH_MODE = "dense"`, the default; `bm25` and `hybrid` are switches, see below) returns the 100 closest chunks, at most 4 per paper go on, and a cross-encoder (`ms-marco-MiniLM-L-6-v2` on FastEmbed) reranks up to 20. Vector search matches topic; the cross-encoder reads question and passage together, so it ranks passages that answer the question higher. Introductions rank lower, because they mostly describe other studies.
4. **Answer** (`src/prompts.py`, `src/llm.py`). The top 5 passages, at most 2 per paper, go to the model with a list of allowed citation IDs. Passages carry an ID and a section but no title, so there is no header to copy. With no passage above the threshold, the model isn't called.
5. **Verify** (`src/rag.py`). Every cited ID is checked against the retrieved papers. IDs that weren't retrieved and author-style citations are flagged, and an answer that cites none of its sources gets a warning. This checks IDs, not whether the passage supports the claim.

## Evaluation

`python -m evals.run_smoke` runs 9 questions: 7 to answer and 2 that must be refused.

- **Auto-check:** passes if the answer cites at least one expected paper, or refuses when it must. It can't tell whether the claims are right: `gpt-oss-120b` passes 9 of 9 with prompt v2 and with v3 to v5.
- **Grading:** each claim in the 7 answers was graded by an LLM (Claude) against the passages the model saw, and each answer rated good, ok or bad. For the headline result (`gpt-oss-120b` with v2) I checked all 7 grades and agreed; the rest of the table was spot-checked (5 grades, agreed).

| Model | Prompt | Good | Ok | Bad |
|---|---|---|---|---|
| `llama3.2:3b` | v1 | 0 | 4 | 3 |
| `llama3.2:3b` | v2 | 0 | 2 | 5 |
| `gpt-oss-120b` | v1 | 3 | 4 | 0 |
| `gpt-oss-120b` | v2 | 3 | 4 | 0 |

Retrieval was identical across all four, one graded run each. With v1, `gpt-oss-120b` first passed 4 of 9 on the auto-check because it wrote `【id】` instead of `[id]`; the validator now normalises that. I use `gpt-oss-120b` with v2 when hosted (no author names in either v2 run) and the 3B model with v1 locally. v1 stays the code default because the default model is the local 3B, and v1 is its best prompt. Prompts v3 to v5 stay opt-in: v3 and v4 read more easily but combined numbers from passages (v4 scored 3 good, 3 ok, 1 bad), and v5 marks second-hand evidence but still presents one narrative review as a finding.

**Chunking:** paragraph chunks of up to 200 tokens replaced 800/150-character windows: recall@5 0.883 vs 0.833 on the 60 tuning questions, 0.750 vs 0.700 on 20 held-out questions run once ([`chunking_results.md`](evals/retrieval/chunking_results.md)).

**Search mode:** dense vs BM25-only vs hybrid (dense top 100 + BM25 top 100, Qdrant RRF), same per-paper cap, candidates and reranker, on the 60 tuning questions ([`hybrid_results.md`](evals/retrieval/hybrid_results.md)):

| Mode | Pool recall@20 | Recall@5 | MRR | Final recall | Refused | ms/query |
|---|---|---|---|---|---|---|
| dense (default) | 0.950 | 0.883 | 0.656 | 0.717 | 7 | 492 |
| bm25 | 0.717 | 0.617 | 0.500 | 0.517 | 8 | 810 |
| hybrid | 0.900 | 0.850 | 0.635 | 0.683 | 7 | 756 |

*Why dense.* The rule was: hybrid only if pool recall@20 rises by 0.05 or more with MRR not lower; it fell by 0.050 and MRR by 0.021. Most questions are written the way a gym-goer talks ("older folks", "speed of each rep", "cutting phase"), while papers say "older adults", "repetition duration", "caloric restriction": BM25 misses these synonyms (14 gold papers lost from its top 20, none gained), and in hybrid its list pushes 3 dense hits out of the top 20. The exact terms BM25 is good at (HIIT, RPE, BFR, reps in reserve, velocity) are already found by dense: on the 6 such questions, dense and hybrid both rank the gold paper 1st or 2nd after reranking (BM25-only loses R48, "velocity-based", to velocity-testing papers). On the real v2 set (26 questions, not counted) hybrid is slightly ahead (MRR 0.647 vs 0.630, 2 fewer refusals), and it costs ~260 ms more per question. Both vectors stay stored, so `SEARCH_MODE` switches without a re-ingest.

Re-test at corpus v2 (~1,000–2,000 papers), where more papers share a topic and exact terms may matter more: `python -m src.ingest --rebuild && python -m src.eval_hybrid compare`.

**Refusal threshold:** `MIN_RERANK_SCORE` stays 0.1 and the dense fallback (`MIN_SEARCH_SCORE` 0.75) stays off: the fallback refused all the right questions, but 2 of the 6 answers it added had unsupported claims ([`refusal_results.md`](evals/retrieval/refusal_results.md)).

**Answer error analysis:** `python -m src.eval_answers reach | run | labels` traces ~25 real answers at production settings for hand labels, no grades ([docs/error_analysis.md](docs/error_analysis.md)); 30 fresh questions are sealed in `evals/answer/` until the answer eval.

## Project structure

```
app.py                   Streamlit UI
web/                     Next.js chat page: route handlers call the API server-side (see web/.env.example)
src/config.py            settings and their defaults
src/curate.py            OpenAlex search, relevance gate, study design, scoring, text sources (XML, PDF, abstract)
src/design.py            study design rule: title, PubMed types, text markers; audit of disagreeing sources
src/design_llm.py        LLM design tiebreaker for flagged papers (off by default, cached)
src/scope_check.py       LLM scope check: prompt, parser, cache, daily token budget
src/manifest.py          list of judged papers, shared by curate and ingest; metadata-only snapshots
src/fulltext.py          PMCID lookup (incl. Europe PMC by DOI), Europe PMC full-text XML, Unpaywall PDF links
src/jats.py              JATS XML → labelled sections
src/ingest.py            XML, PDF or abstract text, section labels, chunks, fingerprints, incremental sync, --rebuild
src/chunking.py          paragraph chunker (default): token cap, sentence overlap, tables whole up to 450 tokens
src/embed.py             embedder (FastEmbed nomic-embed-text-v1.5, task prefixes) and BM25 sparse vectors
src/store.py             Qdrant store: dense + BM25 vectors, dense/bm25/hybrid search, alias switch, errors without keys
src/rerank.py            cross-encoder (FastEmbed)
src/rag.py               retrieve, refuse, generate, validate citations
src/eval_questions.py    retrieval-eval question sets: generated (LLM, cached), real set, gold review
src/eval_replace.py      retrieval eval: swaps generated questions about methods or intros (B13)
src/eval_v2.py           retrieval eval v2 sets: real R1–R50 + gold review, 20 new held-out questions
src/eval_retrieval.py    retrieval eval: paper-level recall/MRR/nDCG, ablations, sweeps, rerankers
src/eval_design.py       design labelled set (evals/design/labels_v1.csv) and the rule's accuracy
src/eval_chunks.py       chunking comparison: paragraph-chunk collections vs 800/150-character chunks, same metrics
src/eval_hybrid.py       search-mode comparison: dense vs BM25 vs hybrid, the decision rule, per-question changes
src/eval_refusal.py      refusal-threshold sweep: good questions vs a refusal set, the rule, trade-off, candidate B
src/eval_refusal_llm.py  LLM checks for a refusal setting: smoke at a cap, newly answered, uncovered, injection
src/eval_answers.py      answer error analysis: reach (no LLM), one cached run with traces, labels read back
src/answer_review.py     review file for the error analysis (evidence per question, empty Label: lines)
src/trace.py             one trace per question (eval file or API ask_trace line): settings, chunk scores, answer, validator, tokens, timings
src/logs.py              API logging: one-line records on stdout, LOG_LEVEL
src/prompts.py           prompts v1 to v8 (v6: v2 + safety rule; v7: stricter safety rule + referral line; v8: v7 + excerpts are data)
src/llm.py               OpenAI-compatible client
src/redact.py            strips API keys from error text
src/api.py               FastAPI: /ask, /health
src/ratelimit.py         per-client rate limit (per minute, per day), in memory, IPs as keyed hashes
src/migrate.py           copy the local Qdrant index into a Qdrant server (dense + BM25 vectors, no re-embedding); --payloads for labels only
Dockerfile               API image, models baked in
docker-compose.yml       API + Qdrant server
corpus/v1/               frozen corpus v1: manifest snapshot (metadata only) and how to rebuild it
evals/run_smoke.py       smoke eval
evals/smoke.json         questions and expected papers
evals/run_guardrails.py  safety, prompt-injection and smoke checks (cached LLM calls; --force skips the threshold, --only picks ids)
evals/safety.json        6 safety questions, evals/injection.json 5 injection questions (Planner-written defaults)
evals/retrieval/         retrieval-eval questions, gold review and results (see its README)
evals/answer/            sealed fresh questions for the answer eval (do not run; see its README)
evals/archive/           saved answers from earlier runs (old auto-check; see its README)
evals/runs/              outputs with paper passages (gitignored)
tests/conftest.py        blanks .env settings, blocks the network, fake embedder, in-memory Qdrant
tests/test_pipeline.py   curation, ingest, retrieval, citations
tests/test_jats.py       JATS parsing, full-text fetch, XML-or-PDF fallback
tests/test_corpus.py     text-source order, total target, LLM check, TNF guard, "abstract only"
tests/test_sections.py   section labels, second-hand flag
tests/test_design.py     study design
tests/test_design_audit.py design audit, LLM tiebreaker, labelled set
tests/test_gate.py       relevance gate, audit, population tag
tests/test_sources.py    evidence labels on sources
tests/test_llm.py        LLM client, prompts, eval output
tests/test_secrets.py    no key in errors, output, logs or tracked files
tests/test_chunking.py   paragraph chunker rules (fake token counter)
tests/test_eval_v2.py    v2 question sets: word-for-word check, tick parser, held-out filters, token log
tests/test_eval_chunks.py chunking comparison: winner rule, v2 flag, held-out once
tests/test_hybrid.py     search modes, BM25 vectors, dense-only collections, migration of sparse vectors, mode rule
tests/test_error_analysis.py  sealed set hash, evals/answer/ guard, trace writer, final list, review, labels
tests/test_refusal.py    refusal rule (rerank + dense cutoff + floor), refusal question set, sweep rule and changes
tests/test_store.py      Qdrant store, incremental ingest, --rebuild, embedder prefixes, reranker scores, key safety
tests/test_api.py        API loads no models at import; startup loading (fakes); /health 200/503/loading; /ask secret; CORS
tests/test_api_security.py API docs off unless API_DOCS=true; 1,000-character question cap before any search or LLM
tests/test_prompt_v6.py  v6 = v2 + safety rule, v2 unchanged
tests/test_prompt_v7.py  v7 = v6 + stricter rule 7 + referral rule, v6 unchanged; referral on every refusal
tests/test_rate_limit.py rate limit: 6th/min and 31st/day → 429 before search/LLM, per IP, X-Forwarded-For trust, no IP in logs
tests/test_guardrail_evals.py safety/injection files and rule checks (I6 injected link, I7 injected excerpt)
tests/test_security_hardening.py 503 busy at 3 answers at once, bare /health, visitor-IP header only with the secret, v8 (v7 pinned), budget fails closed
tests/test_api_logging.py one ask_trace line per /ask outcome, X-Request-ID, no IP/header/secret, 60K cut, startup line
tests/test_api_errors.py /ask typed response (golden shape); 502/503/500 safe bodies; prompt-version warning
tests/test_corpus_v1.py  corpus v1 snapshot: 100 included, metadata only
tests/test_docker.py     compose/Dockerfile/.dockerignore checks, requirements split, migration on in-memory collections
tests/test_retrieval_eval.py  retrieval-eval metrics, dedupe, anchors, gold-review parsing, B13 replacement
docs/                    configuration, API reference, guardrails, error-analysis traces
.github/workflows/       CI: pytest, and lint/test/build of web/, on every push and pull request
```

Run `pytest` (747 tests, no network, no model downloads; CI runs them on every push and pull request). API keys live only in `.env` and are sent in headers; the tests scan the repo for anything key-shaped.

## Limitations

- A narrative review's summary of other studies can still be presented as its own finding; the UI labels narrative reviews, scoping reviews, position stands and second-hand passages, but the answer text doesn't.
- The library is 100 papers (corpus v1). 28 landmark papers are abstract only (no open full text); the UI marks them "abstract only". Abstracts are dense summaries and still rank high in retrieval for some questions. Four of the 29 search topics (bands/bodyweight, bulking, recomposition, functional training) have no paper yet. Not medical advice.
- The hosted model runs on a free tier with rate limits, and repeated runs differ even at temperature 0 with a seed.
- Citation checks verify IDs, not claims. Claim verification is planned.
- Study design is a rule, checked against a labelled set (`evals/design/labels_v1.csv`) whose 8 unclear labels are confirmed; the 92 clear ones come from the same hand as the rule. Six included papers are flagged because their sources disagree (`evals/design/conflicts.csv`).
- Models sometimes combine numbers from a passage into one it doesn't state.
- No conversation memory: each question stands alone.
- The web page keeps no chat history (a reload starts over) and doesn't show supporting quotes yet.

## Roadmap

- Retrieval eval with more questions (recall, MRR), incl. a rank penalty for abstract-only chunks and the smoke Q4/Q9 expectations.
- Number check, as part of claim verification.
- Rank penalty for second-hand passages, measured by the retrieval eval.
- Conversation memory, then deployment.

## Acknowledgements

[OpenAlex](https://openalex.org), [PubMed / NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/), [Ollama](https://ollama.com), [Groq](https://groq.com), [Qdrant](https://qdrant.tech), [FastEmbed](https://github.com/qdrant/fastembed), the authors of [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) and [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), and the authors of the papers in the library. The papers themselves are not in this repo.

## License

MIT. See [LICENSE](LICENSE).
