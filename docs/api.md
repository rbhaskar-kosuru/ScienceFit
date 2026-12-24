# API

Start it with `uvicorn src.api:app` (add `--reload` while developing). Stop it before ingesting: Qdrant local mode (`data/qdrant/`) allows one process at a time, so an ingest started while the API runs stops with an error. Start it again afterwards. With a Qdrant server (`QDRANT_URL`), the API can keep running.

At startup the API loads the embedder and reranker (FastEmbed, ONNX) in a background thread, so the first `/ask` doesn't pay for them; outside Docker the first start also downloads 610 MB of models. Until they are loaded `/health` says `loading` (503). An `/ask` that arrives during loading waits up to `MODEL_READY_WAIT` (60 s) and then answers, or gets **503** `{"detail": "models not ready"}`. Importing `src.api` loads nothing.

**No interactive docs in production.** `/docs`, `/redoc` and `/openapi.json` return 404 unless `API_DOCS=true` (`true` in any case; local only, never on Railway), so a forgotten variable keeps them off. This page is the reference.

## GET /health

```bash
curl http://localhost:8000/health                                  # public: status only
curl -H "X-API-Secret: $API_SHARED_SECRET" http://localhost:8000/health   # details (secret from your shell, not typed)
```

Public body (no header, or a wrong one, or `API_SHARED_SECRET` blank):

```json
{"status": "ok"}
```

With a valid `X-API-Secret`:

```json
{"status": "ok", "store": "qdrant (local)", "collection": "corpus_v1__nomic-v1.5", "chunks": 6160,
 "embedder": "nomic-ai/nomic-embed-text-v1.5", "reranker": "Xenova/ms-marco-MiniLM-L-6-v2", "llm": "llama3.2:3b",
 "prompt_version": "v1"}
```

The status code is the same either way, so the host's health check and the page's `/api/health` (which send no secret) work as before. Without a valid secret the body is only `{"status": "ok" | "loading" | "degraded"}`: no collection, model, prompt version or error text. With `API_SHARED_SECRET` blank (local dev) no request has a valid secret, so `/health` is always status-only; set a local secret to see the details.

`status` is `ok` (HTTP **200**) when the models are loaded and the index isn't empty. Otherwise HTTP **503**: `loading` while the startup thread loads the models; `degraded` on an empty index or an unreadable store (`chunks` 0). `error` says what failed (never the URL or key). A failed startup load (a model, or the Qdrant connection settings, e.g. a key with an `http://` URL) logs one redacted ERROR line, `model loading failed, exiting: …`, and **exits the process with code 1**, so the host's restart policy fires (Railway: on failure, 3 retries). An empty index is not a failure: the process stays up and `/health` stays 503 `degraded`. `llm` + `prompt_version` show the model and prompt pair (details only). `/health` is always open; only its details need the secret. The LLM is not checked, and `/health` itself loads no model. Ollama isn't needed for embeddings.

## Access: shared secret and CORS

- **Shared secret.** With `API_SHARED_SECRET` set, `POST /ask` needs the header `X-API-Secret: <your-secret>`; a missing or wrong value gets **401** `{"detail": "unauthorized"}` (the same reply either way; checked before the body). Blank (default) → `/ask` is open, for local dev. Set the value in the host's secret store, never in a committed file. The Next.js page (`web/`) calls `/ask` server-side from its route handler and sends `X-API-Secret` when its own `API_SHARED_SECRET` is set. Streamlit (`app.py`) sends the header when `API_SHARED_SECRET` is set in its own environment (or its `.env`).
- **Question cap.** The web page's input stops at 1,000 characters, and its `/api/ask` route checks the length again before calling the API.
- **CORS.** `CORS_ORIGINS` blank (default) → no CORS middleware: browsers on other sites can't call the API (server-side callers aren't affected). Set (comma-separated) → exactly those origins, methods `GET, POST`, headers `X-API-Secret` and `Content-Type`, no credentials.

## POST /ask

Every reply to `POST /ask` (success or error) carries an **`X-Request-ID`** header: the ID of the request's one `ask_trace` log line ([configuration.md → Reading traces](configuration.md#reading-traces)). Give it when reporting a problem; it identifies the line, not the visitor.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Secret: <your-secret>" \
  -d '{"question": "optimal reps for hypertrophy?", "top_k": 5}'
```

| Request field | Type | Notes |
|---|---|---|
| `question` | string | Required, 1 to 1,000 characters (`MAX_QUESTION_CHARS`) |
| `top_k` | int, 1 to 10 | Most passages sent to the LLM; default `TOP_K` (5) |
| `small_talk_turns` | int, optional | Small-talk replies in a row before this message, counted by the page (default 0; clamped to 0..`SMALL_TALK_MAX_TURNS` (20); a non-number counts as 0, never a 422). From 2 on, a small-talk reply adds a nudge and 3 example questions. No conversation text is sent or stored |

The success body is typed (Pydantic `AskResponse` / `Source` / `Chunk`, the `response_model`); fields a paper doesn't have are left out, not sent as `null`.

**Message sorting.** Before any search, one call to the small model (`SMALL_TALK_MODEL`, `openai/gpt-oss-20b`) sorts the message: `question` (anything about training, exercise, nutrition, the body, health, injury or medication, greeting or not; in doubt, question), `small_talk`, `off_topic` or `unsafe`. Small talk gets the model's short reply (no search, no sources); off-topic and unsafe get fixed refusals (no answering-LLM call). A message with a training word or a health term is a `question` with no call (the shortcut: it never says anything else). The call counts toward the rate limit and the daily token budget (a spent budget → the usual 429 `daily_limit`); any other sorting failure (error, 5 s timeout, unreadable JSON) takes the normal question path, never an error page.

**Errors.** Every error body is fixed text: never a stack trace, key, URL or the provider's own message. Failures (502/503/500 below) are logged server-side as one ERROR line with the exception type and its redacted message (URLs masked); an LLM or Qdrant-server error's message is only the service, the HTTP status (or "timeout") and, for 401/403, a hint to check the key: never the provider's error body, which can name the account or the request. Every outcome also writes one `ask_trace` line (the exception type only, never its message).

| Status | When | Body | Web page retries? |
|---|---|---|---|
| 401 | `API_SHARED_SECRET` set and the header missing or wrong (checked before the body and before waiting for the models) | `{"detail": "unauthorized"}` | never |
| 422 | `question` over 1,000 characters (checked before the model wait, search or any LLM call) | `{"detail": "Questions are limited to 1,000 characters.", "code": "question_too_long"}` | never (the page shows the text) |
| 422 | Other invalid request (empty `question`, `top_k` out of range) | FastAPI's validation body | never |
| 429 | Rate limit, per client per minute (below; checked after the secret and the length, before the model wait, search or any LLM call) | `{"detail": "You've asked a lot of questions; try again in a minute.", "code": "rate_limited", "limit": "minute"}`, header `Retry-After` | never (the page shows the text) |
| 429 | Rate limit, per client per UTC day (below) | `{"detail": "Daily limit reached; try again tomorrow.", "code": "rate_limited", "limit": "day"}`, header `Retry-After` | never |
| 429 | Daily token budget (below) | `{"detail": "Daily limit reached. Try again tomorrow.", "code": "daily_limit"}` | never |
| 502 | The LLM failed after its retries (timeout, HTTP error, bad or empty reply) | `{"detail": "The language model is unavailable. Try again shortly.", "code": "llm_error"}` | never: the API already retried; the page shows "Model unavailable, try again later." |
| 503 | `MAX_CONCURRENT_ANSWERS` (3) answers already running; returned at once, before the rate limit (not counted), the model wait, search or the LLM | `{"detail": "ScienceFit is busy, try again in a moment.", "code": "busy"}` | never: the page shows "ScienceFit is busy, try again in a moment." (not treated as asleep or loading) |
| 503 | Qdrant failed (search), or the daily budget counter can't be read or written (fail closed: no unmetered answer) | `{"detail": "The paper index is unavailable. Try again shortly.", "code": "store_error"}` | never |
| 503 | Models still loading after `MODEL_READY_WAIT` | `{"detail": "models not ready"}` | once, with the wake-up message |
| 502/503 | No body `code`: the host's proxy while the service wakes from sleep | (the host's) | once, with the wake-up message |
| 500 | Anything else | `{"detail": "Something went wrong.", "code": "internal_error"}` | never |

**Rate limit per client: 429 `rate_limited`.** Each client may ask `RATE_LIMIT_PER_MINUTE` questions in any 60 s (default 5) and `RATE_LIMIT_PER_DAY` per UTC day (default 30); `0` turns either off. Over it, `/ask` answers 429 with `code` `rate_limited`, `limit` `minute` or `day`, and `Retry-After` in seconds (to the end of the minute window, or to UTC midnight). A refused try (401, 422, 429) is not counted; every question that passes is, refusals included. The check runs before the model wait, any search or LLM call. It is separate from the daily token budget below, which caps the whole service.

- **Counts in memory only.** A restart or a sleep resets them. Each IP is held only as a keyed hash (HMAC with a random key made at process start), never logged, never written to disk. The log says only `rate limited: per minute` (or `day`). Uvicorn's access lines show `-` in place of the client address (`src/api.py`, `NoClientAddress`).
- **The client IP.** The web page's `/api/ask` route sends the visitor's IP in **`X-ScienceFit-Client-IP`** (from Vercel's `x-forwarded-for` first entry, else `x-real-ip`; only a valid IP is sent). The API uses that header **only when the request also carries a valid `X-API-Secret`**; a direct caller without the secret can't choose its key with it. Otherwise (no valid secret, or no valid IP in the header) today's rule applies: behind Railway's proxy every request comes from the proxy, so the client is the **first entry of `X-Forwarded-For`**, trusted only when `TRUST_FORWARDED_FOR` is on (`true`/`false`; blank → on when `RAILWAY_ENVIRONMENT_NAME` is set), else the socket peer. Neither header's value is ever logged or stored.

**Daily limit: 429.** When the day's token budget (`LLM_DAILY_TOKEN_BUDGET`, UTC day) is spent, or the LLM provider answers 429 with a wait longer than `LLM_MAX_RETRY_WAIT` (its daily quota), `/ask` makes no (further) LLM call and returns HTTP **429**:

```json
{"detail": "Daily limit reached. Try again tomorrow.", "code": "daily_limit"}
```

Clients should not retry it: the web page (`web/`) shows the text and never retries, and Streamlit shows the same text. Refusals (off-topic, nothing relevant) make no LLM call, so they are answered even over the limit.

The budget is counted in the Qdrant collection `usage_daily` (one point per UTC day). Before each LLM call the API **reserves** an upper bound (the prompt at 3 characters per token plus `LLM_MAX_TOKENS`, or 4,096 when that is blank); if it doesn't fit in what is left today, the reply is the 429 above and no LLM call is made. After the call the count is **corrected** to the provider's reported usage (input + output tokens): the unused part is released, all of it when the call failed with no reported usage. Reserve and correct hold a lock from read to write, so many questions at once can't all pass before any is counted. **Fail closed:** if the counter can't be read or written when reserving, `/ask` answers 503 `store_error` and makes no LLM call. A failed correction is logged and leaves the reservation (an upper bound) counted.

```json
{
  "answer": "… [schoenfeld_2017] …",
  "refused": false,
  "sources": [
    {"paper_id": "schoenfeld_2017", "title": "…", "first_author": "…", "year": 2017, "journal": "…",
     "doi": "https://doi.org/…", "design": "meta_analysis", "curated": true, "text_source": "xml",
     "cited": true, "relevance": 0.94, "evidence": "primary", "secondhand_passage": true,
     "chunks": [{"index": 12, "section": "results", "secondhand": false},
                {"index": 4, "section": "introduction", "secondhand": true}]},
    {"paper_id": "jones_2021", "title": "…", "design": "narrative_review", "curated": true, "text_source": "abstract",
     "cited": false, "relevance": 0.71, "evidence": "narrative_review", "secondhand_passage": false,
     "chunks": [{"index": 30, "section": "discussion", "secondhand": true}]}
  ],
  "unverified_citations": [],
  "no_citations": false
}
```

(The papers above are made up for the example.)

| Response field | Meaning |
|---|---|
| `answer` | The answer; a small-talk reply; or a fixed refusal text, which ends with a referral line ("If this is about a health condition, an injury, pain, medication or a diet, please see a doctor or physiotherapist (a registered dietitian for diets).") only when the message has a health cue (condition, injury, pain, medication, diet problem; whoever it is about). `【id】` citations are returned as `[id]`. Sentences the claim check found unsupported are already removed (no note) |
| `refused` | True if the message was sorted off-topic or unsafe, or (sorting off or failed) was short and off-topic, or no passage cleared the relevance threshold (no answering-LLM call was made), or the claim check removed every cited sentence of the answer (trace outcome `refused:claims_unsupported`). Small talk is **not** refused |
| `reply_type` | What kind of reply this is: `answer` (a cited answer), `small_talk` (1-2 sentences from the small model, no sources, no citations: show it as a plain message), or a refusal: `no_evidence`, `off_topic`, `unsafe`. Added with message sorting; the other fields keep their meaning |
| `sources` | One entry per paper sent to the LLM, cited papers first, minus papers cited only in sentences the claim check removed. Empty when refused. `title`, `first_author`, `year`, `journal`, `doi` and `design` are left out when unknown |
| `sources[].text_source` | Where the library's text of this paper comes from: `xml` (publisher full text), `pdf` or `abstract` (no full text or PDF available: the passages are from the abstract). Left out for an index built before the field existed |
| `sources[].cited` | Whether the answer cites this paper |
| `sources[].relevance` | 0 to 1: sigmoid of the reranker logit of the paper's best passage |
| `sources[].evidence` | From the paper's design only, so the same paper gets the same value in every answer: `narrative_review`, `position_stand`, or `primary` (everything else, including meta-analyses, systematic reviews and an unknown design) |
| `sources[].secondhand_passage` | True if the paper is `primary` and at least one passage sent from it has `secondhand` true. Depends on which passages this answer retrieved. Always false for narrative reviews and position stands |
| `sources[].chunks` | Index, section and `secondhand` flag of each passage sent |
| `sources[].chunks[].secondhand` | True if the passage mainly reports other studies' findings, set at ingest: every chunk of a narrative review, and any other chunk (not tables or methods) where sentences citing other studies, not the paper's own work, make up at least half the text. `false` for an index built before the flag existed |
| `unverified_citations` | Citations that aren't retrieved papers: unknown paper IDs and author-style ones like `[Cribb et al.]` |
| `no_citations` | True if the answer wasn't refused but cites none of its sources |

Citations are `[paper_id]` or `(paper_id)`, matched case-insensitively (`(Borde_2015)` counts as `borde_2015`) and reported in lowercase; an escaped `[borde\_2015]` counts too. Brackets that aren't citations (`[P < 0.05]`, `[n = 12]`, `[95% CI …]`) and author-style text in parentheses are ignored.

The UI labels each source "✓ cited" or "retrieved, not cited", adds "narrative review" or "position stand" from `evidence`, or "this passage retells other studies" for a primary source with `secondhand_passage` (nothing otherwise, or when the fields are missing), then "abstract only" when `text_source` is `abstract`, and warns when `no_citations` is true or `unverified_citations` isn't empty.
