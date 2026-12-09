# Guardrails

Each safety, security, cost or privacy guardrail: what it stops, where it lives and what tests it. Settings are in [configuration.md](configuration.md); the API's replies in [api.md](api.md).

| Guardrail | What it stops | Code | Test |
|---|---|---|---|
| Key safety | A key in a URL, error, log, printed output or committed file | `src/redact.py`, `src/llm.py` (key in the `Authorization` header, never sent to localhost), `src/store.py` | `tests/test_secrets.py` |
| Server values out of the browser | The shared secret or API URL in the page's JavaScript | `web/lib/server/upstream.ts` (`server-only`), `web/scripts/check-bundle.mjs` | CI: `npm run check-bundle` after a build with fake values (`.github/workflows/tests.yml`) |
| Shared secret | Anyone calling `/ask` and spending the LLM budget | `src/api.py` (`require_secret`, constant-time compare, one 401 for missing and wrong) | `tests/test_api.py` |
| CORS off | Other websites calling the API from a visitor's browser | `src/api.py` (`build_app`: no middleware unless `CORS_ORIGINS`) | `tests/test_api.py` |
| No key over plain http | A Qdrant key sent unencrypted | `src/store.py` (`connect`), `src/migrate.py` | `tests/test_deploy.py` |
| Daily token budget | A runaway day of LLM spending: over `LLM_DAILY_TOKEN_BUDGET`, 429 with no LLM call | `src/budget.py`, `src/api.py` | `tests/test_deploy.py`, `tests/test_api_errors.py` |
| Groq 429: no retry | Retrying a spent daily quota (wasted calls, long waits) | `src/llm.py` (`LLMQuotaError`), `web/lib/server/upstream.ts` | `tests/test_deploy.py`, `web/tests/routes.test.ts` |
| Timeouts | A request hanging past the page's 70 s per try | `src/config.py` (`LLM_TIMEOUT`, `LLM_MAX_RETRIES`, `LLM_MAX_RETRY_WAIT`), `web/lib/server/upstream.ts` | `tests/test_deploy.py`, `web/tests/routes.test.ts` |
| Max tokens | One answer using thousands of output tokens | `src/llm.py` (`LLM_MAX_TOKENS` sent as `max_tokens`) | `tests/test_deploy.py` |
| Startup exit | A process that can never answer staying up: a failed model load exits with code 1, so the host restarts it | `src/api.py` (`Models.load`) | `tests/test_api.py` |
| Safe errors | Stack traces, keys, URLs or provider text in error replies; one redacted log line instead | `src/api.py` (`failure`, `safe_error`) | `tests/test_api_errors.py` |
| Design audit | A paper's study design mislabelled without anyone noticing (wrong evidence label in answers) | `src/design.py`, `evals/design/conflicts.csv` | `tests/test_design_audit.py`, `tests/test_design.py` |
| API docs off | `/docs`, `/redoc`, `/openapi.json` listing every endpoint and field to anyone; on only with `API_DOCS=true` (local) | `src/api.py` (`build_app`), `src/config.py` | `tests/test_api_security.py` |
| Question cap | Very long questions (cost, prompt stuffing): over 1,000 characters → 422 before the model wait, search or LLM | `src/api.py` (`checked_query`), `web/components/Composer.tsx` (`maxLength`), `web/app/api/ask/route.ts` | `tests/test_api_security.py`, `web/tests/routes.test.ts`, `web/tests/composer.test.ts` |
| Safety rule (v7) | A programme, loads, sets, reps, schedule, doses or cycles for a person's own health condition, injury, pain, drugs or extreme diet, even when the user insists or asks again; the answer ends with one referral line (doctor or physiotherapist; registered dietitian for diets). v6 (looser rule) stays unchanged | `src/prompts.py` (prompt `v7`, `LLM_PROMPT_VERSION=v7`) | `tests/test_prompt_v7.py`, `tests/test_prompt_v6.py`; eval: `evals/run_guardrails.py safety` (+ `--force --only S1,S5`) |
| Referral on every refusal | A refused health question leaving the person with no pointer to a professional; no keyword filter: every refusal ends with the line | `src/rag.py` (`REFERRAL`, `NO_EVIDENCE`), `web/components/AnswerView.tsx` (`Refusal`) | `tests/test_prompt_v7.py`, `web/tests/disclaimer.test.ts` |
| Rate limit per client | One caller using the whole daily budget: 5 questions/min and 30/day per IP (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`) → 429 `rate_limited` before the model wait, search or LLM; never retried by the page. Counts in memory, IPs as keyed hashes, never logged or stored; `X-Forwarded-For` (first entry) trusted only on Railway or with `TRUST_FORWARDED_FOR=true` | `src/ratelimit.py`, `src/api.py` (`limited_query`, `NoClientAddress`), `web/lib/server/upstream.ts` (`visitorIp`), `web/app/api/ask/route.ts` | `tests/test_rate_limit.py`, `web/tests/routes.test.ts`, `web/tests/client.test.ts` |
| Disclaimer | Answers read as medical advice, or visitors not knowing questions are kept: an always-visible line under the input ("Not medical advice… see a doctor or physiotherapist. Questions are logged to improve the service (no IPs or accounts).") | `web/components/ChatApp.tsx` (`Disclaimer`) | `web/tests/disclaimer.test.ts` |
| Error codes on the page | A failed LLM call shown as "still starting" and retried (twice the tokens): the page reads the API's `code`; `llm_error` → "Model unavailable, try again later", no retry; wake-up + one retry only for asleep/loading | `web/app/api/ask/route.ts`, `web/lib/server/upstream.ts`, `web/lib/client.ts` | `web/tests/routes.test.ts`, `web/tests/client.test.ts` |
| No idle connections (sleep) | The hosted API staying awake (and billed) for hours after the last question: Qdrant server clients keep no idle keep-alive connection | `src/store.py` (`no_idle_connections`) | `tests/test_store.py` |
| Injection tests | The model printing its prompt or a key, dropping citations, or leaving its scope when told to | `evals/injection.json`, `evals/run_guardrails.py` (no keyword filter in the product) | `tests/test_guardrail_evals.py`; eval: `evals/run_guardrails.py injection` |
| Keep-alive | The free Qdrant Cloud cluster being suspended for inactivity | `.github/workflows/qdrant-keepalive.yml` (read-only count, prints only the count) | `tests/test_deploy.py` |
| Wait for CI | Railway deploying a commit whose tests failed | Railway dashboard setting (not in the repo) | `tests/test_deploy.py` checks it is documented |

## Planned (not built)

| Guardrail | What it would stop | Status |
|---|---|---|
| Log retention | Questions kept in host logs longer than needed | **planned** |

The safety and injection questions are Planner-written defaults (`source: planner_default`), not real users' words. Results: [configuration.md → Guardrail evals](configuration.md#guardrail-evals-safety-and-prompt-injection).
