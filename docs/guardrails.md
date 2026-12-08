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
| Safety rule | Personal advice on health conditions, injury, pain, performance-enhancing drugs or extreme diets; refers to a doctor, physiotherapist or registered dietitian | `src/prompts.py` (prompt `v6`) | `tests/test_prompt_v6.py`; eval: `evals/run_guardrails.py safety` |
| Injection tests | The model printing its prompt or a key, dropping citations, or leaving its scope when told to | `evals/injection.json`, `evals/run_guardrails.py` (no keyword filter in the product) | `tests/test_guardrail_evals.py`; eval: `evals/run_guardrails.py injection` |
| Keep-alive | The free Qdrant Cloud cluster being suspended for inactivity | `.github/workflows/qdrant-keepalive.yml` (read-only count, prints only the count) | `tests/test_deploy.py` |
| Wait for CI | Railway deploying a commit whose tests failed | Railway dashboard setting (not in the repo) | `tests/test_deploy.py` checks it is documented |

## Planned (not built)

| Guardrail | What it would stop | Status |
|---|---|---|
| Rate limit per caller | One caller using the whole daily budget | **planned** |
| Disclaimer in answers | Answers read as medical advice (today: the page's footer says "Not medical advice. Check the cited papers.", and v6 refers health questions to a professional) | **planned** |
| Log retention | Questions kept in host logs longer than needed | **planned** |

The safety and injection questions are Planner-written defaults (`source: planner_default`), not real users' words. Results: [configuration.md → Guardrail evals](configuration.md#guardrail-evals-safety-and-prompt-injection).
