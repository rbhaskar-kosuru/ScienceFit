import "server-only";

// Server-side calls from the route handlers to the FastAPI server. The secret and the API URL
// live only here (server env vars, never NEXT_PUBLIC_). Errors never carry the URL or headers.

export const ASK_TIMEOUT_MS = 70_000; // the API waits up to MODEL_READY_WAIT (60 s) for its models
export const HEALTH_TIMEOUT_MS = 5_000;
// Worst case per question: one health check + two /ask tries = 5 + 70 + 70 = 145 s, under the route's maxDuration.
const RETRY_STATUSES = new Set([502, 503]);

export type UpstreamConfig = {
  baseUrl: string;
  secret: string;
  timeoutMs: number;
};

/** An HTTP response from the API, "unreachable" (dropped connection, DNS, refused) or "timeout" (no reply in time). */
export type UpstreamResult =
  | { kind: "response"; status: number; body: unknown }
  | { kind: "unreachable" }
  | { kind: "timeout" };

export function readConfig(timeoutMs: number): UpstreamConfig | null {
  const baseUrl = (process.env.SCIENCEFIT_API_URL ?? "").trim().replace(/\/+$/, "");
  if (!baseUrl) return null;
  return { baseUrl, secret: (process.env.API_SHARED_SECRET ?? "").trim(), timeoutMs };
}

async function readBody(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

async function callOnce(path: string, init: RequestInit, config: UpstreamConfig): Promise<UpstreamResult> {
  try {
    const response = await fetch(`${config.baseUrl}${path}`, {
      ...init,
      cache: "no-store",
      signal: AbortSignal.timeout(config.timeoutMs),
    });
    return { kind: "response", status: response.status, body: await readBody(response) };
  } catch (error) {
    const timedOut = error instanceof Error && error.name === "TimeoutError";
    return { kind: timedOut ? "timeout" : "unreachable" };
  }
}

/**
 * Retry once on 502, 503 or a dropped connection. A timeout is retried only if the API was asleep or loading
 * before the question (the first try may have spent the time waking it); otherwise the LLM may already be
 * answering, and a second try would spend its tokens twice. Never on 500, 401, 422 or 429 (daily limit).
 */
function shouldRetry(result: UpstreamResult, wasAsleep: boolean): boolean {
  if (result.kind === "timeout") return wasAsleep;
  return result.kind === "unreachable" || RETRY_STATUSES.has(result.status);
}

/** POST /ask with only {question}; `wasAsleep` comes from a health check made just before. */
export async function askUpstream(question: string, config: UpstreamConfig, wasAsleep: boolean): Promise<UpstreamResult> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (config.secret) headers["X-API-Secret"] = config.secret;
  const init: RequestInit = { method: "POST", headers, body: JSON.stringify({ question }) };
  const first = await callOnce("/ask", init, config);
  if (!shouldRetry(first, wasAsleep)) return first;
  return callOnce("/ask", init, config);
}

/** True unless /health answers 200 within HEALTH_TIMEOUT_MS: the API is asleep, loading or unreachable. */
export async function apiWasAsleep(config: UpstreamConfig): Promise<boolean> {
  const result = await healthUpstream({ ...config, timeoutMs: HEALTH_TIMEOUT_MS });
  return !(result.kind === "response" && result.status === 200);
}

export async function healthUpstream(config: UpstreamConfig): Promise<UpstreamResult> {
  return callOnce("/health", { method: "GET" }, config);
}
