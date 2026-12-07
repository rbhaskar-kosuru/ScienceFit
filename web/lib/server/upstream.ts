import "server-only";

// Server-side calls from the route handlers to the FastAPI server. The secret and the API URL
// live only here (server env vars, never NEXT_PUBLIC_). Errors never carry the URL or headers.

export const ASK_TIMEOUT_MS = 70_000; // the API waits up to MODEL_READY_WAIT (60 s) for its models
export const HEALTH_TIMEOUT_MS = 5_000;
const RETRY_STATUSES = new Set([502, 503]);

export type UpstreamConfig = {
  baseUrl: string;
  secret: string;
  timeoutMs: number;
};

/** An HTTP response from the API, or "unreachable" (dropped connection or timeout). */
export type UpstreamResult = { kind: "response"; status: number; body: unknown } | { kind: "unreachable" };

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
  } catch {
    return { kind: "unreachable" };
  }
}

function shouldRetry(result: UpstreamResult): boolean {
  return result.kind === "unreachable" || RETRY_STATUSES.has(result.status);
}

/** POST /ask with only {question}. Retries once on 502, 503 or unreachable; never on 500 (would spend LLM tokens twice). */
export async function askUpstream(question: string, config: UpstreamConfig): Promise<UpstreamResult> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (config.secret) headers["X-API-Secret"] = config.secret;
  const init: RequestInit = { method: "POST", headers, body: JSON.stringify({ question }) };
  const first = await callOnce("/ask", init, config);
  if (!shouldRetry(first)) return first;
  return callOnce("/ask", init, config);
}

export async function healthUpstream(config: UpstreamConfig): Promise<UpstreamResult> {
  return callOnce("/health", { method: "GET" }, config);
}
