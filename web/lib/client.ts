// Browser-side calls. The browser only talks to this page's own route handlers (/api/health, /api/ask).
import type { RouteError } from "./routeErrors";
import type { AskResponse } from "./types";

export const HEALTH_POLL_MS = 3_000;
export const HEALTH_GIVE_UP_MS = 70_000;
const HEALTH_REQUEST_MS = 8_000;
// The route checks /health (5 s), then may try the API twice (70 s each): up to its maxDuration of 150 s.
const ASK_REQUEST_MS = 160_000;

export type WakeResult = "ok" | "config" | "timeout";
export type AskResult = { kind: "answer"; data: AskResponse } | { kind: "error"; error: RouteError };

export const MESSAGES = {
  setup: "ScienceFit isn't set up correctly. Try again later.",
  starting: "ScienceFit is still starting. Try again in a minute.",
  failed: "Couldn't get an answer. Try again.",
  wakeTimeout: "ScienceFit didn't wake up in time. Try again in a minute.",
  dailyLimit: "Daily limit reached. Try again tomorrow.",
  tooLong: "Questions are limited to 1,000 characters.",
  llmError: "Model unavailable, try again later.",
  rateLimited: "You've asked a lot of questions; try again in a minute.",
  rateLimitedDay: "Daily limit reached; try again tomorrow.",
  busy: "ScienceFit is busy, try again in a moment.",
};

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function healthStatus(): Promise<number> {
  try {
    const response = await fetch("/api/health", { cache: "no-store", signal: AbortSignal.timeout(HEALTH_REQUEST_MS) });
    return response.status;
  } catch {
    return 0;
  }
}

/** Polls /api/health every ~3 s until 200; calls onWaiting once the first check fails. Gives up after ~70 s. */
export async function waitForHealth(onWaiting: () => void): Promise<WakeResult> {
  const deadline = Date.now() + HEALTH_GIVE_UP_MS;
  let first = true;
  while (Date.now() < deadline) {
    const status = await healthStatus();
    if (status === 200) return "ok";
    if (status === 500) return "config";
    if (first) onWaiting();
    first = false;
    await sleep(HEALTH_POLL_MS);
  }
  return "timeout";
}

async function errorCode(response: Response): Promise<RouteError> {
  try {
    const body = (await response.json()) as { error?: RouteError };
    return body.error ?? "failed";
  } catch {
    return "failed";
  }
}

/** `smallTalkTurns`: small-talk replies in a row before this question (a count only; no conversation text). */
export async function askQuestion(question: string, smallTalkTurns = 0): Promise<AskResult> {
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, small_talk_turns: smallTalkTurns }),
      signal: AbortSignal.timeout(ASK_REQUEST_MS),
    });
    if (response.ok) return { kind: "answer", data: (await response.json()) as AskResponse };
    return { kind: "error", error: await errorCode(response) };
  } catch {
    return { kind: "error", error: "unreachable" };
  }
}

/** Friendly text for a failed question: no raw errors or URLs. The page never retries a question itself. */
export function errorMessage(error: RouteError): string {
  if (error === "unauthorized" || error === "config") return MESSAGES.setup;
  if (error === "starting") return MESSAGES.starting;
  if (error === "daily_limit") return MESSAGES.dailyLimit;
  if (error === "too_long") return MESSAGES.tooLong;
  if (error === "llm_error") return MESSAGES.llmError;
  if (error === "rate_limited") return MESSAGES.rateLimited;
  if (error === "rate_limited_day") return MESSAGES.rateLimitedDay;
  if (error === "busy") return MESSAGES.busy;
  return MESSAGES.failed;
}

/** After these the API may have gone to sleep: wake it again before the next question. Not after llm_error, a
 * limit or busy: the API is awake. */
export function needsWake(error: RouteError): boolean {
  return error === "starting" || error === "unreachable";
}
