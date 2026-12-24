import { cachedHealth } from "@/lib/server/healthCache";
import {
  apiCode, askUpstream, ASK_TIMEOUT_MS, readConfig, visitorIp, type UpstreamResult,
} from "@/lib/server/upstream";
import { clampTurns, MAX_QUESTION_CHARS, type RouteError } from "@/lib/routeErrors";

export const dynamic = "force-dynamic";
// Vercel function limit (Hobby allows up to 300 s): a 5 s health check + two 70 s tries fit.
export const maxDuration = 150;

function fail(error: RouteError, status: number): Response {
  return Response.json({ error }, { status });
}

type Asked = { question: string; smallTalkTurns: number };

/** The question and the page's small-talk counter (a whole number 0..MAX_SMALL_TALK_TURNS; anything else is 0). */
async function readQuestion(request: Request): Promise<Asked> {
  try {
    const body = (await request.json()) as { question?: unknown; small_talk_turns?: unknown } | null;
    const question = typeof body?.question === "string" ? body.question.trim() : "";
    return { question, smallTalkTurns: clampTurns(body?.small_talk_turns) };
  } catch {
    return { question: "", smallTalkTurns: 0 };
  }
}

/** 429: the per-client rate limit (per minute or per day) or the service's daily token budget. */
function limitError(body: unknown): RouteError {
  if (apiCode(body) !== "rate_limited") return "daily_limit";
  return (body as { limit?: unknown }).limit === "day" ? "rate_limited_day" : "rate_limited";
}

/** 502/503 with an API error code is a real failure or busy; without one the API is asleep or loading. */
function unavailable(body: unknown): Response {
  const code = apiCode(body);
  if (code === "busy") return fail("busy", 503);
  if (code === "llm_error") return fail("llm_error", 502);
  if (code === "store_error" || code === "internal_error") return fail("failed", 502);
  return fail("starting", 503);
}

function toResponse(result: UpstreamResult): Response {
  if (result.kind !== "response") return fail("unreachable", 502);
  if (result.status === 200) return Response.json(result.body);
  if (result.status === 401) return fail("unauthorized", 401);
  if (result.status === 429) return fail(limitError(result.body), 429);
  if (result.status === 422 && apiCode(result.body) === "question_too_long") return fail("too_long", 422);
  if (result.status === 502 || result.status === 503) return unavailable(result.body);
  return fail("failed", result.status === 500 ? 500 : 502);
}

export async function POST(request: Request): Promise<Response> {
  const { question, smallTalkTurns } = await readQuestion(request);
  if (!question) return fail("empty_question", 400);
  if (question.length > MAX_QUESTION_CHARS) return fail("too_long", 422);
  const config = readConfig(ASK_TIMEOUT_MS);
  if (!config) return fail("config", 500);
  // Shares guard 1's answer: an "ok" under 30 s old skips the API's /health (one call instead of two).
  const wasAsleep = !(await cachedHealth(config));
  return toResponse(await askUpstream(question, config, wasAsleep, visitorIp(request.headers), smallTalkTurns));
}
