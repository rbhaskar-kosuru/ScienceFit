import { apiWasAsleep, askUpstream, ASK_TIMEOUT_MS, readConfig, type UpstreamResult } from "@/lib/server/upstream";
import { MAX_QUESTION_CHARS, type RouteError } from "@/lib/routeErrors";

export const dynamic = "force-dynamic";
// Vercel function limit (Hobby allows up to 300 s): a 5 s health check + two 70 s tries fit.
export const maxDuration = 150;

function fail(error: RouteError, status: number): Response {
  return Response.json({ error }, { status });
}

async function readQuestion(request: Request): Promise<string> {
  try {
    const body: unknown = await request.json();
    const question = (body as { question?: unknown })?.question;
    return typeof question === "string" ? question.trim() : "";
  } catch {
    return "";
  }
}

function isTooLong(body: unknown): boolean {
  return (body as { code?: unknown } | null)?.code === "question_too_long";
}

function toResponse(result: UpstreamResult): Response {
  if (result.kind !== "response") return fail("unreachable", 502);
  if (result.status === 200) return Response.json(result.body);
  if (result.status === 401) return fail("unauthorized", 401);
  if (result.status === 429) return fail("daily_limit", 429);
  if (result.status === 422 && isTooLong(result.body)) return fail("too_long", 422);
  if (result.status === 502 || result.status === 503) return fail("starting", 503);
  return fail("failed", result.status === 500 ? 500 : 502);
}

export async function POST(request: Request): Promise<Response> {
  const question = await readQuestion(request);
  if (!question) return fail("empty_question", 400);
  if (question.length > MAX_QUESTION_CHARS) return fail("too_long", 422);
  const config = readConfig(ASK_TIMEOUT_MS);
  if (!config) return fail("config", 500);
  const wasAsleep = await apiWasAsleep(config);
  return toResponse(await askUpstream(question, config, wasAsleep));
}
