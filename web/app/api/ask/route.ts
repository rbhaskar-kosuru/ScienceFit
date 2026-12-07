import { askUpstream, ASK_TIMEOUT_MS, readConfig, type UpstreamResult } from "@/lib/server/upstream";
import type { RouteError } from "@/lib/routeErrors";

export const dynamic = "force-dynamic";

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

function toResponse(result: UpstreamResult): Response {
  if (result.kind === "unreachable") return fail("unreachable", 502);
  if (result.status === 200) return Response.json(result.body);
  if (result.status === 401) return fail("unauthorized", 401);
  if (result.status === 502 || result.status === 503) return fail("starting", 503);
  return fail("failed", result.status === 500 ? 500 : 502);
}

export async function POST(request: Request): Promise<Response> {
  const question = await readQuestion(request);
  if (!question) return fail("empty_question", 400);
  const config = readConfig(ASK_TIMEOUT_MS);
  if (!config) return fail("config", 500);
  return toResponse(await askUpstream(question, config));
}
