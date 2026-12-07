import { healthUpstream, HEALTH_TIMEOUT_MS, readConfig } from "@/lib/server/upstream";

export const dynamic = "force-dynamic";

/** 200 when the API can answer; 503 while it sleeps, loads or is unreachable. The API's body isn't forwarded. */
export async function GET(): Promise<Response> {
  const config = readConfig(HEALTH_TIMEOUT_MS);
  if (!config) return Response.json({ error: "config" }, { status: 500 });
  const result = await healthUpstream(config);
  const ok = result.kind === "response" && result.status === 200;
  return Response.json({ status: ok ? "ok" : "waking" }, { status: ok ? 200 : 503 });
}
