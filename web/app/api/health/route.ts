import { cachedHealth, OK_TTL_MS, WAKING_TTL_MS } from "@/lib/server/healthCache";
import { HEALTH_TIMEOUT_MS, readConfig } from "@/lib/server/upstream";

export const dynamic = "force-dynamic";

// Guard 2: Vercel's CDN keeps the reply for the window (per region); browsers must not keep it. `no-store` and
// `private` are avoided in Cache-Control because Vercel's CDN skips responses carrying them.
const BROWSER_CACHE = "public, max-age=0, must-revalidate";

function cacheHeaders(ok: boolean): HeadersInit {
  const seconds = (ok ? OK_TTL_MS : WAKING_TTL_MS) / 1000;
  return { "Cache-Control": BROWSER_CACHE, "Vercel-CDN-Cache-Control": `max-age=${seconds}` };
}

/** 200 when the API can answer; 503 while it sleeps, loads or is unreachable. The API's body isn't forwarded. */
export async function GET(): Promise<Response> {
  const config = readConfig(HEALTH_TIMEOUT_MS);
  if (!config) return Response.json({ error: "config" }, { status: 500, headers: { "Cache-Control": "no-store" } });
  const ok = await cachedHealth(config);
  return Response.json({ status: ok ? "ok" : "waking" }, { status: ok ? 200 : 503, headers: cacheHeaders(ok) });
}
