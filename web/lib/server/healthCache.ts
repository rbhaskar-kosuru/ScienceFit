import "server-only";
import { healthUpstream, HEALTH_TIMEOUT_MS, type UpstreamConfig } from "./upstream";

// Guard 1: the last /health answer from the API, kept in this function instance's memory so a flood of
// /api/health (any query string) or questions reaches the API at most once per window. Per instance:
// each Vercel function instance (and region) keeps its own copy.

export const OK_TTL_MS = 30_000;
// "waking" is kept shorter so the page's 3 s poll sees the API come up within a few seconds.
export const WAKING_TTL_MS = 5_000;

type Entry = { askedAt: number; answer: Promise<boolean>; ok: boolean | null };

let last: Entry | null = null;

function isFresh(entry: Entry | null, now: number): entry is Entry {
  if (!entry) return false;
  if (entry.ok === null) return true; // still waiting for the API: share that call
  return now - entry.askedAt < (entry.ok ? OK_TTL_MS : WAKING_TTL_MS);
}

async function askApi(config: UpstreamConfig): Promise<boolean> {
  const result = await healthUpstream({ ...config, timeoutMs: HEALTH_TIMEOUT_MS });
  return result.kind === "response" && result.status === 200;
}

/** True when the API answers /health with 200; reuses an answer younger than the window. */
export async function cachedHealth(config: UpstreamConfig, now: number = Date.now()): Promise<boolean> {
  if (isFresh(last, now)) return last.answer;
  const entry: Entry = { askedAt: now, answer: askApi(config), ok: null };
  last = entry;
  entry.ok = await entry.answer;
  return entry.ok;
}

/** Tests only: forget the last answer. */
export function resetHealthCache(): void {
  last = null;
}
