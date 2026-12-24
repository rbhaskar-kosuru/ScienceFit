// Error codes the page's own route handlers send to the browser. No upstream detail, URL or header.
export type RouteError =
  | "empty_question"
  | "unauthorized"
  | "starting"
  | "unreachable"
  | "config"
  | "failed"
  | "daily_limit"
  | "too_long"
  | "llm_error"
  | "rate_limited"
  | "rate_limited_day"
  | "busy";

// Same cap as the API (MAX_QUESTION_CHARS): the input stops here and the route checks it again.
export const MAX_QUESTION_CHARS = 1_000;

export type RouteErrorBody = { error: RouteError };

// Same cap as the API (SMALL_TALK_MAX_TURNS): the page's small-talk counter, clamped again by the API.
export const MAX_SMALL_TALK_TURNS = 20;

/** A whole number 0..MAX_SMALL_TALK_TURNS; anything that isn't a finite number is 0. */
export function clampTurns(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return 0;
  return Math.min(Math.max(Math.trunc(value), 0), MAX_SMALL_TALK_TURNS);
}
