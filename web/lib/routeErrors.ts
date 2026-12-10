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
