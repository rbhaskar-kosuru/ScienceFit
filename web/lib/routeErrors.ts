// Error codes the page's own route handlers send to the browser. No upstream detail, URL or header.
export type RouteError =
  | "empty_question"
  | "unauthorized"
  | "starting"
  | "unreachable"
  | "config"
  | "failed"
  | "daily_limit";

export type RouteErrorBody = { error: RouteError };
