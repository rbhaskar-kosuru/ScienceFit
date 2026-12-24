import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST } from "@/app/api/ask/route";
import { GET } from "@/app/api/health/route";
import { resetHealthCache } from "@/lib/server/healthCache";

const FAKE_SECRET = "fake-secret-for-tests";
const ANSWER = { answer: "Made-up answer [alpha_2020].", refused: false, sources: [], unverified_citations: [], no_citations: false };

// fetch routes by path: /health → healthMock (the route's check before asking), anything else → askMock.
const fetchMock = vi.fn();
const healthMock = vi.fn();
const askMock = vi.fn();
const reply = (status: number, body: unknown = {}) => new Response(JSON.stringify(body), { status });
const timeout = () => new DOMException("The operation was aborted due to timeout", "TimeoutError");
const ask = (body: unknown) => POST(new Request("http://page/api/ask", { method: "POST", body: JSON.stringify(body) }));
const sentHeaders = (call = 0) => askMock.mock.calls[call][1].headers as Record<string, string>;

beforeEach(() => {
  resetHealthCache();
  healthMock.mockResolvedValue(reply(200, { status: "ok" }));
  fetchMock.mockImplementation((url: string, init: RequestInit) =>
    String(url).endsWith("/health") ? healthMock(url, init) : askMock(url, init),
  );
  vi.stubGlobal("fetch", fetchMock);
  vi.stubEnv("SCIENCEFIT_API_URL", "http://api.test:8000/");
  vi.stubEnv("API_SHARED_SECRET", "");
});

afterEach(() => {
  fetchMock.mockReset();
  healthMock.mockReset();
  askMock.mockReset();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("POST /api/ask", () => {
  it("forwards only the question and the small-talk count, and passes the answer through", async () => {
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    const response = await ask({ question: "  made-up question?  ", top_k: 10 });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(ANSWER);
    const [url, init] = askMock.mock.calls[0];
    expect(url).toBe("http://api.test:8000/ask");
    expect(JSON.parse(init.body)).toEqual({ question: "made-up question?", small_talk_turns: 0 });
    expect(sentHeaders()).not.toHaveProperty("X-API-Secret");
  });

  it.each([
    [2, 2], [-1, 0], [99, 20], [2.7, 2], ["3", 0], [null, 0],
  ])("clamps the small-talk count %s to %s before forwarding it", async (sent, forwarded) => {
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    await ask({ question: "hi", small_talk_turns: sent });
    expect(JSON.parse(askMock.mock.calls[0][1].body)).toEqual({ question: "hi", small_talk_turns: forwarded });
  });

  it("adds the secret header when API_SHARED_SECRET is set", async () => {
    vi.stubEnv("API_SHARED_SECRET", FAKE_SECRET);
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    await ask({ question: "q?" });
    expect(sentHeaders()["X-API-Secret"]).toBe(FAKE_SECRET);
  });

  it("rejects an empty question with 400 before calling the API", async () => {
    for (const body of [{ question: "   " }, {}, { question: 3 }]) {
      expect((await ask(body)).status).toBe(400);
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("rejects a question over 1,000 characters with 422 too_long before calling the API", async () => {
    const response = await ask({ question: "x".repeat(1_001) });
    expect(response.status).toBe(422);
    expect(await response.json()).toEqual({ error: "too_long" });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("passes a question of exactly 1,000 characters on", async () => {
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask({ question: "x".repeat(1_000) })).status).toBe(200);
  });

  it("maps the API's question_too_long 422 to too_long and never retries it", async () => {
    askMock.mockResolvedValue(reply(422, { detail: "Questions are limited to 1,000 characters.", code: "question_too_long" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(422);
    expect(await response.json()).toEqual({ error: "too_long" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("retries once on 503, then answers", async () => {
    askMock.mockResolvedValueOnce(reply(503)).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask({ question: "q?" })).status).toBe(200);
    expect(askMock).toHaveBeenCalledTimes(2);
  });

  it("retries only once: 503 twice → 503 starting", async () => {
    askMock.mockResolvedValue(reply(503));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ error: "starting" });
    expect(askMock).toHaveBeenCalledTimes(2);
  });

  it("retries once on a dropped connection", async () => {
    askMock.mockRejectedValueOnce(new TypeError("fetch failed")).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask({ question: "q?" })).status).toBe(200);
    expect(askMock).toHaveBeenCalledTimes(2);
  });

  it("never retries on 500 (the LLM may already have spent tokens)", async () => {
    askMock.mockResolvedValue(reply(500, { detail: "LLM failed" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(500);
    expect(await response.json()).toEqual({ error: "failed" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("does not retry on 401 and hides the API's details", async () => {
    askMock.mockResolvedValue(reply(401, { detail: "unauthorized" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(401);
    expect(await response.json()).toEqual({ error: "unauthorized" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("checks /health before asking", async () => {
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    await ask({ question: "q?" });
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual(["http://api.test:8000/health", "http://api.test:8000/ask"]);
  });

  it("never retries the daily limit and returns the daily_limit code", async () => {
    askMock.mockResolvedValue(reply(429, { detail: "Daily limit reached. Try again tomorrow.", code: "daily_limit" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(429);
    expect(await response.json()).toEqual({ error: "daily_limit" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("never retries llm_error (the API already retried) and returns llm_error", async () => {
    askMock.mockResolvedValue(reply(502, { detail: "The language model is unavailable. Try again shortly.", code: "llm_error" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(502);
    expect(await response.json()).toEqual({ error: "llm_error" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("never retries store_error and reports a plain failure, not 'starting'", async () => {
    askMock.mockResolvedValue(reply(503, { detail: "The paper index is unavailable. Try again shortly.", code: "store_error" }));
    const response = await ask({ question: "q?" });
    expect(await response.json()).toEqual({ error: "failed" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("retries the loading 503 (no API code) once", async () => {
    askMock.mockResolvedValueOnce(reply(503, { detail: "models not ready" })).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask({ question: "q?" })).status).toBe(200);
    expect(askMock).toHaveBeenCalledTimes(2);
  });

  it("never retries the per-minute rate limit and returns rate_limited", async () => {
    askMock.mockResolvedValue(reply(429, { detail: "x", code: "rate_limited", limit: "minute" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(429);
    expect(await response.json()).toEqual({ error: "rate_limited" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("returns rate_limited_day for the per-client daily limit, without a retry", async () => {
    askMock.mockResolvedValue(reply(429, { detail: "x", code: "rate_limited", limit: "day" }));
    expect(await (await ask({ question: "q?" })).json()).toEqual({ error: "rate_limited_day" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("sends the visitor's IP (first x-forwarded-for entry) as X-ScienceFit-Client-IP, not X-Forwarded-For", async () => {
    vi.stubEnv("API_SHARED_SECRET", FAKE_SECRET);
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    await POST(new Request("http://page/api/ask", {
      method: "POST", body: JSON.stringify({ question: "q?" }),
      headers: { "x-forwarded-for": "203.0.113.7, 10.0.0.1" },
    }));
    expect(sentHeaders()["X-ScienceFit-Client-IP"]).toBe("203.0.113.7");
    expect(sentHeaders()["X-API-Secret"]).toBe(FAKE_SECRET);
    expect(sentHeaders()).not.toHaveProperty("X-Forwarded-For");
  });

  it("returns busy for the API's 503 busy, without a retry", async () => {
    askMock.mockResolvedValue(reply(503, { detail: "ScienceFit is busy, try again in a moment.", code: "busy" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ error: "busy" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("falls back to x-real-ip and sends nothing that is not an IP", async () => {
    askMock.mockResolvedValue(reply(200, ANSWER));
    const post = (headers: Record<string, string>) =>
      POST(new Request("http://page/api/ask", { method: "POST", body: JSON.stringify({ question: "q?" }), headers }));
    await post({ "x-forwarded-for": "not-an-ip", "x-real-ip": "2001:db8::1" });
    expect(sentHeaders(0)["X-ScienceFit-Client-IP"]).toBe("2001:db8::1");
    await post({ "x-forwarded-for": "1.2.3.4.5 <script>" });
    expect(sentHeaders(1)).not.toHaveProperty("X-ScienceFit-Client-IP");
  });

  it("never retries a 422", async () => {
    askMock.mockResolvedValue(reply(422, { detail: [] }));
    expect((await ask({ question: "q?" })).status).toBe(502);
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("does not retry a timeout when the API was awake before the question", async () => {
    askMock.mockRejectedValue(timeout());
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(502);
    expect(await response.json()).toEqual({ error: "unreachable" });
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("retries a timeout once when the API was loading before the question", async () => {
    healthMock.mockResolvedValue(reply(503, { status: "loading" }));
    askMock.mockRejectedValueOnce(timeout()).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask({ question: "q?" })).status).toBe(200);
    expect(askMock).toHaveBeenCalledTimes(2);
  });

  it("retries a timeout once when the health check itself timed out (asleep)", async () => {
    healthMock.mockRejectedValue(timeout());
    askMock.mockRejectedValue(timeout());
    expect((await ask({ question: "q?" })).status).toBe(502);
    expect(askMock).toHaveBeenCalledTimes(2);
  });

  it("allows a 150 s function on Vercel", async () => {
    const route = await import("@/app/api/ask/route");
    expect(route.maxDuration).toBe(150);
  });

  it("returns a config error without a URL when SCIENCEFIT_API_URL is missing", async () => {
    vi.stubEnv("SCIENCEFIT_API_URL", "");
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(500);
    expect(await response.json()).toEqual({ error: "config" });
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("GET /api/health", () => {
  it("is 200 when the API is healthy and doesn't forward its body", async () => {
    healthMock.mockResolvedValueOnce(reply(200, { status: "ok", collection: "internal-name" }));
    const response = await GET();
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ status: "ok" });
  });

  it("is 503 while the API loads or can't be reached", async () => {
    healthMock.mockResolvedValueOnce(reply(503, { status: "loading" }));
    expect((await GET()).status).toBe(503);
    resetHealthCache();
    healthMock.mockRejectedValueOnce(new TypeError("fetch failed"));
    expect((await GET()).status).toBe(503);
  });
});
