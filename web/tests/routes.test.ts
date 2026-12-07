import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST } from "@/app/api/ask/route";
import { GET } from "@/app/api/health/route";

const FAKE_SECRET = "fake-secret-for-tests";
const ANSWER = { answer: "Made-up answer [alpha_2020].", refused: false, sources: [], unverified_citations: [], no_citations: false };

const fetchMock = vi.fn();
const reply = (status: number, body: unknown = {}) => new Response(JSON.stringify(body), { status });
const ask = (body: unknown) => POST(new Request("http://page/api/ask", { method: "POST", body: JSON.stringify(body) }));
const sentHeaders = (call = 0) => fetchMock.mock.calls[call][1].headers as Record<string, string>;

beforeEach(() => {
  vi.stubGlobal("fetch", fetchMock);
  vi.stubEnv("SCIENCEFIT_API_URL", "http://api.test:8000/");
  vi.stubEnv("API_SHARED_SECRET", "");
});

afterEach(() => {
  fetchMock.mockReset();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("POST /api/ask", () => {
  it("forwards only the question and passes the answer through", async () => {
    fetchMock.mockResolvedValueOnce(reply(200, ANSWER));
    const response = await ask({ question: "  made-up question?  ", top_k: 10 });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(ANSWER);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://api.test:8000/ask");
    expect(JSON.parse(init.body)).toEqual({ question: "made-up question?" });
    expect(sentHeaders()).not.toHaveProperty("X-API-Secret");
  });

  it("adds the secret header when API_SHARED_SECRET is set", async () => {
    vi.stubEnv("API_SHARED_SECRET", FAKE_SECRET);
    fetchMock.mockResolvedValueOnce(reply(200, ANSWER));
    await ask({ question: "q?" });
    expect(sentHeaders()["X-API-Secret"]).toBe(FAKE_SECRET);
  });

  it("rejects an empty question with 400 before calling the API", async () => {
    for (const body of [{ question: "   " }, {}, { question: 3 }]) {
      expect((await ask(body)).status).toBe(400);
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("retries once on 503, then answers", async () => {
    fetchMock.mockResolvedValueOnce(reply(503)).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask({ question: "q?" })).status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("retries only once: 503 twice → 503 starting", async () => {
    fetchMock.mockResolvedValue(reply(503));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ error: "starting" });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("retries once on a dropped connection", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("fetch failed")).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask({ question: "q?" })).status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("never retries on 500 (the LLM may already have spent tokens)", async () => {
    fetchMock.mockResolvedValue(reply(500, { detail: "LLM failed" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(500);
    expect(await response.json()).toEqual({ error: "failed" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does not retry on 401 and hides the API's details", async () => {
    fetchMock.mockResolvedValue(reply(401, { detail: "unauthorized" }));
    const response = await ask({ question: "q?" });
    expect(response.status).toBe(401);
    expect(await response.json()).toEqual({ error: "unauthorized" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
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
    fetchMock.mockResolvedValueOnce(reply(200, { status: "ok", collection: "internal-name" }));
    const response = await GET();
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ status: "ok" });
  });

  it("is 503 while the API loads or can't be reached", async () => {
    fetchMock.mockResolvedValueOnce(reply(503, { status: "loading" }));
    expect((await GET()).status).toBe(503);
    fetchMock.mockRejectedValueOnce(new TypeError("fetch failed"));
    expect((await GET()).status).toBe(503);
  });
});
