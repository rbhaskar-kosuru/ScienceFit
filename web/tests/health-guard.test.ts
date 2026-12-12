import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST } from "@/app/api/ask/route";
import { GET } from "@/app/api/health/route";
import { resetHealthCache } from "@/lib/server/healthCache";

// Guards 1 and 2 (health throttle and CDN cache headers) and the /api/ask skip. fetch routes by path.
const healthMock = vi.fn();
const askMock = vi.fn();
const reply = (status: number, body: unknown = {}) => new Response(JSON.stringify(body), { status });
const timeout = () => new DOMException("The operation was aborted due to timeout", "TimeoutError");
const ANSWER = { answer: "Made-up answer.", refused: false, sources: [], unverified_citations: [], no_citations: false };
// Next passes the request; the route ignores it, so any query string shares one cached answer.
const getHealth = (url = "http://page/api/health") => (GET as (request: Request) => Promise<Response>)(new Request(url));
const ask = () => POST(new Request("http://page/api/ask", { method: "POST", body: JSON.stringify({ question: "q?" }) }));
const T0 = new Date("2026-01-01T00:00:00Z").getTime();

beforeEach(() => {
  resetHealthCache();
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(T0);
  healthMock.mockResolvedValue(reply(200, { status: "ok" }));
  vi.stubGlobal("fetch", vi.fn((url: string, init: RequestInit) =>
    String(url).endsWith("/health") ? healthMock(url, init) : askMock(url, init)));
  vi.stubEnv("SCIENCEFIT_API_URL", "http://api.test:8000");
  vi.stubEnv("API_SHARED_SECRET", "fake");
});

afterEach(() => {
  healthMock.mockReset();
  askMock.mockReset();
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("guard 1: /api/health throttle (per function instance)", () => {
  it("two calls under 30 s reach the API once", async () => {
    await getHealth();
    vi.setSystemTime(T0 + 29_000);
    const second = await getHealth();
    expect(second.status).toBe(200);
    expect(await second.json()).toEqual({ status: "ok" });
    expect(healthMock).toHaveBeenCalledTimes(1);
  });

  it("a different query string still reaches the API once", async () => {
    await getHealth("http://page/api/health?a=1");
    await getHealth("http://page/api/health?b=2&region=x");
    expect(healthMock).toHaveBeenCalledTimes(1);
  });

  it("asks the API again after 30 s", async () => {
    await getHealth();
    vi.setSystemTime(T0 + 30_001);
    await getHealth();
    expect(healthMock).toHaveBeenCalledTimes(2);
  });

  it("keeps 'waking' for 5 s only, so the page sees the API come up quickly", async () => {
    healthMock.mockResolvedValueOnce(reply(503, { status: "loading" }));
    expect((await getHealth()).status).toBe(503);
    vi.setSystemTime(T0 + 4_000);
    expect((await getHealth()).status).toBe(503);
    expect(healthMock).toHaveBeenCalledTimes(1);
    vi.setSystemTime(T0 + 5_001);
    expect((await getHealth()).status).toBe(200);
    expect(healthMock).toHaveBeenCalledTimes(2);
  });

  it("calls made while the API is still answering share that one call", async () => {
    await Promise.all([getHealth(), getHealth(), getHealth()]);
    expect(healthMock).toHaveBeenCalledTimes(1);
  });

  it("the body stays {status} only", async () => {
    healthMock.mockResolvedValueOnce(reply(200, { status: "ok", collection: "internal-name" }));
    expect(await (await getHealth()).json()).toEqual({ status: "ok" });
  });
});

describe("guard 2: cache at Vercel's CDN only", () => {
  it("ok: CDN keeps it 30 s; browsers must revalidate (no no-store/private, which stop Vercel's cache)", async () => {
    const response = await getHealth();
    expect(response.headers.get("Vercel-CDN-Cache-Control")).toBe("max-age=30");
    const browser = response.headers.get("Cache-Control") ?? "";
    expect(browser).toContain("max-age=0");
    expect(browser).toContain("must-revalidate");
    expect(browser).not.toMatch(/no-store|private/);
  });

  it("waking: CDN keeps it 5 s", async () => {
    healthMock.mockResolvedValueOnce(reply(503));
    expect((await getHealth()).headers.get("Vercel-CDN-Cache-Control")).toBe("max-age=5");
  });

  it("the config error is never cached", async () => {
    vi.stubEnv("SCIENCEFIT_API_URL", "");
    const response = await getHealth();
    expect(response.status).toBe(500);
    expect(response.headers.get("Cache-Control")).toBe("no-store");
    expect(response.headers.get("Vercel-CDN-Cache-Control")).toBeNull();
  });
});

describe("/api/ask skips its health check after a recent ok", () => {
  it("health ok under 30 s ago → one API call (ask only)", async () => {
    await getHealth();
    healthMock.mockClear();
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask()).status).toBe(200);
    expect(healthMock).not.toHaveBeenCalled();
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("no recent answer → health check, then ask", async () => {
    askMock.mockResolvedValueOnce(reply(200, ANSWER));
    await ask();
    expect(healthMock).toHaveBeenCalledTimes(1);
    expect(askMock).toHaveBeenCalledTimes(1);
  });

  it("API asleep: the wake-up retry still works (timeout retried once)", async () => {
    healthMock.mockRejectedValue(timeout());
    askMock.mockRejectedValueOnce(timeout()).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask()).status).toBe(200);
    expect(askMock).toHaveBeenCalledTimes(2);
  });

  it("a recent 'waking' answer counts as asleep, so the timeout retry stays on", async () => {
    healthMock.mockResolvedValueOnce(reply(503));
    await getHealth();
    askMock.mockRejectedValueOnce(timeout()).mockResolvedValueOnce(reply(200, ANSWER));
    expect((await ask()).status).toBe(200);
    expect(healthMock).toHaveBeenCalledTimes(1);
    expect(askMock).toHaveBeenCalledTimes(2);
  });
});
