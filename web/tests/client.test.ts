import { afterEach, describe, expect, it, vi } from "vitest";
import { askQuestion, errorMessage, MESSAGES, needsWake } from "@/lib/client";

describe("friendly error messages", () => {
  it("maps route errors to the agreed texts", () => {
    expect(errorMessage("unauthorized")).toBe(MESSAGES.setup);
    expect(errorMessage("config")).toBe(MESSAGES.setup);
    expect(errorMessage("starting")).toBe(MESSAGES.starting);
    expect(errorMessage("failed")).toBe(MESSAGES.failed);
    expect(errorMessage("unreachable")).toBe(MESSAGES.failed);
    expect(errorMessage("daily_limit")).toBe("Daily limit reached. Try again tomorrow.");
    expect(errorMessage("too_long")).toBe("Questions are limited to 1,000 characters.");
    expect(errorMessage("llm_error")).toBe("Model unavailable, try again later.");
    expect(errorMessage("rate_limited")).toBe("You've asked a lot of questions; try again in a minute.");
    expect(errorMessage("rate_limited_day")).toBe("Daily limit reached; try again tomorrow.");
  });

  it("wakes the API again only after 503 or a dropped connection", () => {
    expect(needsWake("starting")).toBe(true);
    expect(needsWake("unreachable")).toBe(true);
    expect(needsWake("failed")).toBe(false);
    expect(needsWake("unauthorized")).toBe(false);
    expect(needsWake("daily_limit")).toBe(false);
    expect(needsWake("too_long")).toBe(false);
    expect(needsWake("llm_error")).toBe(false);
    expect(needsWake("rate_limited")).toBe(false);
    expect(needsWake("rate_limited_day")).toBe(false);
  });
});

describe("askQuestion", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("asks once and never retries the daily limit", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: "daily_limit" }), { status: 429 }));
    vi.stubGlobal("fetch", fetchMock);
    expect(await askQuestion("q?")).toEqual({ kind: "error", error: "daily_limit" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it.each(["llm_error", "rate_limited", "rate_limited_day"])("asks once and never retries %s", async (code) => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: code }), { status: 429 }));
    vi.stubGlobal("fetch", fetchMock);
    expect(await askQuestion("q?")).toEqual({ kind: "error", error: code });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
