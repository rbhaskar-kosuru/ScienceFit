import { describe, expect, it } from "vitest";
import { errorMessage, MESSAGES, needsWake } from "@/lib/client";

describe("friendly error messages", () => {
  it("maps route errors to the agreed texts", () => {
    expect(errorMessage("unauthorized")).toBe(MESSAGES.setup);
    expect(errorMessage("config")).toBe(MESSAGES.setup);
    expect(errorMessage("starting")).toBe(MESSAGES.starting);
    expect(errorMessage("failed")).toBe(MESSAGES.failed);
    expect(errorMessage("unreachable")).toBe(MESSAGES.failed);
  });

  it("wakes the API again only after 503 or a dropped connection", () => {
    expect(needsWake("starting")).toBe(true);
    expect(needsWake("unreachable")).toBe(true);
    expect(needsWake("failed")).toBe(false);
    expect(needsWake("unauthorized")).toBe(false);
  });
});
