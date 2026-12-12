import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ChatApp, DISCLAIMER, PRIVACY_HREF } from "@/components/ChatApp";
import { AnswerView, REFERRAL, Refusal, REFUSAL_HINT } from "@/components/AnswerView";
import type { AskResponse } from "@/lib/types";

describe("disclaimer", () => {
  it("is on the page before any question: the agreed line and a Privacy link to /about#privacy", () => {
    const html = renderToStaticMarkup(createElement(ChatApp));
    expect(DISCLAIMER).toBe("ScienceFit is AI and can make mistakes. It isn't medical advice.");
    expect(html).toContain(DISCLAIMER.replace("'", "&#x27;"));
    expect(PRIVACY_HREF).toBe("/about#privacy");
    expect(html).toMatch(/<a [^>]*href="\/about#privacy"[^>]*>Privacy<\/a>/);
    expect(html).not.toContain("ScienceFit AI");
  });

  it("a refusal ends with the referral line", () => {
    const html = renderToStaticMarkup(createElement(Refusal));
    expect(html.trim().endsWith(`${REFERRAL}</div>`)).toBe(true);
    expect(REFERRAL).toMatch(/doctor or physiotherapist \(a registered dietitian for diets\)/);
  });

  it("the refusal box has 3 lines: no strong evidence, the referral and the hint; no \"Try a question\" line", () => {
    const refused = { refused: true, answer: "", sources: [], no_citations: false, unverified_citations: [] };
    const html = renderToStaticMarkup(createElement(AnswerView, { data: refused as unknown as AskResponse }));
    expect(html).not.toContain("Try a question");
    expect(html).toContain("No strong evidence in the library for this.");
    expect(html).toContain(REFERRAL);
    expect(html).toContain(REFUSAL_HINT);
    expect(html.indexOf(REFERRAL)).toBeLessThan(html.indexOf(REFUSAL_HINT));
  });
});
