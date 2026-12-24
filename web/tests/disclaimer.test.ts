import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ChatApp, DISCLAIMER, PRIVACY_HREF } from "@/components/ChatApp";
import { AnswerView, REFERRAL, Refusal, REFUSAL_HINT, REFUSAL_TITLES } from "@/components/AnswerView";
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

  const refusal = (answer: string, reply_type?: AskResponse["reply_type"]): AskResponse =>
    ({ answer, refused: true, sources: [], unverified_citations: [], no_citations: false, reply_type });

  it("a refusal ends with the referral line when the API's text has it (a health cue)", () => {
    const html = renderToStaticMarkup(createElement(Refusal, { data: refusal(`No evidence.\n\n${REFERRAL}`, "no_evidence") }));
    expect(html.trim().endsWith(`${REFERRAL}</div>`)).toBe(true);
    expect(REFERRAL).toMatch(/doctor or physiotherapist \(a registered dietitian for diets\)/);
  });

  it("a refusal without a health cue has no referral line", () => {
    const html = renderToStaticMarkup(createElement(Refusal, { data: refusal("No evidence.", "no_evidence") }));
    expect(html).not.toContain(REFERRAL);
    expect(html).toContain(REFUSAL_TITLES.no_evidence);
  });

  it("an older API's refusal (no reply_type) keeps the line, as before", () => {
    expect(renderToStaticMarkup(createElement(Refusal, { data: refusal("No evidence.") }))).toContain(REFERRAL);
  });

  it.each(["off_topic", "unsafe"] as const)("a %s refusal has its own first line and no library hint", (kind) => {
    const html = renderToStaticMarkup(createElement(AnswerView, { data: refusal("Fixed text.", kind) }));
    expect(html).toContain(REFUSAL_TITLES[kind].replace("'", "&#x27;"));
    expect(html).not.toContain(REFUSAL_HINT);
    expect(html).not.toContain(REFERRAL);
  });

  it("small talk is a plain message: no refusal box, no sources area, no citation tags", () => {
    const data: AskResponse = { answer: "Hi! Ask me about training.\n\n- Made-up example question?", refused: false,
      sources: [], unverified_citations: [], no_citations: false, reply_type: "small_talk" };
    const html = renderToStaticMarkup(createElement(AnswerView, { data }));
    expect(html).toContain("Hi! Ask me about training.");
    expect(html).toContain("<li>Made-up example question?</li>");
    for (const absent of ["refusal", "Sources", "class=\"ref", "alert"]) expect(html).not.toContain(absent);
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
