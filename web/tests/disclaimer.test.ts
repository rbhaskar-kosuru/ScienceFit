import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ChatApp, DISCLAIMER } from "@/components/ChatApp";
import { REFERRAL, Refusal } from "@/components/AnswerView";

describe("disclaimer", () => {
  it("is on the page before any question, with the three agreed points", () => {
    const html = renderToStaticMarkup(createElement(ChatApp));
    expect(html).toContain(DISCLAIMER.replace("'", "&#x27;"));
    expect(DISCLAIMER).toContain("Not medical advice");
    expect(DISCLAIMER).toMatch(/doctor or physiotherapist/);
    expect(DISCLAIMER).toContain("Questions are logged to improve the service (no IPs or accounts)");
  });

  it("a refusal ends with the referral line", () => {
    const html = renderToStaticMarkup(createElement(Refusal));
    expect(html.trim().endsWith(`${REFERRAL}</div>`)).toBe(true);
    expect(REFERRAL).toMatch(/doctor or physiotherapist \(a registered dietitian for diets\)/);
  });
});
