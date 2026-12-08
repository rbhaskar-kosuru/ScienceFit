import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Composer } from "@/components/Composer";
import { MAX_QUESTION_CHARS } from "@/lib/routeErrors";

describe("Composer", () => {
  it("stops the input at 1,000 characters, the API's cap", () => {
    expect(MAX_QUESTION_CHARS).toBe(1_000);
    const html = renderToStaticMarkup(createElement(Composer, { busy: false, onAsk: () => {} }));
    expect(html).toContain('maxLength="1000"');
  });
});
