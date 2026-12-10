import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AnswerText } from "@/components/AnswerText";
import { isAllowedLink } from "@/lib/links";
import { numberSources } from "@/lib/sources";
import { SOURCES } from "./fixtures";

const render = (answer: string) => renderToStaticMarkup(createElement(AnswerText, {
  answer, numbers: numberSources(SOURCES), activeId: null, onToggle: () => {},
}));

describe("link allowlist in answers", () => {
  it("renders an https://evil.example link as plain text, with no URL", () => {
    const html = render("See [the full study](https://evil.example/study) for more.");
    expect(html).toContain("the full study");
    expect(html).not.toContain("<a");
    expect(html).not.toContain("evil.example");
  });

  it("keeps a doi.org link as a link", () => {
    const html = render("See [the paper](https://doi.org/10.1000/fake).");
    expect(html).toContain('<a href="https://doi.org/10.1000/fake" target="_blank" rel="noopener noreferrer">the paper</a>');
  });

  it("keeps citation tags as buttons", () => {
    const html = render("Gains [alpha_2020].");
    expect(html).toContain('<button type="button" class="ref" aria-label="Source 1">1</button>');
  });

  it("does not make an autolink to another host clickable", () => {
    expect(render("Go to <https://evil.example/x>.")).not.toContain("<a");
  });

  it("allows only https on doi.org, PubMed and Europe PMC", () => {
    for (const href of ["https://doi.org/10.1/x", "https://pubmed.ncbi.nlm.nih.gov/123/", "https://europepmc.org/article/MED/1"]) {
      expect(isAllowedLink(href)).toBe(true);
    }
    for (const href of [
      "http://doi.org/10.1/x", "https://doi.org.evil.example/x", "https://evil.example/?u=https://doi.org",
      "https://user:pw@doi.org/x", "https://doi.org:8443/x", "javascript:alert(1)", "/relative", "#top", undefined,
    ]) {
      expect(isAllowedLink(href)).toBe(false);
    }
  });
});
