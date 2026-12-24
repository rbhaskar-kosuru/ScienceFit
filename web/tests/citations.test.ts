import { describe, expect, it } from "vitest";
import { citationId, linkCitations } from "@/lib/citations";
import { numberSources } from "@/lib/sources";
import { SOURCES } from "./fixtures";

const numbers = numberSources(SOURCES);

describe("numberSources", () => {
  it("numbers cited sources 1, 2 in API order and skips uncited ones", () => {
    expect([...numbers.entries()]).toEqual([["alpha_2020", 1], ["beta_2019", 2]]);
  });
});

describe("linkCitations", () => {
  it("turns known IDs into numbered citation links", () => {
    expect(linkCitations("Claim one [alpha_2020]. Claim two [beta_2019].", numbers))
      .toBe("Claim one [1](#cite-alpha_2020). Claim two [2](#cite-beta_2019).");
  });

  it("matches case-insensitively and accepts escaped underscores", () => {
    expect(linkCitations("A [Alpha\\_2020] B (BETA_2019)", numbers))
      .toBe("A [1](#cite-alpha_2020) B [2](#cite-beta_2019)");
  });

  it("splits lists of IDs", () => {
    expect(linkCitations("Both [alpha_2020; beta_2019].", numbers))
      .toBe("Both [1](#cite-alpha_2020) [2](#cite-beta_2019).");
  });

  it("leaves unknown IDs, uncited sources and other brackets as text", () => {
    const text = "X [unknown_2001] Y [gamma_2018] Z [P < 0.05] (some aside) [link](https://example.org)";
    expect(linkCitations(text, numbers)).toBe(text);
  });

  it("shows a source cited twice next to each other once", () => {
    for (const text of ["A [alpha_2020] [alpha_2020].", "A [alpha_2020][alpha_2020].", "A [alpha_2020; alpha_2020].",
      "A [alpha_2020] (alpha_2020)."]) {
      expect(linkCitations(text, numbers)).toBe("A [1](#cite-alpha_2020).");
    }
  });

  it("keeps different sources side by side, and the same source in different sentences", () => {
    expect(linkCitations("A [alpha_2020] [beta_2019].", numbers)).toBe("A [1](#cite-alpha_2020) [2](#cite-beta_2019).");
    expect(linkCitations("A [alpha_2020]. B [alpha_2020].", numbers))
      .toBe("A [1](#cite-alpha_2020). B [1](#cite-alpha_2020).");
    expect(linkCitations("A [alpha_2020] [beta_2019] [alpha_2020].", numbers))
      .toBe("A [1](#cite-alpha_2020) [2](#cite-beta_2019) [1](#cite-alpha_2020).");
  });

  it("keeps an unknown ID as text next to a known one", () => {
    expect(linkCitations("[alpha_2020, unknown_2001]", numbers))
      .toBe("[1](#cite-alpha_2020) [unknown_2001]");
  });
});

describe("citationId", () => {
  it("reads the paper ID from a citation link only", () => {
    expect(citationId("#cite-alpha_2020")).toBe("alpha_2020");
    expect(citationId("https://example.org")).toBeNull();
    expect(citationId(undefined)).toBeNull();
  });
});
