import { describe, expect, it } from "vitest";
import { authorsLine, cardTags, cleanJournal, designLabel, metaLine, passagesLine } from "@/lib/sources";
import { source } from "./fixtures";

const labels = (s: Parameters<typeof cardTags>[0]) => cardTags(s).map((t) => t.label);

describe("cardTags", () => {
  it("marks cited and not-cited sources", () => {
    expect(labels(source({ paper_id: "a_2020", cited: true }))).toEqual(["✓ Cited"]);
    expect(labels(source({ paper_id: "a_2020", cited: false }))).toEqual(["Retrieved, not cited"]);
  });

  it("adds design, evidence, secondhand and abstract-only labels", () => {
    const s = source({ paper_id: "a_2020", cited: true, design: "rct", secondhand_passage: true, text_source: "abstract" });
    expect(labels(s)).toEqual(["✓ Cited", "Randomized controlled trial", "Passage retells other studies", "Abstract only"]);
  });

  it("adds the evidence label once, even when the design says the same", () => {
    expect(labels(source({ paper_id: "a_2020", design: "narrative_review", evidence: "narrative_review" })))
      .toEqual(["Retrieved, not cited", "Narrative review"]);
    expect(labels(source({ paper_id: "a_2020", evidence: "position_stand" })))
      .toEqual(["Retrieved, not cited", "Position stand"]);
  });

  it("shows no relevance score and no support badge", () => {
    const tags = labels(source({ paper_id: "a_2020", cited: true, relevance: 0.97, evidence: "primary" }));
    expect(tags.join(" ")).not.toMatch(/0\.97|Supports/);
  });
});

describe("authorsLine", () => {
  it("falls back to first_author when there is no list", () => {
    expect(authorsLine(source({ paper_id: "a_2020", first_author: "Ann Example" }))).toBe("Ann Example");
  });

  it("shows up to 3 authors, then et al.", () => {
    expect(authorsLine(source({ paper_id: "a_2020", authors: ["A", "B"] }))).toBe("A, B");
    expect(authorsLine(source({ paper_id: "a_2020", authors: ["A", "B", "C", "D"] }))).toBe("A, B, C et al.");
  });
});

describe("other card text", () => {
  it("cleans duplicated journal names", () => {
    expect(cleanJournal("Journal of tests/Journal of Tests")).toBe("Journal of Tests");
    expect(cleanJournal("Tests & Trials")).toBe("Tests & Trials");
  });

  it("labels scoping reviews by design, once", () => {
    expect(designLabel("scoping_review")).toBe("Scoping review");
    expect(labels(source({ paper_id: "a_2020", design: "scoping_review", evidence: "scoping_review" })))
      .toEqual(["Retrieved, not cited", "Scoping review"]);
  });

  it("labels unknown designs readably", () => {
    expect(designLabel("case_series")).toBe("Case series");
    expect(designLabel(undefined)).toBe("");
  });

  it("lists passage sections and skips missing meta parts", () => {
    const s = source({ paper_id: "a_2020", chunks: [{ index: 1, section: "results" }, { index: 2 }] });
    expect(passagesLine(s)).toBe("Results, Unknown");
    expect(metaLine(source({ paper_id: "a_2020", first_author: "Ann", year: 2020 }))).toBe("Ann · 2020");
  });
});
