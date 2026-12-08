import type { Source } from "./types";

export type TagTone = "ok" | "warn" | "plain";
export type CardTag = { label: string; tone: TagTone };

const DESIGN_LABELS: Record<string, string> = {
  meta_analysis: "Meta-analysis",
  systematic_review: "Systematic review",
  scoping_review: "Scoping review",
  rct: "Randomized controlled trial",
  narrative_review: "Narrative review",
  position_stand: "Position stand",
  cohort: "Cohort study",
  crossover: "Crossover trial",
};

const EVIDENCE_LABELS: Record<string, string> = {
  narrative_review: "Narrative review",
  scoping_review: "Scoping review",
  position_stand: "Position stand",
};

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Paper IDs of cited sources, numbered 1, 2, 3 in the order the API lists them (cited first). */
export function numberSources(sources: Source[]): Map<string, number> {
  const numbers = new Map<string, number>();
  for (const source of sources) {
    if (source.cited) numbers.set(source.paper_id.toLowerCase(), numbers.size + 1);
  }
  return numbers;
}

export function designLabel(design?: string): string {
  if (!design) return "";
  return DESIGN_LABELS[design] ?? capitalize(design.replace(/_/g, " "));
}

/** OpenAlex sometimes sends "Journal of x/Journal of X": keep one copy. */
export function cleanJournal(journal?: string): string {
  const parts = (journal ?? "").split("/");
  if (parts.length === 2 && parts[0].toLowerCase() === parts[1].toLowerCase()) return parts[1];
  return journal ?? "";
}

/** First 3 authors + "et al." when the list is longer; else the first author. */
export function authorsLine(source: Source): string {
  const authors = source.authors ?? [];
  if (authors.length === 0) return source.first_author ?? "";
  const shown = authors.slice(0, 3).join(", ");
  return authors.length > 3 ? `${shown} et al.` : shown;
}

/** "Results, Discussion" from the passages sent to the LLM. */
export function passagesLine(source: Source): string {
  return (source.chunks ?? []).map((chunk) => capitalize(chunk.section || "unknown")).join(", ");
}

/** Authors · journal · year, skipping missing parts. */
export function metaLine(source: Source): string {
  const parts = [authorsLine(source), cleanJournal(source.journal), source.year ? String(source.year) : ""];
  return parts.filter(Boolean).join(" · ");
}

export function cardTags(source: Source): CardTag[] {
  const tags: CardTag[] = [
    source.cited ? { label: "✓ Cited", tone: "ok" } : { label: "Retrieved, not cited", tone: "plain" },
  ];
  const design = designLabel(source.design);
  if (design) tags.push({ label: design, tone: "plain" });
  const evidence = EVIDENCE_LABELS[source.evidence ?? ""];
  if (evidence && evidence !== design) tags.push({ label: evidence, tone: "plain" });
  if (source.secondhand_passage) tags.push({ label: "Passage retells other studies", tone: "warn" });
  if (source.text_source === "abstract") tags.push({ label: "Abstract only", tone: "warn" });
  return tags;
}
