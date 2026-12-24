// Turns the API's citations ([paper_id], [a; b], (paper_id), escaped [a\_2020]) into numbered
// Markdown links "#cite-<id>" that the answer renderer shows as citation tags.
// Matching follows src/rag.py validate_citations: case-insensitive, "\_" counts as "_".

const BRACKET = /\[([^[\]]+)\](?!\()/g;
const PAREN = /\(([^()]+)\)/g;
const PAPER_ID = /^[a-z][a-z0-9]*_\d{4}[a-z]?$/i;
export const CITE_PREFIX = "#cite-";

function normalizeId(tag: string): string {
  return tag.trim().replace(/^paper_id:/i, "").trim().replace(/\\_/g, "_").toLowerCase();
}

function link(id: string, numbers: Map<string, number>): string {
  return `[${numbers.get(id)}](${CITE_PREFIX}${id})`;
}

/** Replacement for one bracket group, or null to leave it as written. */
function bracketGroup(group: string, numbers: Map<string, number>): string | null {
  const parts = group.split(/[;,]/);
  const ids = parts.map(normalizeId);
  if (!ids.some((id) => numbers.has(id))) return null;
  return ids.map((id, i) => (numbers.has(id) ? link(id, numbers) : `[${parts[i].trim()}]`)).join(" ");
}

/** Parenthesised text counts only when every part is paper-ID-shaped, as in the API. */
function parenGroup(group: string, numbers: Map<string, number>): string | null {
  const ids = group.split(/[;,]/).map(normalizeId);
  if (!ids.every((id) => PAPER_ID.test(id)) || !ids.some((id) => numbers.has(id))) return null;
  return ids.map((id) => (numbers.has(id) ? link(id, numbers) : `(${id})`)).join(" ");
}

// The same citation link twice or more in a row ("[a] [a]", "[a; a]"): shown once.
const REPEATED_LINK = /(\[(\d+)\]\(#cite-([^)\s]+)\))(?:\s*\[\2\]\(#cite-\3\))+/g;

/** Answer Markdown with known citations replaced by numbered links; unknown IDs stay as text. A source cited twice
 * next to each other shows once; different sources, or the same one in another sentence, stay. */
export function linkCitations(answer: string, numbers: Map<string, number>): string {
  const withBrackets = answer.replace(BRACKET, (match, group: string) => bracketGroup(group, numbers) ?? match);
  const linked = withBrackets.replace(PAREN, (match, group: string) => parenGroup(group, numbers) ?? match);
  return linked.replace(REPEATED_LINK, "$1");
}

/** Paper ID from a citation link's href, or null for any other link. */
export function citationId(href: string | undefined): string | null {
  if (!href || !href.startsWith(CITE_PREFIX)) return null;
  return href.slice(CITE_PREFIX.length);
}
