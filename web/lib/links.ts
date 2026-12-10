// Links an answer may render as clickable: citation tags (#cite-…) are handled separately; anything else must be an
// https link to one of these hosts. Every other link is shown as its text only (S5: no links an injected excerpt or
// question could slip into an answer).
export const ALLOWED_LINK_HOSTS = new Set(["doi.org", "pubmed.ncbi.nlm.nih.gov", "europepmc.org"]);

/** True for an https URL on an allowed host (exact match), with no credentials or port. */
export function isAllowedLink(href: string | undefined): boolean {
  if (!href) return false;
  let url: URL;
  try {
    url = new URL(href);
  } catch {
    return false;
  }
  return url.protocol === "https:" && ALLOWED_LINK_HOSTS.has(url.hostname)
    && !url.username && !url.password && !url.port;
}
