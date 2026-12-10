import { useMemo, type ReactNode } from "react";
import Markdown, { type Components } from "react-markdown";
import { citationId, linkCitations } from "@/lib/citations";
import { isAllowedLink } from "@/lib/links";

type Props = {
  answer: string;
  numbers: Map<string, number>;
  activeId: string | null;
  onToggle: (paperId: string) => void;
};

function CitationTag(props: { id: string; label: ReactNode; active: boolean; onToggle: (id: string) => void }) {
  return (
    <button type="button" className={props.active ? "ref on" : "ref"} aria-label={`Source ${props.label}`}
      onClick={() => props.onToggle(props.id)}>
      {props.label}
    </button>
  );
}

/** Answer Markdown (no raw HTML, no images) with citations as numbered tags. Other links are clickable only for
 * doi.org, PubMed and Europe PMC; any other link shows as its text, without the URL. */
export function AnswerText({ answer, numbers, activeId, onToggle }: Props) {
  const components = useMemo<Components>(() => ({
    a({ href, children }) {
      const id = citationId(href);
      if (id) return <CitationTag id={id} label={children} active={id === activeId} onToggle={onToggle} />;
      if (!isAllowedLink(href)) return <>{children}</>;
      return <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
    },
  }), [activeId, onToggle]);

  return (
    <Markdown components={components} skipHtml disallowedElements={["img"]} unwrapDisallowed>
      {linkCitations(answer, numbers)}
    </Markdown>
  );
}
