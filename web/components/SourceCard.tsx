import { cardTags, metaLine, passagesLine } from "@/lib/sources";
import type { Source } from "@/lib/types";

type Props = {
  source: Source;
  number: number | undefined;
  active: boolean;
  onToggle: (paperId: string) => void;
};

export function SourceCard({ source, number, active, onToggle }: Props) {
  const id = source.paper_id.toLowerCase();
  return (
    <div className={active ? "src on" : "src"} id={`src-${id}`} onClick={() => onToggle(id)}>
      <div className="src-top">
        <span className={number ? "src-n" : "src-n none"}>{number ?? "·"}</span>
        <span className="src-title">{source.title || source.paper_id}</span>
      </div>
      <div className="src-meta">
        {metaLine(source)}
        {source.doi && (
          <>
            {" · "}
            <a href={source.doi} target="_blank" rel="noopener noreferrer" onClick={(e) => e.stopPropagation()}>DOI</a>
          </>
        )}
      </div>
      <div className="src-foot">
        {cardTags(source).map((tag) => (
          <span key={tag.label} className={tag.tone === "plain" ? "tag" : `tag ${tag.tone}`}>{tag.label}</span>
        ))}
      </div>
      {active && <div className="detail">Passages used: {passagesLine(source) || "—"}</div>}
    </div>
  );
}
