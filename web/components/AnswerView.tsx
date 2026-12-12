"use client";

import { useCallback, useState } from "react";
import { numberSources } from "@/lib/sources";
import type { AskResponse } from "@/lib/types";
import { AnswerText } from "./AnswerText";
import { SourceCard } from "./SourceCard";

function Warning({ data }: { data: AskResponse }) {
  if (data.no_citations) {
    return <div className="alert">This answer cites none of its sources. Check it against the papers.</div>;
  }
  if (data.unverified_citations.length > 0) {
    return <div className="alert">Some citations don&apos;t match a retrieved paper: {data.unverified_citations.join(", ")}</div>;
  }
  return null;
}

// Every refusal ends with this referral line (the API's refusal text carries the same line).
export const REFERRAL =
  "If this is about a health condition, an injury, pain, medication or a diet, please see a doctor or " +
  "physiotherapist (a registered dietitian for diets).";

export function Refusal() {
  return (
    <div className="refusal">
      <b>No strong evidence in the library for this.</b>
      <br />
      {REFERRAL}
    </div>
  );
}

// Shown under refusals only (the API's `refused` flag), below the refusal box.
export const REFUSAL_HINT =
  "The library has 100 papers so far; try rewording, or ask about volume, rest, protein or exercise choice.";

export function AnswerView({ data }: { data: AskResponse }) {
  const [activeId, setActiveId] = useState<string | null>(null);
  const toggle = useCallback((id: string) => {
    setActiveId((current) => (current === id ? null : id));
    document.getElementById(`src-${id}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, []);

  if (data.refused) {
    return (
      <>
        <Refusal />
        <p className="refusal-hint">{REFUSAL_HINT}</p>
      </>
    );
  }
  const numbers = numberSources(data.sources);
  return (
    <>
      <Warning data={data} />
      <AnswerText answer={data.answer} numbers={numbers} activeId={activeId} onToggle={toggle} />
      {data.sources.length > 0 && <div className="sources-label">Sources</div>}
      <div className="sources">
        {data.sources.map((source) => (
          <SourceCard key={source.paper_id} source={source} number={numbers.get(source.paper_id.toLowerCase())}
            active={activeId === source.paper_id.toLowerCase()} onToggle={toggle} />
        ))}
      </div>
    </>
  );
}
