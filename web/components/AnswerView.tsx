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

// The API ends a refusal with this line only when the message has a health cue; the box shows it then.
export const REFERRAL =
  "If this is about a health condition, an injury, pain, medication or a diet, please see a doctor or " +
  "physiotherapist (a registered dietitian for diets).";

// First line of the refusal box, by the API's reply_type (a missing type is an older API: no_evidence).
export const REFUSAL_TITLES: Record<string, string> = {
  no_evidence: "No strong evidence in the library for this.",
  off_topic: "That's outside what ScienceFit covers: resistance training, exercise and nutrition.",
  unsafe: "I can't help with that. ScienceFit answers resistance-training questions.",
};

/** An older API's refusals always carried the line; the current one says so in the text. */
export function hasReferral(data: AskResponse): boolean {
  return data.reply_type === undefined || data.answer.includes(REFERRAL);
}

export function Refusal({ data }: { data: AskResponse }) {
  const title = REFUSAL_TITLES[data.reply_type ?? "no_evidence"] ?? REFUSAL_TITLES.no_evidence;
  return (
    <div className="refusal">
      <b>{title}</b>
      {hasReferral(data) && <><br />{REFERRAL}</>}
    </div>
  );
}

// Shown under "no evidence" refusals only (not off-topic or unsafe ones), below the refusal box.
export const REFUSAL_HINT =
  "The library has 100 papers so far; try rewording, or ask about volume, rest, protein or exercise choice.";

const NO_NUMBERS = new Map<string, number>();
const noToggle = () => undefined;

/** A small-talk reply: a plain message, no sources area, no citation tags. */
export function SmallTalk({ answer }: { answer: string }) {
  return (
    <div className="small-talk">
      <AnswerText answer={answer} numbers={NO_NUMBERS} activeId={null} onToggle={noToggle} />
    </div>
  );
}

export function AnswerView({ data }: { data: AskResponse }) {
  const [activeId, setActiveId] = useState<string | null>(null);
  const toggle = useCallback((id: string) => {
    setActiveId((current) => (current === id ? null : id));
    document.getElementById(`src-${id}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, []);

  if (data.refused) {
    const noEvidence = (data.reply_type ?? "no_evidence") === "no_evidence";
    return (
      <>
        <Refusal data={data} />
        {noEvidence && <p className="refusal-hint">{REFUSAL_HINT}</p>}
      </>
    );
  }
  if (data.reply_type === "small_talk") return <SmallTalk answer={data.answer} />;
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
