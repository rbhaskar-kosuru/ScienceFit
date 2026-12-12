import type { ReactNode } from "react";
import { TopBar } from "./TopBar";

type Props = {
  started: boolean;
  onNewChat: () => void;
  thread: ReactNode;
  dock: ReactNode;
  footer: ReactNode;
};

export const HEADING = "What do you want to know about training?";
export const SUBTITLE = "Answers come from peer-reviewed research, with citations.";

function Hero({ hidden }: { hidden: boolean }) {
  return (
    <div className="hero" aria-hidden={hidden || undefined}>
      <h1>{HEADING}</h1>
      <p>{SUBTITLE}</p>
    </div>
  );
}

/**
 * State A (landing, `started` false): heading, subtitle and chat bar centred. State B (after the first question):
 * the heading fades out, the thread fills the space and the bar sits at the bottom. The children keep their places
 * in the tree in both states, so the bar is the same element (typed text and focus are kept).
 */
export function AppShell({ started, onNewChat, thread, dock, footer }: Props) {
  return (
    <div className={started ? "app chat" : "app landing"}>
      <TopBar onNewChat={started ? onNewChat : undefined} />
      <main className="stage">
        <Hero hidden={started} />
        <div className="scroller">{started && thread}</div>
        <div className="dock">{dock}</div>
      </main>
      <footer className="foot">{footer}</footer>
    </div>
  );
}
