"use client";

import { useChats } from "@/lib/useChats";
import { AppShell } from "./AppShell";
import { ChatThread } from "./ChatThread";
import { Composer } from "./Composer";

function StatusLine({ visible }: { visible: boolean }) {
  if (!visible) return null;
  return (
    <div className="status" role="status">
      <i />
      <span>Waking up ScienceFit… the first answer can take up to a minute.</span>
    </div>
  );
}

export function ChatApp() {
  const { active, ask, busy, waking } = useChats();
  const footer = (
    <>
      <StatusLine visible={waking} />
      <Composer busy={busy} onAsk={ask} />
      <div className="hint">Not medical advice. Check the cited papers.</div>
    </>
  );
  return (
    <AppShell footer={footer}>
      <ChatThread chat={active} />
    </AppShell>
  );
}
