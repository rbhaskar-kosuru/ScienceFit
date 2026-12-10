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

export const DISCLAIMER =
  "Not medical advice. For a health condition, injury or pain, see a doctor or physiotherapist. " +
  "Questions are logged for 7 days to improve the service (no IPs or accounts).";

/** Always visible under the input, whatever the chat state. */
export function Disclaimer() {
  return <div className="hint" role="note">{DISCLAIMER}</div>;
}

export function ChatApp() {
  const { active, ask, busy, waking } = useChats();
  const footer = (
    <>
      <StatusLine visible={waking} />
      <Composer busy={busy} onAsk={ask} />
      <Disclaimer />
    </>
  );
  return (
    <AppShell footer={footer}>
      <ChatThread chat={active} />
    </AppShell>
  );
}
