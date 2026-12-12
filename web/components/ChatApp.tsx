"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef } from "react";
import { useChats } from "@/lib/useChats";
import { wakeOnFirstFocus, wakeOnOpen, type WakeStatus } from "@/lib/wake";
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

export const DISCLAIMER = "ScienceFit is AI and can make mistakes. It isn't medical advice.";
export const PRIVACY_HREF = "/about#privacy";

/** Always visible at the bottom of the page, whatever the chat state; the full medical note is on /about. */
export function Disclaimer() {
  return (
    <div className="hint" role="note">
      {DISCLAIMER} <Link href={PRIVACY_HREF} className="hint-link">Privacy</Link>
    </div>
  );
}

function sessionStore(): Storage | null {
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

/** Guard 3: one /api/health call per tab on open (visible tabs only), one more on first focus if it was waking. */
function useWake(markAwake: () => void) {
  const onResult = useCallback((status: WakeStatus) => {
    if (status === "ok") markAwake();
  }, [markAwake]);
  useEffect(() => wakeOnOpen({ doc: document, storage: sessionStore(), onResult }), [onResult]);
  return useCallback(() => void wakeOnFirstFocus(onResult), [onResult]);
}

export function ChatApp() {
  const { active, ask, busy, waking, newChat, markAwake } = useChats();
  const onFocus = useWake(markAwake);
  const input = useRef<HTMLTextAreaElement>(null);
  const startOver = useCallback(() => {
    newChat();
    input.current?.focus();
  }, [newChat]);

  const dock = (
    <>
      <StatusLine visible={waking} />
      <Composer busy={busy} onAsk={ask} onFocus={onFocus} inputRef={input} />
    </>
  );
  return (
    <AppShell started={active.messages.length > 0} onNewChat={startOver} thread={<ChatThread chat={active} />}
      dock={dock} footer={<Disclaimer />} />
  );
}
