"use client";

import { useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { MAX_QUESTION_CHARS } from "@/lib/routeErrors";

type Props = { busy: boolean; onAsk: (question: string) => void };

export function Composer({ busy, onAsk }: Props) {
  const [text, setText] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);

  function resize() {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }

  function submit(event?: FormEvent) {
    event?.preventDefault();
    const question = text.trim();
    if (!question || busy) return;
    setText("");
    requestAnimationFrame(resize);
    onAsk(question);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      <textarea ref={input} rows={1} value={text} maxLength={MAX_QUESTION_CHARS}
        placeholder="Ask about hypertrophy, volume, rest…" aria-label="Your question" onKeyDown={onKeyDown} onChange={(e) => { setText(e.target.value); resize(); }} />
      <button className="send" type="submit" aria-label="Send" disabled={busy || !text.trim()}>
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2"
          strokeLinecap="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7" /></svg>
      </button>
    </form>
  );
}
