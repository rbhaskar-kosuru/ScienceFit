"use client";

import { useRef, useState, type FormEvent, type KeyboardEvent, type RefObject } from "react";
import { MAX_QUESTION_CHARS } from "@/lib/routeErrors";

type Props = {
  busy: boolean;
  onAsk: (question: string) => void;
  onFocus?: () => void;
  inputRef?: RefObject<HTMLTextAreaElement | null>;
};

/** The chat bar. One instance for the whole page: it moves from the centre to the bottom, never re-mounts. */
export function Composer({ busy, onAsk, onFocus, inputRef }: Props) {
  const [text, setText] = useState("");
  const ownRef = useRef<HTMLTextAreaElement>(null);
  const input = inputRef ?? ownRef;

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
        placeholder="Ask about hypertrophy, volume, rest…" aria-label="Your question" onKeyDown={onKeyDown} onFocus={onFocus} onChange={(e) => { setText(e.target.value); resize(); }} />
      <button className="send" type="submit" aria-label="Send" disabled={busy || !text.trim()}>
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2"
          strokeLinecap="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7" /></svg>
      </button>
    </form>
  );
}
