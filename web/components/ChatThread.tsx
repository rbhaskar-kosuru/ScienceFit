"use client";

import { useEffect, useRef } from "react";
import type { Chat, Message } from "@/lib/types";
import { AnswerView } from "./AnswerView";

function Welcome() {
  return (
    <div className="welcome">
      <h1>What do you want to know about training?</h1>
      <p>Answers come from peer-reviewed research, with citations.</p>
    </div>
  );
}

function MessageView({ message }: { message: Message }) {
  if (message.role === "user") {
    return <div className="msg user"><div>{message.text}</div></div>;
  }
  if (message.status === "pending") return <div className="msg bot typing">Searching the papers…</div>;
  if (message.status === "error") return <div className="msg bot"><div className="alert">{message.text}</div></div>;
  return <div className="msg bot"><AnswerView data={message.data} /></div>;
}

export function ChatThread({ chat }: { chat: Chat }) {
  const end = useRef<HTMLDivElement>(null);
  const count = chat.messages.length;
  const last = chat.messages[count - 1];
  const lastStatus = last?.role === "bot" ? last.status : "user";

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [count, lastStatus]);

  return (
    <div className="thread">
      {count === 0 ? <Welcome /> : chat.messages.map((m) => <MessageView key={m.id} message={m} />)}
      <div ref={end} />
    </div>
  );
}
