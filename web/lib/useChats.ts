"use client";

import { useCallback, useRef, useState } from "react";
import { askQuestion, errorMessage, MESSAGES, needsWake, waitForHealth } from "./client";
import type { BotMessage, Chat, Message } from "./types";

type ChatsState = { chats: Chat[]; activeId: string };

let counter = 0;
const newId = (prefix: string) => `${prefix}-${Date.now()}-${++counter}`;

function firstChat(): ChatsState {
  const chat: Chat = { id: newId("chat"), title: "New chat", messages: [] };
  return { chats: [chat], activeId: chat.id };
}

function updateActive(state: ChatsState, change: (chat: Chat) => Chat): ChatsState {
  return { ...state, chats: state.chats.map((chat) => (chat.id === state.activeId ? change(chat) : chat)) };
}

function appendMessages(chat: Chat, messages: Message[]): Chat {
  const title = chat.messages.length === 0 && messages[0]?.role === "user" ? messages[0].text.slice(0, 60) : chat.title;
  return { ...chat, title, messages: [...chat.messages, ...messages] };
}

function replaceMessage(chat: Chat, message: BotMessage): Chat {
  return { ...chat, messages: chat.messages.map((m) => (m.id === message.id ? message : m)) };
}

type WakeControl = { awake: { current: boolean }; setWaking: (waking: boolean) => void };

/** Small-talk replies in a row before the next question: +1 after one, 0 after any other reply, unchanged after an
 * error (no reply type). Only this count goes to the API, never the conversation. */
export function nextSmallTalkTurns(turns: number, bot: BotMessage): number {
  if (bot.status !== "answer") return turns;
  return bot.data.reply_type === "small_talk" ? turns + 1 : 0;
}

/** Wakes the API if needed, then asks. Returns the finished bot message. */
async function runQuestion(question: string, botId: string, wake: WakeControl, turns = 0): Promise<BotMessage> {
  if (!wake.awake.current) {
    const result = await waitForHealth(() => wake.setWaking(true));
    wake.setWaking(false);
    if (result === "config") return { id: botId, role: "bot", status: "error", text: MESSAGES.setup };
    if (result === "timeout") return { id: botId, role: "bot", status: "error", text: MESSAGES.wakeTimeout };
    wake.awake.current = true;
  }
  const result = await askQuestion(question, turns);
  if (result.kind === "answer") return { id: botId, role: "bot", status: "answer", data: result.data };
  if (needsWake(result.error)) wake.awake.current = false;
  return { id: botId, role: "bot", status: "error", text: errorMessage(result.error) };
}

/** Chat list with one active chat (a sidebar can list them later). Nothing is saved. */
export function useChats() {
  const [state, setState] = useState<ChatsState>(firstChat);
  const [busy, setBusy] = useState(false);
  const [waking, setWaking] = useState(false);
  const awake = useRef(false);
  // Bumped by New chat: a question from an older chat no longer controls the busy state.
  const generation = useRef(0);
  const smallTalkTurns = useRef(0);

  const ask = useCallback(async (question: string) => {
    const botId = newId("bot");
    const mine = generation.current;
    setBusy(true);
    setState((s) => updateActive(s, (chat) => appendMessages(chat, [
      { id: newId("user"), role: "user", text: question },
      { id: botId, role: "bot", status: "pending" },
    ])));
    const bot = await runQuestion(question, botId, { awake, setWaking }, smallTalkTurns.current);
    if (generation.current === mine) smallTalkTurns.current = nextSmallTalkTurns(smallTalkTurns.current, bot);
    setState((s) => updateActive(s, (chat) => replaceMessage(chat, bot)));
    if (generation.current === mine) setBusy(false);
  }, []);

  /** Clears the thread (no history kept). An answer still on its way is dropped: its message is gone. */
  const newChat = useCallback(() => {
    generation.current += 1;
    smallTalkTurns.current = 0;
    setState(firstChat());
    setBusy(false);
    setWaking(false);
  }, []);

  /** The page-open health call said "ok": the first question can skip the wake-up poll. */
  const markAwake = useCallback(() => {
    awake.current = true;
  }, []);

  const active = state.chats.find((chat) => chat.id === state.activeId) ?? state.chats[0];
  return { chats: state.chats, active, ask, busy, waking, newChat, markAwake };
}
