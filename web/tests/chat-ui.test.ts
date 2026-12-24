// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { REFUSAL_HINT } from "@/components/AnswerView";
import { HEADING } from "@/components/AppShell";
import { ChatApp, DISCLAIMER } from "@/components/ChatApp";
import { resetWake } from "@/lib/wake";
import type { AskResponse } from "@/lib/types";

const ANSWER: AskResponse = { answer: "A made-up answer.", refused: false, sources: [], unverified_citations: [], no_citations: false };
const REFUSED: AskResponse = { answer: "No strong evidence.", refused: true, sources: [], unverified_citations: [], no_citations: false };

let askReply: AskResponse = ANSWER;
const fetchMock = vi.fn((url: string, init?: RequestInit) => {
  void init; // read by the small-talk counter test
  const body = url === "/api/ask" ? askReply : { status: "ok" };
  return Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
});

const app = () => document.querySelector(".app") as HTMLElement;
const box = () => screen.getByLabelText("Your question") as HTMLTextAreaElement;

async function send(text: string) {
  fireEvent.change(box(), { target: { value: text } });
  await act(async () => {
    fireEvent.keyDown(box(), { key: "Enter" });
  });
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

beforeEach(() => {
  resetWake();
  sessionStorage.clear();
  askReply = ANSWER;
  vi.stubGlobal("fetch", fetchMock);
  Element.prototype.scrollIntoView = vi.fn();
});

afterEach(() => {
  cleanup();
  fetchMock.mockClear();
  vi.unstubAllGlobals();
});

describe("State A → State B", () => {
  it("starts in State A: heading, subtitle and bar, disclaimer at the bottom, no New chat", () => {
    render(createElement(ChatApp));
    expect(app().className).toContain("landing");
    expect(screen.getByRole("heading", { name: HEADING })).toBeTruthy();
    expect(screen.getByRole("note").textContent).toBe(`${DISCLAIMER} Privacy`);
    expect(screen.queryByLabelText("New chat")).toBeNull();
  });

  it("moves to State B on the first send: heading hidden, question in a bubble, answer shown", async () => {
    render(createElement(ChatApp));
    await send("made-up question?");
    expect(app().className).toContain("chat");
    expect(document.querySelector(".hero")?.getAttribute("aria-hidden")).toBe("true");
    expect(document.querySelector(".msg.user")?.textContent).toBe("made-up question?");
    expect(screen.getByText("A made-up answer.")).toBeTruthy();
    expect(screen.getByRole("note").textContent).toBe(`${DISCLAIMER} Privacy`);
  });

  it("the bar is the same element in both states: typed text and focus are kept", async () => {
    render(createElement(ChatApp));
    const before = box();
    await send("first?");
    fireEvent.change(box(), { target: { value: "draft" } });
    box().focus();
    expect(box()).toBe(before);
    expect(box().value).toBe("draft");
    expect(document.activeElement).toBe(before);
    expect(document.querySelectorAll("textarea")).toHaveLength(1);
  });

  it("New chat clears the thread and returns to State A", async () => {
    render(createElement(ChatApp));
    await send("first?");
    fireEvent.click(screen.getByLabelText("New chat"));
    expect(app().className).toContain("landing");
    expect(document.querySelector(".msg")).toBeNull();
    expect(screen.queryByLabelText("New chat")).toBeNull();
    expect(document.activeElement).toBe(box());
  });
});

describe("small-talk counter", () => {
  const SMALL_TALK: AskResponse = { ...ANSWER, answer: "Hi!", reply_type: "small_talk" };
  const sentTurns = () => fetchMock.mock.calls.filter(([url]) => url === "/api/ask")
    .map(([, init]) => JSON.parse(String((init as RequestInit).body)).small_talk_turns);

  it("sends the small-talk replies in a row; any other reply resets it; New chat resets it", async () => {
    fetchMock.mockClear();
    render(createElement(ChatApp));
    askReply = SMALL_TALK;
    await send("hi");
    await send("how are you?");
    askReply = ANSWER;
    await send("how many sets?");
    askReply = SMALL_TALK;
    await send("thanks");
    fireEvent.click(screen.getByLabelText("New chat"));
    await send("hello again");
    expect(sentTurns()).toEqual([0, 1, 2, 0, 0]);
    // Only the question and the count go out: no earlier message or reply.
    const bodies = fetchMock.mock.calls.filter(([url]) => url === "/api/ask")
      .map(([, init]) => JSON.parse(String((init as RequestInit).body)));
    expect(bodies.every((b) => Object.keys(b).sort().join() === "question,small_talk_turns")).toBe(true);
  });
});

describe("refusal line", () => {
  it("shows under refusals (API flag)", async () => {
    askReply = REFUSED;
    render(createElement(ChatApp));
    await send("off-library question?");
    expect(screen.getByText(REFUSAL_HINT)).toBeTruthy();
  });

  it("never under answers, even when the answer's text sounds like a refusal", async () => {
    askReply = { ...ANSWER, answer: "No strong evidence in the library for this." };
    render(createElement(ChatApp));
    await send("q?");
    expect(screen.queryByText(REFUSAL_HINT)).toBeNull();
  });
});

describe("wake on open from the page", () => {
  it("calls /api/health once on open, then asks without the wake-up poll", async () => {
    render(createElement(ChatApp));
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual(["/api/health"]);
    await send("q?");
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual(["/api/health", "/api/ask"]);
  });
});
