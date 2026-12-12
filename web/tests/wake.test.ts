import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resetWake, wakeOnFirstFocus, wakeOnOpen, type WakeStatus } from "@/lib/wake";

// Guard 3: one /api/health call per tab, only when visible.

class FakeDoc {
  visibilityState: DocumentVisibilityState = "visible";
  private listeners = new Set<() => void>();
  addEventListener(_type: string, listener: () => void) {
    this.listeners.add(listener);
  }
  removeEventListener(_type: string, listener: () => void) {
    this.listeners.delete(listener);
  }
  show(state: DocumentVisibilityState) {
    this.visibilityState = state;
    for (const listener of [...this.listeners]) listener();
  }
  get listenerCount() {
    return this.listeners.size;
  }
}

class FakeStorage {
  private data = new Map<string, string>();
  getItem(key: string) {
    return this.data.get(key) ?? null;
  }
  setItem(key: string, value: string) {
    this.data.set(key, value);
  }
}

const blockedStorage = {
  getItem: () => { throw new Error("blocked"); },
  setItem: () => { throw new Error("blocked"); },
} as unknown as Storage;

const fetchMock = vi.fn();
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));
const results: WakeStatus[] = [];
const onResult = (status: WakeStatus) => results.push(status);

function open(doc: FakeDoc, storage: Storage | null = new FakeStorage() as unknown as Storage) {
  return wakeOnOpen({ doc: doc as unknown as Document, storage, onResult });
}

beforeEach(() => {
  resetWake();
  results.length = 0;
  fetchMock.mockResolvedValue(new Response(JSON.stringify({ status: "ok" }), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  fetchMock.mockReset();
  vi.unstubAllGlobals();
});

describe("wake on page open", () => {
  it("calls /api/health once when the tab is visible", async () => {
    open(new FakeDoc());
    await flush();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/health");
    expect(results).toEqual(["ok"]);
  });

  it("calls once per tab: a second open (reload) in the same tab does not call", async () => {
    const storage = new FakeStorage() as unknown as Storage;
    open(new FakeDoc(), storage);
    await flush();
    resetWake(); // a reload starts a fresh module; sessionStorage survives
    open(new FakeDoc(), storage);
    await flush();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("storage blocked: still one call per page", async () => {
    open(new FakeDoc(), blockedStorage);
    open(new FakeDoc(), blockedStorage);
    await flush();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("hidden tab: no call until it first becomes visible, then exactly one", async () => {
    const doc = new FakeDoc();
    doc.visibilityState = "hidden";
    open(doc);
    await flush();
    expect(fetchMock).not.toHaveBeenCalled();
    doc.show("hidden");
    expect(fetchMock).not.toHaveBeenCalled();
    doc.show("visible");
    doc.show("hidden");
    doc.show("visible");
    await flush();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(doc.listenerCount).toBe(0);
  });

  it("cleanup removes the visibility listener", () => {
    const doc = new FakeDoc();
    doc.visibilityState = "hidden";
    const cleanup = open(doc);
    cleanup();
    expect(doc.listenerCount).toBe(0);
  });
});

describe("second call on first focus", () => {
  it("only if the first call said waking, and only once", async () => {
    fetchMock.mockResolvedValueOnce(new Response("{}", { status: 503 }));
    open(new FakeDoc());
    await flush();
    await wakeOnFirstFocus(onResult);
    await wakeOnFirstFocus(onResult);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(results).toEqual(["waking", "ok"]);
  });

  it("counts a failed first call as waking", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("fetch failed"));
    open(new FakeDoc());
    await flush();
    await wakeOnFirstFocus(onResult);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("never if the first call said ok", async () => {
    open(new FakeDoc());
    await flush();
    await wakeOnFirstFocus(onResult);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
