// Guard 3: wake the API when the page opens, without flooding /api/health. One call per tab (sessionStorage,
// plus a module flag for when storage is blocked), only while the tab is visible; a hidden tab calls once when
// it first becomes visible. One optional second call on the first focus of the question box, only if the
// first call failed or said waking.

export const WAKE_KEY = "sciencefit-woke";
const WAKE_REQUEST_MS = 8_000;

export type WakeStatus = "ok" | "waking";

type WakeDeps = {
  doc: Pick<Document, "visibilityState" | "addEventListener" | "removeEventListener">;
  storage: Storage | null;
  onResult: (status: WakeStatus) => void;
};

let calledThisPage = false;
let lastStatus: WakeStatus | null = null;
let focusCallDone = false;

async function pingHealth(): Promise<WakeStatus> {
  try {
    const response = await fetch("/api/health", { cache: "no-store", signal: AbortSignal.timeout(WAKE_REQUEST_MS) });
    return response.status === 200 ? "ok" : "waking";
  } catch {
    return "waking";
  }
}

function alreadyCalled(storage: Storage | null): boolean {
  if (calledThisPage) return true;
  try {
    return storage?.getItem(WAKE_KEY) === "1";
  } catch {
    return false;
  }
}

function markCalled(storage: Storage | null): void {
  calledThisPage = true;
  try {
    storage?.setItem(WAKE_KEY, "1");
  } catch {
    // storage blocked: the module flag still stops a second call on this page
  }
}

async function callOnce(deps: WakeDeps): Promise<void> {
  if (alreadyCalled(deps.storage)) return;
  markCalled(deps.storage);
  lastStatus = await pingHealth();
  deps.onResult(lastStatus);
}

/** Calls /api/health once per tab when the page is visible. Returns a cleanup for the visibility listener. */
export function wakeOnOpen(deps: WakeDeps): () => void {
  if (deps.doc.visibilityState === "visible") {
    void callOnce(deps);
    return () => {};
  }
  const onVisible = () => {
    if (deps.doc.visibilityState !== "visible") return;
    deps.doc.removeEventListener("visibilitychange", onVisible);
    void callOnce(deps);
  };
  deps.doc.addEventListener("visibilitychange", onVisible);
  return () => deps.doc.removeEventListener("visibilitychange", onVisible);
}

/** First focus of the question box: one more call, only if the page-open call failed or said waking. */
export async function wakeOnFirstFocus(onResult: (status: WakeStatus) => void): Promise<void> {
  if (focusCallDone || lastStatus !== "waking") return;
  focusCallDone = true;
  lastStatus = await pingHealth();
  onResult(lastStatus);
}

/** Tests only. */
export function resetWake(): void {
  calledThisPage = false;
  lastStatus = null;
  focusCallDone = false;
}
