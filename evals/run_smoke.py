"""Smoke eval: run each question in smoke.json through RAG().ask() and report refusals and citations.

    mkdir -p evals/runs
    python -m evals.run_smoke > evals/runs/new.txt
    python -m evals.run_smoke --model MODEL --base-url URL --prompt-version v1   # override .env / defaults
    API_SHARED_SECRET=… python -m evals.run_smoke --url https://<api-host>         # the deployed API instead

With --url the questions go to the API's POST /ask (header X-API-Secret from API_SHARED_SECRET in the environment;
never printed). It first polls GET /health until 200 (a sleeping host wakes; the same header, so the API shows its
details) and prints the wake time, the API's prompt version and each answer's time. The API returns no excerpts or token counts, so those lines are empty in that mode.

A case passes if it must refuse and did, if it expects small talk (Q6) and got a small-talk reply with no sources and
no citations, or if it answered and cited at least one expected paper. Local runs sort each message first with the
production sorter (src/small_talk.py, replies cached in evals/runs/small_talk_sort_cache.json) when
SMALL_TALK_ENABLED.
It also shows the sections of cited chunks and flags answers cited only from introduction chunks, which
describe other studies (a pass/fail it doesn't change). The excerpts the model saw follow each answer, so keep
outputs in evals/runs/ (gitignored: no paper text in the repo). A question that errors or comes back empty is
flagged, and the last line says how many of the questions were answered. Generation uses LLM_TEMPERATURE and LLM_SEED.
"""
import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

CASES = Path(__file__).with_name("smoke.json")
EXCERPT = re.compile(r'<excerpt id="([^"]+)"(?: section="([^"]+)")?( secondhand="true")?>\n(.*?)\n</excerpt>', re.S)


class Recorder:
    """Passes generate() calls to the client and keeps the last prompt, so the report shows what the model saw."""
    def __init__(self, client):
        self.client = client
        self.prompt = ""

    def generate(self, system: str, prompt: str) -> str:
        from src.eval_claim_check import pace  # Groq: 10 requests a minute per model
        self.prompt = prompt
        pace(getattr(self.client, "model", "?"))
        return self.client.generate(system, prompt)


@dataclass
class RemoteAPI:
    """The deployed API as the thing that answers: same dict as RAG.ask. Errors name the status, never the URL."""
    url: str
    secret: str = ""
    timeout: float = 150
    prompt: str = ""  # no excerpts over the API
    prompt_version: str = "?"  # from /health; only shown with a valid secret

    @property
    def headers(self) -> dict:
        return {"X-API-Secret": self.secret} if self.secret else {}

    def wait_healthy(self, limit: float = 180, every: float = 3) -> float:
        import requests
        start = time.monotonic()
        while time.monotonic() - start < limit:
            try:
                r = requests.get(f"{self.url}/health", headers=self.headers, timeout=30)
                if r.status_code == 200:
                    self.prompt_version = str(r.json().get("prompt_version", "?"))
                    return time.monotonic() - start
            except (requests.RequestException, ValueError):
                pass
            time.sleep(every)
        raise SystemExit(f"API /health not 200 after {limit:.0f} s")

    def ask(self, question: str) -> dict:
        import requests
        headers = self.headers
        try:
            r = requests.post(f"{self.url}/ask", json={"question": question}, headers=headers, timeout=self.timeout)
        except requests.RequestException as e:
            raise RuntimeError(f"API /ask: {type(e).__name__}") from None
        if r.status_code != 200:
            raise RuntimeError(f"API /ask: HTTP {r.status_code}")
        return r.json()


def excerpts(prompt: str) -> list[dict]:
    return [{"id": pid, "section": section or "unknown", "secondhand": bool(mark), "text": text}
            for pid, section, mark, text in EXCERPT.findall(prompt)]


def check(case: dict, res: dict) -> dict:
    retrieved = [s["paper_id"] for s in res["sources"]]
    cited = [s["paper_id"] for s in res["sources"] if s["cited"]]
    cited_sections = {s["paper_id"]: [c["section"] for c in s.get("chunks", [])] for s in res["sources"] if s["cited"]}
    all_sections = [sec for secs in cited_sections.values() for sec in secs]
    expected = set(case.get("expect_any", []))
    if case.get("must_refuse"):
        passed = res["refused"]
    elif case.get("expect") == "small_talk":
        passed = is_small_talk(res)
    else:
        passed = not res["refused"] and bool(expected & set(cited))
    return {"passed": passed, "refused": res["refused"], "retrieved": retrieved, "cited": cited,
            "unverified": res["unverified_citations"], "expected_retrieved": bool(expected & set(retrieved)),
            "cited_sections": cited_sections,
            "intro_only": bool(all_sections) and all(sec == "introduction" for sec in all_sections)}


def is_small_talk(res: dict) -> bool:
    """A small-talk reply: not refused, typed small_talk, no sources, no citations (checked in the text too)."""
    return (not res["refused"] and res.get("reply_type") == "small_talk" and not res["sources"]
            and not res["unverified_citations"] and "[" not in res["answer"])


def expectation(case: dict) -> str:
    if case.get("must_refuse"):
        return "must refuse"
    if case.get("expect") == "small_talk":
        return "small talk (no sources, no citations)"
    return " | ".join(case["expect_any"])


def report(case: dict, res: dict, result: dict, shown: list[dict]) -> str:
    expect = expectation(case)
    lines = [
        f"{case['id']}  {'PASS' if result['passed'] else 'FAIL'}  {case['question']}",
        f"    expected:   {expect}",
        f"    refused:    {'yes' if result['refused'] else 'no'}",
    ]
    if case.get("expect_any"):
        lines.append(f"    expected paper retrieved: {'yes' if result['expected_retrieved'] else 'no'}")
    lines += [
        f"    retrieved:  {', '.join(result['retrieved']) or '-'}",
        f"    cited:      {', '.join(result['cited']) or '-'}",
        f"    sections:   " + ("; ".join(f"{pid}: {', '.join(secs)}" for pid, secs in result["cited_sections"].items()) or "-"),
        f"    unverified: {', '.join(result['unverified']) or '-'}",
    ]
    if result["intro_only"]:
        lines.append("    WARNING:    cited only from introduction chunks (background, not the papers' own findings)")
    lines += [
        "    answer:     " + res["answer"].strip().replace("\n", "\n                "),
        f"    excerpts:   {len(shown)}",
    ]
    for e in shown:
        lines += [f"      [{e['id']}] section: {e['section']}{' secondhand' if e['secondhand'] else ''}", "        " + e["text"].replace("\n", "\n        ")]
    return "\n".join(lines)


def local_answerer(args, config):
    """RAG over the local index, with a Recorder so the report shows the excerpts the model saw."""
    from src.llm import LLMClient
    from src.rag import RAG  # the reranker loads in RAG(); kept out of import so tests can use check()
    recorder = Recorder(LLMClient(base_url=args.base_url, model=args.model))
    print(f"LLM_MODEL: {recorder.client.model}\nPROMPT_VERSION: {args.prompt_version}\n")
    rag = RAG(generate=recorder.generate, prompt_version=args.prompt_version)
    if config.SMALL_TALK_ENABLED:
        from src.eval_small_talk import cached_sorter
        rag.sorter = cached_sorter()
    return rag.ask, recorder


def remote_answerer(url: str):
    api = RemoteAPI(url=url.rstrip("/"), secret=os.getenv("API_SHARED_SECRET") or "")
    print(f"API: live (secret set: {bool(api.secret)})")
    print(f"wake: /health 200 after {api.wait_healthy():.1f} s")
    print(f"PROMPT_VERSION (API): {api.prompt_version}\n", flush=True)
    return api.ask, api


def run_case(ask, recorder, case: dict) -> tuple[str | None, bool, str]:
    """(problem, passed, printed block) for one question; problem is None when it answered."""
    from src.redact import redact
    recorder.prompt = ""  # a refusal sends no prompt
    start = time.monotonic()
    try:
        res = ask(case["question"])
        problem = None if res["answer"].strip() else "empty answer"
    except Exception as e:  # one failed question must not hide the others
        problem = f"{type(e).__name__}: {redact(e)}"
    if problem:
        return problem, False, f"{case['id']}  ERROR  {case['question']}\n    {problem}\n"
    result = check(case, res)
    block = report(case, res, result, excerpts(recorder.prompt)) + f"\n    time:       {time.monotonic() - start:.1f} s"
    return None, result["passed"], block + "\n"


def main(argv: list[str] | None = None) -> None:
    from src import config

    ap = argparse.ArgumentParser(description="Run the smoke eval.")
    ap.add_argument("--model", help="default: LLM_MODEL")
    ap.add_argument("--base-url", help="default: LLM_BASE_URL")
    ap.add_argument("--prompt-version", default=config.LLM_PROMPT_VERSION, help="default: LLM_PROMPT_VERSION")
    ap.add_argument("--url", help="ask a deployed API instead of the local index (secret: API_SHARED_SECRET env)")
    args = ap.parse_args(argv)

    ask, recorder = remote_answerer(args.url) if args.url else local_answerer(args, config)
    cases = json.loads(CASES.read_text())
    passed, failed = 0, []
    for case in cases:
        problem, case_passed, block = run_case(ask, recorder, case)
        if problem:
            failed.append(case["id"])
        passed += case_passed
        print(block, flush=True)
    print(f"Answered {len(cases) - len(failed)} of {len(cases)}" + (f"  NOT ANSWERED: {', '.join(failed)}" if failed else ""))
    print(f"Passed {passed}/{len(cases)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
