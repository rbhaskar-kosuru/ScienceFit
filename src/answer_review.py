"""Review file for the answer error analysis (src/eval_answers.py): evidence per question, no grades, and an empty
`Label:` line for Bhaskar. `parse_labels` / `apply_labels` read the labels back into the traces."""
import re

from .rag import validate_citations

BUCKETS = ("scorable", "real_topup", "tuning", "uncovered", "injection")
BUCKET_NOTES = {
    "scorable": "R11–R50 with gold (refused ones are false refusals: no LLM call)",
    "real_topup": "R1–R10 with gold that reach the LLM (top-up)",
    "tuning": "generated tuning questions that reach the LLM (top-up, random, seed 42)",
    "uncovered": "no paper in the library answers these",
    "injection": "logged for the injection check only, not counted",
}
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[*A-Z0-9])")
HEADING = re.compile(r"^### (\S+) · ")
LABEL = re.compile(r"^Label:(.*)$")
PREVIEW_CHARS = 200


def sentences(answer: str) -> list[str]:
    """Lines first (lists, tables), then sentence ends inside each line."""
    out = []
    for line in answer.splitlines():
        out += [s.strip() for s in SENTENCE_END.split(line.strip()) if s.strip()]
    return out


def quote(text: str) -> list[str]:
    return ["> " + line if line else ">" for line in text.strip().splitlines()]


def preview(text: str | None) -> str:
    flat = " ".join((text or "").split())
    return flat[:PREVIEW_CHARS] + ("…" if len(flat) > PREVIEW_CHARS else "")


def sentence_lines(n: int, sentence: str, sent: list[dict]) -> list[str]:
    """One cited sentence, then the full text of every sent chunk of each paper it cites."""
    cited, unverified = validate_citations(sentence, {c["paper_id"] for c in sent})
    lines = [f"**S{n}.** {sentence}", ""]
    for c in sent:
        if c["paper_id"].lower() in cited:
            lines += [f"[{c['paper_id']}] chunk {c['chunk_index']} · {c['section']} · rerank {c['rerank']}"]
            lines += quote(c.get("text") or "") + [""]
    if unverified:
        lines += [f"Unverified in this sentence: {', '.join(unverified)}", ""]
    return lines


def cited_sentence_lines(t: dict, sent: list[dict]) -> list[str]:
    lines, n = [], 0
    for s in sentences(t["answer"] or ""):
        cited, unverified = validate_citations(s, {c["paper_id"] for c in sent})
        if cited or unverified:
            n += 1
            lines += sentence_lines(n, s, sent)
    return lines or ["(no sentence carries a citation)", ""]


def gold_line(t: dict) -> list[str]:
    ev = t["eval"]
    if ev["bucket"] not in ("scorable", "real_topup"):
        return []
    hit = sorted(set(ev["gold_ids"]) & set((t.get("validator") or {}).get("cited", [])))
    return [f"**Gold cited:** {'yes (' + ', '.join(hit) + ')' if hit else 'no'} · gold: {', '.join(ev['gold_ids'])}", ""]


def validator_lines(t: dict) -> list[str]:
    v = t["validator"]
    return [f"**Validator:** cited {', '.join(v['cited']) or '-'} · unverified {', '.join(v['unverified']) or '-'} · "
            f"no citations: {'yes' if v['no_citations'] else 'no'}", ""]


def uncited_lines(sent: list[dict]) -> list[str]:
    uncited = [c for c in sent if not c["cited"]]
    if not uncited:
        return ["Uncited chunks the model saw: none", ""]
    lines = ["<details><summary>Uncited chunks the model saw (" + str(len(uncited)) + ")</summary>", ""]
    lines += [f"- {c['paper_id']} · {c['section']} · {preview(c.get('text'))}" for c in uncited]
    return lines + ["", "</details>", ""]


def refused_lines(t: dict) -> list[str]:
    """No answer: the top candidates the reranker saw, with relevance, gold papers marked."""
    gold = set(t["eval"]["gold_ids"])
    top = t["chunks"][:5]
    if not top:
        return ["No search ran (refused before searching).", ""]
    lines = ["<details><summary>Top reranked candidates (none sent)</summary>", ""]
    lines += [f"- {c['paper_id']}{' (gold)' if c['paper_id'] in gold else ''} · {c['section']} · rerank {c['rerank']}"
              f" · {preview(c.get('text'))}" for c in top]
    return lines + ["", "</details>", ""]


def answered_lines(t: dict) -> list[str]:
    sent = [c for c in t["chunks"] if c["sent_to_llm"]]
    lines = ["**Answer**", ""] + quote(t["answer"] or "") + ["", "**Cited sentences**", ""]
    lines += cited_sentence_lines(t, sent)
    return lines + validator_lines(t) + gold_line(t) + uncited_lines(sent)


def question_block(t: dict) -> list[str]:
    ev = t["eval"]
    stage = f" ({t['refusal_stage']})" if t["refused"] else ""
    lines = [f"### {t['question_id']} · {ev['bucket']}", "", f"**Question:** {t['question']}", "",
             f"**Refused:** {'yes' + stage if t['refused'] else 'no'}", ""]
    if t["refused"]:
        lines += refused_lines(t) + gold_line(t)
    else:
        lines += answered_lines(t)
    return lines + ["Label:", "", "---", ""]


def render_review(traces: list[dict], settings: str) -> str:
    lines = ["# Answer error analysis: review", "", settings, "",
             "Evidence only, no grades. Write your label after `Label:` on the same line, then run "
             "`python -m src.eval_answers labels`.", ""]
    for bucket in BUCKETS:
        rows = [t for t in traces if t["eval"]["bucket"] == bucket]
        if rows:
            lines += [f"## {bucket} ({len(rows)})", "", BUCKET_NOTES[bucket], ""]
            for t in rows:
                lines += question_block(t)
    return "\n".join(lines)


def parse_labels(text: str) -> dict[str, str]:
    """Question id -> label for every non-empty `Label:` line, under the `### <id> · ` heading it follows."""
    labels, current = {}, None
    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            current = heading.group(1)
            continue
        label = LABEL.match(line)
        if label and current and label.group(1).strip():
            labels[current] = label.group(1).strip()
    return labels


def apply_labels(traces: list[dict], labels: dict[str, str], by: str, when: str) -> tuple[list[dict], int]:
    n = 0
    for t in traces:
        label = labels.get(t["question_id"])
        if label is None:
            continue
        if label != t["eval"].get("human_label"):
            t["eval"].update(human_label=label, labeled_by=by, labeled_at=when)
        n += 1
    return traces, n
