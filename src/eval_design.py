"""Study-design labels: a hand-checked set and the accuracy of the design rule against it (DL4/DL5).

    python -m src.eval_design propose        # write evals/design/labels_v1.csv from the manifest (before a rule change)
    python -m src.eval_design refresh        # re-read the rule's inputs into the set; labels and confirmations kept
    python -m src.eval_design measure        # today's labels vs the rule, on clear and unclear papers; no LLM
    python -m src.eval_design measure --llm  # also rule + LLM tiebreaker on flagged papers (cached, capped calls)

The CSV holds ids, labels and evidence counts, never paper text. `today` is the label the manifest held when the set
was written (the old rule). Clear = the sources agree and at least two of them say something; unclear = they
disagree or only one speaks. Unclear labels are "unconfirmed" until Bhaskar confirms them, then "confirmed".
"""
import argparse
import copy
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config, curate, design, manifest

LABELS_PATH = config.ROOT / "evals" / "design" / "labels_v1.csv"
RESULT_PATH = config.ROOT / "evals" / "runs" / "design_eval.json"
COLUMNS = ["paper_id", "label", "status", "confirmation", "today", "title_says", "pubmed_says", "keyword",
           "broad_review", "counts", "text_source", "evidence", "note"]
MAX_LLM_CALLS = 40

# Papers whose label was checked by reading the stored text (here or in PR #28): (label, note). Notes paraphrase,
# never quote. The status still comes from the sources, except for the three PR #28 confirmed.
HAND = {
    "behm_2017": ("meta_analysis", "PR #28: pools effect sizes with random effects; PubMed tags it only Review"),
    "arntz_2022": ("meta_analysis", "PR #28: meta-analysis with heterogeneity tests; PubMed only Systematic Review"),
    "lea_2022": ("meta_analysis", "PR #28: random-effects meta-analysis with forest plots; PubMed only Systematic Review"),
    "bazvalle_2022": ("meta_analysis", "methods describe a systematic review with meta-analysis (random-effects "
                                       "model); the title says only systematic review"),
    "behm_2023": ("narrative_review", "title declares a narrative review; PubMed tags it Meta-Analysis; no forest plot "
                                      "or random effects in the text"),
    "aslam_2025": ("narrative_review", "the text says the review takes a narrative approach with a structured search"),
    "granacher_2016": ("scoping_review", "the text calls itself a scoping review; PubMed tags it Review. Was "
                                         "narrative_review in the first draft of this set (the LLM tiebreaker caught "
                                         "it), then systematic_review until scoping_review existed"),
    "granacher_2022": ("scoping_review", "title and PubMed both say scoping review; was systematic_review until "
                                         "scoping_review existed"),
    "schoenfeld_2021": ("narrative_review", "re-examines the repetition continuum by discussing other meta-analyses; "
                                            "no search of its own"),
    "das_2022": ("systematic_review", "calls itself a systematic review (PRISMA); one sentence says meta-analysis; "
                                      "no forest plot or random effects"),
    "zouita_2023": ("systematic_review", "the methods say a systematic review and not a meta-analysis was done"),
}
CONFIRMED = {"behm_2017", "arntz_2022", "lea_2022"}  # Facts in the task: known wrong under the old rule


@dataclass
class Label:
    paper_id: str
    label: str
    status: str  # clear / unclear
    confirmation: str  # "" for clear, "unconfirmed" until Bhaskar confirms an unclear one, then "confirmed"
    today: str
    title_says: str  # the rule's inputs, so the set can be re-scored without the papers ("" = said nothing)
    pubmed_says: str
    keyword: str
    broad_review: str  # "1" for an umbrella or scoping review title
    counts: str  # marker counts as JSON
    text_source: str
    evidence: str
    note: str = ""

    def as_evidence(self) -> design.Evidence:
        return design.Evidence(self.title_says or None, self.pubmed_says or None, json.loads(self.counts),
                               self.keyword, self.text_source, self.broad_review == "1")


def load_labels(path: Path = LABELS_PATH) -> list[Label]:
    with path.open(newline="") as f:
        return [Label(**row) for row in csv.DictReader(f)]


def write_labels(labels: list[Label], path: Path = LABELS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(asdict(label) for label in labels)
    return path


def detect(records: list[dict], dirs: dict | None = None, tiebreak=None) -> dict[str, dict]:
    """The rule's design and evidence for each record (copies: the manifest is not touched)."""
    work = copy.deepcopy(records)
    curate.redesign(work, dirs, tiebreak)
    return {r["paper_id"]: r for r in work}


def summary(record: dict) -> str:
    ev = record["design_evidence"]
    counts = ", ".join(f"{k} {v}" for k, v in ev.get("counts", {}).items() if v)
    return (f"title: {ev.get('title') or '-'}; pubmed: {'/'.join(record.get('pubtypes') or []) or '-'}; "
            f"markers: {ev.get('markers') or '-'} ({counts or 'none'}); text: {ev.get('text_source')}")


def speakers(ev: dict) -> int:
    """Sources that say something: title, PubMed (its catch-all Review only alone), markers; keyword without PubMed."""
    said = [ev.get("title"), ev.get("pubmed"), ev.get("markers")]
    if ev.get("pubmed") == "narrative_review" and (ev.get("rule") in design.REVIEWS):
        said[1] = None
    return sum(bool(s) for s in said) + (not ev.get("pubmed") and ev.get("keyword") not in (None, "other"))


def propose_one(today: dict, detected: dict) -> Label:
    ev = detected["design_evidence"]
    pid = today["paper_id"]
    clear = (not ev["disagree"] and speakers(ev) >= 2) or pid in CONFIRMED
    label, note = HAND.get(pid, (detected["design"], ""))
    broad = design.TITLE_BROAD_SR.search(today.get("title") or "")
    return Label(pid, label, "clear" if clear else "unclear", "" if clear else "unconfirmed", today["design"],
                 ev["title"] or "", ev["pubmed"] or "", ev["keyword"], "1" if broad else "", json.dumps(ev["counts"]),
                 ev["text_source"], summary(detected), note)


def refresh(labels: list[Label], records: list[dict], dirs: dict | None = None) -> list[Label]:
    """The set with the rule's inputs read again (after a marker or title change); the hand-set fields (label,
    status, confirmation, today, note) are kept."""
    by_id = {r["paper_id"]: r for r in records}
    detected = detect([by_id[lab.paper_id] for lab in labels], dirs)
    fresh = {lab.paper_id: propose_one(by_id[lab.paper_id], detected[lab.paper_id]) for lab in labels}
    keep = ("label", "status", "confirmation", "today", "note")
    return [Label(**{**asdict(fresh[lab.paper_id]), **{k: getattr(lab, k) for k in keep}}) for lab in labels]


def rule_on_labels(labels: list[Label]) -> dict[str, str]:
    """The design rule re-run from the inputs stored in the set (no papers, no LLM)."""
    return {lab.paper_id: design.decide(lab.as_evidence())[0] for lab in labels}


def propose(records: list[dict], dirs: dict | None = None) -> list[Label]:
    included = sorted(manifest.included(records), key=lambda r: r["paper_id"])
    detected = detect(included, dirs)
    return [propose_one(r, detected[r["paper_id"]]) for r in included]


def accuracy(labels: list[Label], predicted: dict[str, str]) -> dict:
    """Correct / total per status, for a {paper_id: design} prediction."""
    out = {}
    for status in ("clear", "unclear"):
        group = [lab for lab in labels if lab.status == status]
        correct = sum(predicted.get(lab.paper_id) == lab.label for lab in group)
        out[status] = {"correct": correct, "total": len(group), "wrong": [lab.paper_id for lab in group
                                                                           if predicted.get(lab.paper_id) != lab.label]}
    return out


def compare(labels: list[Label], rule: dict[str, str], with_llm: dict[str, str]) -> list[dict]:
    """Papers where the LLM changed the rule's label: fixed, broke, or changed (wrong both ways)."""
    truth = {lab.paper_id: lab.label for lab in labels}
    rows = []
    for pid in sorted(p for p in rule if with_llm.get(p) != rule[p]):
        kind = "fixed" if with_llm[pid] == truth.get(pid) else "broke" if rule[pid] == truth.get(pid) else "changed"
        rows.append({"paper_id": pid, "label": truth.get(pid), "rule": rule[pid], "llm": with_llm[pid], "kind": kind})
    return rows


def measure(labels: list[Label], records: list[dict], llm: bool = False) -> dict:
    ids = {lab.paper_id for lab in labels}
    records = [r for r in records if r["paper_id"] in ids]
    detected = detect(records)
    rule = {pid: r["design"] for pid, r in detected.items()}
    flagged = sorted(pid for pid, r in detected.items() if r["design_conflict"])
    result = {"today": accuracy(labels, {lab.paper_id: lab.today for lab in labels}),
              "rule": accuracy(labels, rule), "flagged": flagged}
    if llm:
        from .design_llm import Tiebreaker
        tb = Tiebreaker(max_calls=MAX_LLM_CALLS)
        with_llm = detect(records, tiebreak=tb)
        result.update(rule_llm=accuracy(labels, {p: r["design"] for p, r in with_llm.items()}),
                      llm_changes=compare(labels, rule, {p: r["design"] for p, r in with_llm.items()}),
                      llm_answers={p: r["design_evidence"].get("llm") for p, r in with_llm.items() if p in flagged},
                      llm_stats=tb.stats, llm_stopped=tb.stopped)
    return result


def print_result(result: dict) -> None:
    for name in ("today", "rule", "rule_llm"):
        if name in result:
            parts = [f"{s} {v['correct']}/{v['total']} (wrong: {', '.join(v['wrong']) or '-'})"
                     for s, v in result[name].items()]
            print(f"{name:9s} " + "; ".join(parts))
    print(f"flagged by the audit: {len(result['flagged'])}: {', '.join(result['flagged'])}")
    for row in result.get("llm_changes", []):
        print(f"  LLM {row['kind']}: {row['paper_id']} rule {row['rule']} -> llm {row['llm']} (label {row['label']})")
    if "llm_stats" in result:
        print(f"LLM: {result['llm_stats']}" + (f"; stopped: {result['llm_stopped']}" if result["llm_stopped"] else ""))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Design labels and the design rule's accuracy.")
    ap.add_argument("step", choices=["propose", "refresh", "measure"])
    ap.add_argument("--llm", action="store_true", help=f"measure rule + LLM tiebreaker (≤ {MAX_LLM_CALLS} calls)")
    args = ap.parse_args(argv)
    records = manifest.load()
    if args.step == "propose":
        print(f"Wrote {write_labels(propose(records))}")
        return
    if args.step == "refresh":
        print(f"Wrote {write_labels(refresh(load_labels(), records))}")
        return
    result = measure(load_labels(), records, llm=args.llm)
    print_result(result)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
