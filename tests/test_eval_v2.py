"""Question sets v2: R11-R50 word for word, review file format and tick parsing, held-out v2 filters, token log.
Offline: no LLM, no Qdrant."""
import json
from collections import Counter

from src import eval_questions as eq
from src import eval_v2 as v2

# Bhaskar's list from the task, character for character (incl. "girls ?" and "and How").
EXPECTED_R11_R50 = {
    "R11": "Is it really important to train to failure for best muscle hypertrophy?",
    "R12": "Can I start high-rep strength training for my parents who are older?",
    "R13": "What age will be the best to start lifting weights?",
    "R14": "Can we make a 3-year-old kid start lifting weights?",
    "R15": "Is training legs thrice a week better than twice a week?",
    "R16": "If I'm lifting heavy, does range of motion really matter?",
    "R17": "If I'm taking protein only 1 g per 1 kg of body weight, but my strength training is consistent, can I still "
           "see results?",
    "R18": "If I'm skinny fat and I have belly fat and love handles, does strength training help, or should I do "
           "cardio?",
    "R19": "For biceps, bicep curls or hammer curls: which one builds more thickness?",
    "R20": "Do women get bulky if they lift weights?",
    "R21": "Can women lift weights during periods?",
    "R22": "If I'm bulking but I do ab exercises, can I lose belly fat?",
    "R23": "Should I take protein before my workout or after the workout?",
    "R24": "I don't have machines in my gym. Can I still grow muscles using dumbbells?",
    "R25": "How long should I do a workout for better results?",
    "R26": "Do I need to follow a training program, or just lift weights randomly?",
    "R27": "Is it okay if I train after 10 pm?",
    "R28": "If I don't warm up before lifting weights, will I be injured?",
    "R29": "Is it okay if I don't have gym clothes to start lifting weights?",
    "R30": "I feel tired with my workouts. Should I stop them or continue?",
    "R31": "My body aches after a day of working out at the gym. Should I stop?",
    "R32": "Does functional training or strength training help my athletic performance?",
    "R33": "Does working out help with migraine?",
    "R34": "If I have diabetes, does strength training help reduce my blood sugar?",
    "R35": "My mom has diabetes. Should I tell her to do cardio or lift weights?",
    "R36": "Does cycling help build calves?",
    "R37": "Incline chest press or flat bench press: which one builds more upper chest?",
    "R38": "Do I need to take pre-workout before doing exercise?",
    "R39": "I eat rice and Greek yogurt before going to the gym. Is it fine?",
    "R40": "My ankles hurt if I do incline walking. Is it normal?",
    "R41": "What are the best exercises to slim down love handles?",
    "R42": "Best exercises to tone legs for girls ?",
    "R43": "My mom is losing balance when she walks. Should she start training because she's obese?",
    "R44": "How do I build myself without weights at home?",
    "R45": "Can you explain the correct form for bench press?",
    "R46": "Does taking zinc help if I'm lifting weights?",
    "R47": "Will I lose my hair if I take creatine monohydrate?",
    "R48": "Does velocity-based training really help my performance in cricket?",
    "R49": "What is blood flow restriction and How does it help with my training?",
    "R50": "If I have 5 reps in reserve, can I still build my muscle?",
}


def test_new_real_questions_are_word_for_word():
    assert {r["id"]: r["question"] for r in v2.new_rows()} == EXPECTED_R11_R50


def test_committed_v2_file_matches_the_list_and_keeps_v1():
    rows = eq.read_jsonl(v2.REAL_V2)
    assert [r["id"] for r in rows] == [f"R{i}" for i in range(1, 51)]
    assert {r["id"]: r["question"] for r in rows[10:]} == EXPECTED_R11_R50
    v1 = eq.read_jsonl(v2.REAL_V1)
    assert [{k: r[k] for k in ("id", "question", "gold")} for r in rows[:10]] == \
           [{k: r[k] for k in ("id", "question", "gold")} for r in v1]
    assert {r["set"] for r in rows} == {"v2"}


def test_build_real_v2_keeps_v1_gold_and_marks_unticked_as_no_gold():
    v1 = [{"id": "R1", "question": "a", "gold": ["x_2020"], "no_gold": False, "split": "real"}]
    rows = v2.build_real_v2(v1, {"R11": ["y_2021"]})
    assert rows[0]["gold"] == ["x_2020"] and rows[0]["set"] == "v2"
    assert rows[1]["gold"] == ["y_2021"] and not rows[1]["no_gold"]
    assert rows[2]["gold"] == [] and rows[2]["no_gold"] and len(rows) == 41


def test_review_v2_format_numbers_candidates_and_marks_empty_questions():
    papers = {"a_2020": {"title": "Paper A"}, "b_2021": {"title": "Paper B"}}
    qs = [{"id": "R11", "question": "Q one?"}, {"id": "R12", "question": "Q two ?"}]
    text = v2.write_review_v2(qs, {"R11": [{"paper_id": "a_2020", "reason": "fits"},
                                           {"paper_id": "b_2021", "reason": "partly"}]}, papers)
    assert text == ("## R11: Q one?\n- [ ] 1. a_2020 — Paper A — fits\n- [ ] 2. b_2021 — Paper B — partly\n\n"
                    "## R12: Q two ?\n- (no candidates)\n")
    assert v2.parse_review_v2(text) == {"R11": [], "R12": []}


def test_parse_review_v2_accepts_x_X_space_and_empty_boxes():
    text = ("## R11: Q?\n- [x] 1. a_2020 — A — r\n- [ ] 2. b_2021 — B — r\n- [] 3. c_2022 — C — r\n"
            "- [X] 4. d_2023a — D — r\n\n## R12: Q?\n- [] 1. a_2020 — A — r\n\n## R13: Q?\n- (no candidates)\n")
    assert v2.parse_review_v2(text) == {"R11": ["a_2020", "d_2023a"], "R12": [], "R13": []}


class ScriptedLLM:
    """Answers the ask call with the passage's first word, the plain call with a question built from it."""
    model, extra_params = "m", {}

    def __init__(self):
        self.last_usage = {}

    def generate(self, system, prompt):
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        if system == eq.ASK_SYSTEM:
            return prompt.split("<<<\n")[1].split()[0]
        word = prompt.split("Question: ")[1].split()[0]
        return "How many groups should I train?" if word == "methods" else f"Does {word} help strength?"


def fake_chunk(paper, i, section="results", word=None):
    text = (word or f"{paper}x{i}") + " " + "lifting builds strength in trained adults over many weeks " * 10
    return {"paper": paper, "chunk_index": i, "section": section, "text_source": "abstract",
            "design": "rct", "first_author": "Zed Q", "text": text}


def test_heldout_v2_follows_b13_and_does_not_repeat_the_existing_set(tmp_path):
    chunks = eq.with_positions(
        [fake_chunk("a_2020", 0, "introduction"), fake_chunk("a_2020", 1), fake_chunk("a_2020", 2)]
        + [fake_chunk("b_2021", 0, word="methods"), fake_chunk("b_2021", 1, "discussion")]
        + [fake_chunk("c_2022", i) for i in range(3)] + [fake_chunk("d_2023", 0)])
    existing = [{"question": "Does d_2023x0 help strength?", "paper_id": "c_2022",
                 "anchor": eq.anchor("c_2022", "results", 0.0)},
                {"question": "Q?", "paper_id": "c_2022", "anchor": eq.anchor("c_2022", "results", 0.5)}]
    log = tmp_path / "tokens.jsonl"
    llm = eq.CachedLLM(ScriptedLLM(), tmp_path / "c.json", usage_log=log, step="A4")
    rows, stats = v2.generate_heldout(chunks, existing, llm, n=3)
    assert len(rows) == 3 and all(r["section"] in ("results", "discussion", "abstract") for r in rows)
    assert all(r["paper_id"] != "c_2022" for r in rows)            # already has PER_PAPER questions
    assert all("groups" not in r["question"] for r in rows)        # B13 wording check
    assert all(r["question"] != "Does d_2023x0 help strength?" for r in rows)  # same text as an existing one
    assert max(Counter(r["paper_id"] for r in rows).values()) <= eq.PER_PAPER
    assert [r["id"] for r in rows] == ["H001", "H002", "H003"] and {r["split"] for r in rows} == {"heldout_v2"}
    logged = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(logged) == llm.calls and logged[0] == {"step": "A4", "model": "m", "prompt_tokens": 10,
                                                      "completion_tokens": 5, "total_tokens": 15}
    assert llm.tokens == 15 * llm.calls and stats["dropped"] >= 1


def test_cached_calls_are_not_logged_again(tmp_path):
    log = tmp_path / "tokens.jsonl"
    llm = eq.CachedLLM(ScriptedLLM(), tmp_path / "c.json", usage_log=log, step="s")
    llm.generate("sys", "Question: squats")
    llm.generate("sys", "Question: squats")
    assert llm.calls == 1 and llm.hits == 1 and len(log.read_text().splitlines()) == 1


class TheyLLM(ScriptedLLM):
    """Like ScriptedLLM, but chunks whose first word is "they" yield a question pointing at the study."""

    def generate(self, system, prompt):
        out = super().generate(system, prompt)
        return "What did they test?" if out == "Does they help strength?" else out


def test_replace_heldout_keeps_id_split_stratum_and_skips_they_wording(tmp_path):
    chunks = eq.with_positions([fake_chunk("a_2020", 0), fake_chunk("b_2021", 0, word="they"),
                                fake_chunk("e_2024", 0), fake_chunk("e_2024", 1, "discussion")])
    rows = [v2.heldout_row(1, chunks[0], "Does a help?"), v2.heldout_row(2, chunks[2], "Does e help?")]
    llm = eq.CachedLLM(TheyLLM(), tmp_path / "c.json")
    new, log = v2.replace_heldout(rows, v2.Swap(["H001"], "why", {eq.anchor("e_2024", "results", 0.0)}),
                                 chunks, [], llm)
    assert [r["id"] for r in new] == ["H001", "H002"] and new[1] == rows[1]
    assert new[0]["split"] == "heldout_v2" and (new[0]["text_source"], new[0]["design"]) == ("abstract", "rct")
    assert new[0]["anchor"] not in {rows[0]["anchor"], rows[1]["anchor"]}
    assert "they" not in new[0]["question"].lower() and new[0]["section"] == "discussion"  # results one retired
    assert log[0]["id"] == "H001" and log[0]["old_question"] == "Does a help?"
