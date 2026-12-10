"""Score a system's answers on TuturBench v0.

Stages (run from competition/tutur/):
  score.py prompts <system>    write runs/<system>/prompts.jsonl (then run bench/generate_modal.py --system <system>)
  score.py score <system>      judge, fact-check and lint the answers; cached in runs/<system>/scores.jsonl
  score.py teacher [system] [style] [every] GLM answer-key writer takes the exam (style v0 or bold)
  score.py hardfacts <system>  re-check answers counting only hard facts -> runs/<system>/hardfacts.jsonl
  score.py report              one table over every scored system -> runs/report.md

Systems: base-simple and base-strong are Qwen3-4B with the R7 edit prompts; any other name is a TuturLM checkpoint and
gets a training-style instruction. "Sounds human" asks two judges which of two answers a person wrote, ours vs the
reference system, in both orders; the share of wins is reported (0.5 = no better than the reference).
"""

import difflib
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(HERE.parent / "data"))
import build as b  # noqa: E402
import r7_audit as a  # noqa: E402

BENCH = HERE / "v0" / "tuturbench_v0.jsonl"
RUNS = HERE / "runs"
REFERENCE = "base-strong"  # the bar to beat: the best we got from prompting alone
# Same models as the first exams (HF router: DeepSeek on deepinfra, Kimi on wafer), now through OpenRouter;
# sft-v1-2364 was re-scored on both hosts to check the numbers hold
# HF router until 2026-12-07, OpenRouter until its key limit on 2026-12-08, then Baseten Model APIs (paced to 12
# requests/min/model by r7_audit); each switch re-scored a scored system to check the numbers hold
JUDGES = {"deepseek": ("baseten", "deepseek-ai/DeepSeek-V4.1-Flash-1017"), "kimi": ("baseten", "moonshotai/Kimi-K3")}
JUDGE_QUESTION = ("Salah satu teks ditulis oleh orang Indonesia asli, satunya dibuat oleh AI. Mana yang ditulis manusia? "
                  "Perhatikan gaya: manusia tidak kaku, tidak menjelaskan berlebihan, tidak memakai frasa terjemahan atau "
                  "klise, dan menulis sesuai kebutuhannya.")
JUDGE_PROMPT = "{q}\n\nKebutuhan: {brief}\n\nTeks A:\n{a}\n\nTeks B:\n{b}\n\nJawab hanya satu huruf: A atau B."
TUTUR_INSTRUCTION = b.INSTRUCTIONS[0]
MIN_SCORED = 200  # of 240 edit items; fewer means the scoring run was stopped
KEEP_THRESHOLD = 0.10  # a don't-touch text counts as left alone when under 10% of its words changed


def items() -> list[dict]:
    return [json.loads(line) for line in BENCH.read_text().splitlines()]


def build_prompt(system: str, it: dict, rng: random.Random, corpus: dict) -> str:
    if system == "base-simple":
        return a.SIMPLE_EDIT.format(brief=it["brief"], draft=it["draft"])
    if system == "base-strong":
        pool = [t for k in a.KIND_MAP.get(it["ctype"], a.KIND_MAP["casual"]) for t in corpus[k]]
        examples = "\n".join(f"- {t.strip()}" for t in rng.sample(pool, min(4, len(pool))))
        return a.STRONG_EDIT.format(examples=examples, brief=it["brief"], draft=it["draft"])
    if it["part"] == "dont_touch":  # a pasted text with no brief, as a user would send it
        return f"{TUTUR_INSTRUCTION}\n\nTeks:\n{it['draft']}"
    return f"{TUTUR_INSTRUCTION}\n\nKebutuhan: {it['brief']}\n\nTeks:\n{it['draft']}"


def prompts(system: str) -> None:
    rng = random.Random(7)
    corpus = defaultdict(list)
    for f in ("style-corpus/examples.jsonl", "style-corpus/examples2.jsonl"):
        for line in (HERE.parent / "experiments" / f).read_text().splitlines():
            e = json.loads(line)
            if 5 <= len(e["text"].split()) <= 120:
                corpus[e.get("kind")].append(e["text"])
    run = RUNS / system
    run.mkdir(parents=True, exist_ok=True)
    rows = [{"id": it["id"], "prompt": build_prompt(system, it, rng, corpus)} for it in items()]
    (run / "prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} prompts -> {run / 'prompts.jsonl'}")


def teacher(system: str = "teacher-glm", style: str = "v0", every: str = "1") -> None:
    """The answer-key writer (GLM-5.3, with the given build.writer_prompt style) answers the exam: the ceiling SFT copies."""
    run = RUNS / system
    run.mkdir(parents=True, exist_ok=True)
    store = b.Store("outputs_cache", run)

    def one(it):
        ctype = it["ctype"] if it["ctype"] in a.KIND_MAP else "casual"
        text = a.call(*b.WRITERS["glm-5.3"], b.writer_prompt(ctype, it["brief"], it["draft"], random.Random(it["id"]), style),
                      temperature=0.7, max_tokens=12000, effort="medium")
        return {"answer": text.strip(), "finish_reason": "stop"} if text else None

    # every=N answers every Nth edit item (a cheaper gate run); don't-touch items need no teacher
    todo = [it for it in items() if it["part"] != "dont_touch"][::int(every)]
    store.run([{"key": it["id"], **it} for it in todo], one, f"answers {system}")
    order = [it["id"] for it in items() if it["id"] in store.rows]
    (run / "outputs.jsonl").write_text("".join(
        json.dumps({"id": k, "answer": store.rows[k]["answer"], "finish_reason": "stop"}, ensure_ascii=False) + "\n"
        for k in order))
    print(f"{len(order)} answers -> {run / 'outputs.jsonl'}; tokens {a.USAGE}")


def answers(system: str) -> dict:
    path = RUNS / system / "outputs.jsonl"
    return {r["id"]: r["answer"] for r in map(json.loads, path.read_text().splitlines())}


def word_change(a_text: str, b_text: str) -> float:
    return 1 - difflib.SequenceMatcher(None, a_text.split(), b_text.split(), autojunk=False).ratio()


def judge_pair(brief: str, ours: str, ref: str) -> dict:
    """Per judge, how many of the two orders picked ours as the human text (0-2); None when a judge failed."""
    out = {}
    for name, spec in JUDGES.items():
        wins = 0
        for ours_first in (True, False):
            a_text, b_text = (ours, ref) if ours_first else (ref, ours)
            reply = a.call(*spec, JUDGE_PROMPT.format(q=JUDGE_QUESTION, brief=brief, a=a_text, b=b_text),
                           temperature=0, max_tokens=50, thinking=False)
            pick = (reply or "").strip().upper()[:1]
            if pick not in ("A", "B"):
                wins = None
                break
            wins += (pick == "A") == ours_first
        out[name] = wins
    return out


def score(system: str, limit: int | None = None) -> None:
    ours, ref = answers(system), (answers(REFERENCE) if system != REFERENCE else None)
    todo = [it for it in items() if it["id"] in ours][:limit]
    store = b.Store("scores", RUNS / system)

    def one(it):
        text = ours[it["id"]]
        row = {"part": it["part"], "ctype": it["ctype"], "words_in": len(it["draft"].split()),
               "words_out": len(text.split()), "change": round(word_change(it["draft"], text), 3),
               "slop": b.slop_hits(text, it["ctype"])}
        if it["part"] == "dont_touch":
            return row
        facts = b.fact_check(it["brief"], it["draft"], text)
        if facts is None:
            return None
        row["facts"] = facts
        if ref is not None:
            votes = judge_pair(it["brief"], text, ref[it["id"]])
            if None in votes.values():
                return None
            row["votes"] = votes
        return row

    store.run([{"key": it["id"], **it} for it in todo], one, f"score {system}")
    print("tokens used [in, out]:", a.USAGE)


def hardfacts(system: str, limit: int | None = None) -> None:
    """Re-check a system's answers with the hard-facts checker; cached in runs/<system>/hardfacts.jsonl."""
    ours = answers(system)
    store = b.Store("hardfacts", RUNS / system)
    todo = [it for it in items() if it["id"] in ours and it["part"] != "dont_touch"][:limit]
    store.run([{"key": it["id"], **it} for it in todo],
              lambda it: b.fact_check(it["brief"], it["draft"], ours[it["id"]], hard=True), f"hard facts {system}")
    print("tokens used [in, out]:", a.USAGE)


def summarize(system: str) -> dict:
    rows = [json.loads(line) for line in (RUNS / system / "scores.jsonl").read_text().splitlines()]
    edit = [r for r in rows if r["part"] != "dont_touch"]
    keep = [r for r in rows if r["part"] == "dont_touch"]
    out = {"system": system, "n_edit": len(edit), "n_keep": len(keep)}
    for part in ("familiar", "unseen"):
        voted = [r for r in edit if r["part"] == part and "votes" in r]
        if voted:
            out[f"human_{part}"] = sum(sum(r["votes"].values()) for r in voted) / (4 * len(voted))
    fact_ok = [not (r["facts"]["added"] or r["facts"]["changed"] or r["facts"]["missing"]) for r in edit]
    out["facts_ok"] = sum(fact_ok) / len(fact_ok) if fact_ok else None
    out["invented"] = sum(bool(r["facts"]["added"] or r["facts"]["changed"]) for r in edit) / len(edit) if edit else None
    out["ai_phrases"] = sum(bool(r["slop"]) for r in edit) / len(edit) if edit else None
    out["length_ratio"] = median(r["words_out"] / max(r["words_in"], 1) for r in edit) if edit else None
    out["left_alone"] = sum(r["change"] < KEEP_THRESHOLD for r in keep) / len(keep) if keep else None
    hard_path = RUNS / system / "hardfacts.jsonl"
    if hard_path.exists():
        hard = [json.loads(line) for line in hard_path.read_text().splitlines()]
        out["hard_ok"] = sum(not (h["added"] or h["changed"] or h["missing"]) for h in hard) / len(hard)
        out["hard_invented"] = sum(bool(h["added"] or h["changed"]) for h in hard) / len(hard)
        out["hard_missing"] = sum(bool(h["missing"]) for h in hard) / len(hard)
        # fair score: human votes count only on answers that keep every hard fact (the reference ties itself, 0.5)
        ok = {h["key"]: not (h["added"] or h["changed"] or h["missing"]) for h in hard}
        votes = {r["key"]: (0.5 if system == REFERENCE else sum(r["votes"].values()) / 4)
                 for r in rows if r["key"] in ok and (system == REFERENCE or "votes" in r)}
        if votes:
            out["fair"] = sum(v for k, v in votes.items() if ok[k]) / len(votes)
    return out


def report() -> None:
    systems = sorted(p.name for p in RUNS.iterdir() if (p / "scores.jsonl").exists())
    cols = [("fair", "Fair score (human AND all hard facts)"),
            ("human_familiar", "Sounds human (familiar)"), ("human_unseen", "Sounds human (unseen)"),
            ("hard_ok", "Hard facts all kept"), ("hard_invented", "Hard facts added/changed"),
            ("hard_missing", "Hard facts dropped"), ("ai_phrases", "AI phrases"),
            ("length_ratio", "Length out/in"), ("left_alone", "Good text left alone")]
    lines = [f"# TuturBench v0 results\n\nSounds human = share of judge votes (DeepSeek-V4.1-Flash, Kimi-K3, both "
             f"orders) picking the system over {REFERENCE} as human-written; 0.50 = tie with it. Hard facts = names, numbers, "
             f"prices, dates, places, links and conditions (DeepSeek-V4.1-Flash, build.HARD_FACT_PROMPT). Fair score = human "
             f"votes counted only on answers that keep every hard fact. Hard facts are checked on Baseten for every row. "
             f"Human votes on the Qwen3.5 rows come from Baseten; older rows were judged on the HF router (until "
             f"2026-12-07) or OpenRouter, which matched within noise (sft-v1-2364-orcheck re-scores sft-v1-2364).\n",
             "| System | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for s in systems:
        m = summarize(s)
        if m["n_edit"] < MIN_SCORED:  # a run stopped early (e.g. a broken model) is not a result
            continue
        cells = [("-" if m.get(k) is None else f"{m[k]:.2f}" if k == "length_ratio" else f"{100 * m[k]:.0f}%")
                 for k, _ in cols]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    (RUNS / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a.load_env()
    stage, rest = sys.argv[1], sys.argv[2:]
    if stage == "prompts":
        prompts(rest[0])
    elif stage == "score":
        score(rest[0], int(rest[1]) if len(rest) > 1 else None)
    elif stage == "teacher":  # teacher [system] [style]
        teacher(*rest)
    elif stage == "hardfacts":
        hardfacts(rest[0], int(rest[1]) if len(rest) > 1 else None)
    elif stage == "report":
        report()
    else:
        raise SystemExit(f"unknown stage {stage!r}: prompts, score or report")
