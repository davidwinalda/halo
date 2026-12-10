"""Best-of-N with a fact gate: for each exam draft, keep the candidate a checker finds no hard-fact problems in.

Run from competition/tutur/:
  bestof.py <system>   reads runs/<system>/candidates.jsonl ({"id", "answers": [...]}), checks every candidate of an
                       edit item with GATE, writes runs/<system>/outputs.jsonl (one answer per id); checks are cached
                       in runs/<system>/gate.jsonl, so a rerun resumes.
The gate model differs from the exam's fact checker (build.FACT_CHECKER), so the exam does not grade with the picker.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(HERE.parent / "data"))
import build as b  # noqa: E402
import r7_audit as a  # noqa: E402

RUNS = HERE / "runs"
BENCH = HERE / "v0" / "tuturbench_v0.jsonl"
GATE = ("baseten", "zai-org/GLM-5.3")


def issues(brief: str, draft: str, text: str) -> int | None:
    """Count of hard facts the gate finds added, changed or missing; None when the gate gave no verdict."""
    d = a.parse_json(a.call(*GATE, b.HARD_FACT_PROMPT.format(brief=brief, draft=draft, target=text), temperature=0,
                            max_tokens=2000, json_mode=True, thinking=False))
    if d is None:
        return None
    return sum(len(d.get(k) or []) for k in ("added", "changed", "missing"))


def select(system: str) -> None:
    items = {json.loads(l)["id"]: json.loads(l) for l in BENCH.read_text().splitlines()}
    cands = [json.loads(l) for l in (RUNS / system / "candidates.jsonl").read_text().splitlines()]
    store = b.Store("gate", RUNS / system)
    jobs = [{"key": f"{c['id']}#{j}", "id": c["id"], "text": t} for c in cands
            if items[c["id"]]["part"] != "dont_touch" for j, t in enumerate(c["answers"])]
    store.run(jobs, lambda job: (lambda n: None if n is None else {"issues": n})(
        issues(items[job["id"]]["brief"], items[job["id"]]["draft"], job["text"])), f"gate {system}")
    out, clean, fallback = [], 0, 0
    for c in cands:
        if items[c["id"]]["part"] == "dont_touch":  # no brief to check against: keep the first candidate
            out.append((c["id"], c["answers"][0]))
            continue
        scored = [(store.rows.get(f"{c['id']}#{j}", {}).get("issues", 99), j) for j in range(len(c["answers"]))]
        best_issues, best = min(scored)
        clean += best_issues == 0
        fallback += best_issues == 99
        out.append((c["id"], c["answers"][best]))
    (RUNS / system / "outputs.jsonl").write_text("".join(
        json.dumps({"id": i, "answer": t, "finish_reason": "stop"}, ensure_ascii=False) + "\n" for i, t in out))
    print(f"{system}: {clean} edit items with a clean candidate, {fallback} without any gate verdict; tokens {a.USAGE}")


if __name__ == "__main__":
    a.load_env()
    select(sys.argv[1])
