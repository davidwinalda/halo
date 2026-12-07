"""Offline GRPO rounds for TuturLM: pick prompts, turn rollouts into scoring rows, combine scores into a dataset.

Run from competition/tutur/ (one round = these steps; Modal steps in training/halo_modal.py and bench/generate_modal.py):
  rounds.py prompts <k>    300 TuturData v1 drafts (30 per content type) -> bench/runs/grpo-r<k>-rollouts/prompts.jsonl
  (generate 8 samples per prompt with bench/generate_modal.py, score them with halo_modal.py::grpo_score)
  rounds.py rows <k>       rollouts -> training/grpo/r<k>/rows.jsonl (prompt, completions, answer = bold answer key)
  rounds.py combine <k>    scored_<term>.jsonl -> data/grpo/r<k>.jsonl (prompt, completions, rewards) + term means
"""

import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

TUTUR = Path(__file__).resolve().parents[2]
V1 = TUTUR / "data" / "v1" / "train.jsonl"
PROMPTS_PER_TYPE = 30
# reward = sum of weight x term score; facts weighs as much as style so sounding human never pays for a lost fact
WEIGHTS = {"vsref": 1.0, "facts": 1.0, "wc": 0.3}


def round_dir(k: int) -> Path:
    d = TUTUR / "training" / "grpo" / f"r{k}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def rollout_dir(k: int) -> Path:
    return TUTUR / "bench" / "runs" / f"grpo-r{k}-rollouts"


def pick_prompts(k: int) -> None:
    """Rewritten AI drafts (source B) of TuturData v1, a fresh draw per round: earlier rounds' prompts are skipped."""
    used = set()
    for j in range(1, k):
        used |= {json.loads(line)["id"] for line in (rollout_dir(j) / "prompts.jsonl").read_text().splitlines()}
    by_type = defaultdict(list)
    for line in V1.read_text().splitlines():
        r = json.loads(line)
        if r["source"] == "B":
            rid = hashlib.sha256(r["input"].encode()).hexdigest()[:12]
            if rid not in used:
                by_type[r["ctype"]].append({"id": rid, "prompt": r["messages"][0]["content"], "reference": r["output"]})
    rng = random.Random(100 + k)
    picked = [p for t in sorted(by_type) for p in rng.sample(by_type[t], min(PROMPTS_PER_TYPE, len(by_type[t])))]
    out = rollout_dir(k)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.jsonl").write_text("".join(json.dumps({"id": p["id"], "prompt": p["prompt"]}, ensure_ascii=False)
                                               + "\n" for p in picked))
    (round_dir(k) / "refs.jsonl").write_text("".join(json.dumps({"id": p["id"], "reference": p["reference"]},
                                                                ensure_ascii=False) + "\n" for p in picked))
    print(f"{len(picked)} prompts ({', '.join(f'{t} {min(PROMPTS_PER_TYPE, len(v))}' for t, v in sorted(by_type.items()))})")


def make_rows(k: int) -> None:
    prompts = {json.loads(l)["id"]: json.loads(l)["prompt"] for l in (rollout_dir(k) / "prompts.jsonl").read_text().splitlines()}
    refs = {json.loads(l)["id"]: json.loads(l)["reference"] for l in (round_dir(k) / "refs.jsonl").read_text().splitlines()}
    outs = [json.loads(l) for l in (rollout_dir(k) / "outputs.jsonl").read_text().splitlines()]
    cut = sum(f == "length" for o in outs for f in o["finish_reasons"])
    with (round_dir(k) / "rows.jsonl").open("w") as f:
        for o in outs:
            f.write(json.dumps({"id": o["id"], "prompt": [{"role": "user", "content": prompts[o["id"]]}],
                                "completions": [[{"role": "assistant", "content": a}] for a in o["answers"]],
                                "answer": refs[o["id"]]}, ensure_ascii=False) + "\n")
    print(f"{len(outs)} rows x {len(outs[0]['answers'])} completions; {cut} cut at max_tokens")


def combine(k: int) -> None:
    """Sum the weighted terms; a completion any term failed to score is dropped, a row with under 2 left is dropped."""
    rows = [json.loads(l) for l in (round_dir(k) / "rows.jsonl").read_text().splitlines()]
    scored = {t: [json.loads(l) for l in (round_dir(k) / f"scored_{t}.jsonl").read_text().splitlines()] for t in WEIGHTS}
    out, per_term, dropped = [], defaultdict(list), 0
    for i, row in enumerate(rows):
        if any("failed" in scored[t][i] for t in WEIGHTS):
            dropped += len(row["completions"])
            continue
        comps, rewards = [], []
        for j, c in enumerate(row["completions"]):
            terms = {t: scored[t][i]["rewards"][j] for t in WEIGHTS}
            for t, v in terms.items():
                per_term[t].append(v)
            comps.append(c)
            rewards.append(round(sum(WEIGHTS[t] * v for t, v in terms.items()), 4))
        if len(comps) >= 2:
            out.append({"prompt": row["prompt"], "completions": comps, "rewards": rewards})
    path = TUTUR / "data" / "grpo" / f"r{k}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    flat = [(len(c[0]["content"].split()), r) for row in out for c, r in zip(row["completions"], row["rewards"])]
    spread = mean(max(r["rewards"]) - min(r["rewards"]) for r in out)
    print(f"{len(out)} groups -> {path}; {dropped} completions dropped (a term failed)")
    print("term means:", {t: round(mean(v), 3) for t, v in per_term.items()}, f"reward spread in a group: {spread:.2f}")
    short, long_ = [r for w, r in flat if w < median(w for w, _ in flat)], [r for w, r in flat if w >= median(w for w, _ in flat)]
    print(f"mean reward, shorter half {mean(short):.3f} vs longer half {mean(long_):.3f} (watch for a length shortcut)")


if __name__ == "__main__":
    stage, k = sys.argv[1], int(sys.argv[2])
    {"prompts": pick_prompts, "rows": make_rows, "combine": combine}[stage](k)
