"""Second answer keys for the weak genres: Kimi-K3 writes a rival to each GLM-5.3 key, and DeepSeek picks the one that
reads more human (both orders), only among keys that keep every hard fact.

Usage (from competition/tutur/): python data/rekey.py <stage> [n]
  pick      n examples per genre (default 10) -> work/rekey.jsonl
  summary   how often Kimi's key won, per genre
  assemble [genres] [version]  data/<version>/sft/train_2364.jsonl = v1 with each Kimi winner (of those genres)
            replacing its GLM key (same prompts, same rows)
"""

import json
import random
import re
import sys
from collections import Counter

import build as b

a = b.a
sys.path.insert(0, str(b.ROOT / "bench"))
import score as s  # noqa: E402

GENRES = ("narration", "dialog", "editorial", "ad_copy")
PICKER = s.JUDGES["deepseek"]  # Kimi would judge its own writing
BAD = re.compile(r"Opsi 2|Pilihan 2|Versi 2|<\|reserved", re.I)


def candidates(per_genre: int) -> list[dict]:
    rows = [json.loads(line) for line in (b.HERE / "v1" / "train.jsonl").read_text().splitlines()]
    out = []
    for g in GENRES:
        pool = [i for i, r in enumerate(rows) if r["source"] == "B" and r["ctype"] == g and r["writer"] == "glm-5.3"]
        for i in random.Random(g).sample(pool, min(per_genre, len(pool))):
            r = rows[i]
            out.append({"key": f"train-{i:04d}", "ctype": g, "brief": r["brief"], "draft": r["input"], "glm": r["output"]})
    return out


def pick(per_genre: int = 10) -> None:
    store = b.Store("rekey")

    def one(it):
        prompt = b.writer_prompt(it["ctype"], it["brief"], it["draft"], random.Random(it["key"]), "bold")
        kimi = a.call(*b.WRITERS["kimi-k3"], prompt, temperature=0.7, max_tokens=12000, effort="medium")
        if not kimi:
            return None
        kimi = kimi.strip()
        if BAD.search(kimi):
            return {**it, "kimi": kimi, "winner": "glm", "why": "broken"}
        facts = b.fact_check(it["brief"], it["draft"], kimi, hard=True)
        if facts is None:
            return None
        if any(facts.values()):
            return {**it, "kimi": kimi, "facts": facts, "winner": "glm", "why": "facts"}
        wins = 0
        for kimi_first in (True, False):
            first, second = (kimi, it["glm"]) if kimi_first else (it["glm"], kimi)
            reply = a.call(*PICKER, s.JUDGE_PROMPT.format(q=s.JUDGE_QUESTION, brief=it["brief"], a=first, b=second),
                           temperature=0, max_tokens=50, thinking=False)
            letter = (reply or "").strip().upper()[:1]
            if letter not in ("A", "B"):
                return None
            wins += (letter == "A") == kimi_first
        # Kimi replaces GLM only on a clear win (both orders); a split vote keeps the key the model already learned
        return {**it, "kimi": kimi, "facts": facts, "kimi_wins": wins, "winner": "kimi" if wins == 2 else "glm",
                "why": "judge"}

    store.run(candidates(per_genre), one, "rekey")
    print("tokens used [in, out]:", a.USAGE)
    summary()


def summary() -> None:
    rows = list(b.Store("rekey").rows.values())
    print(f"{len(rows)} examples; Kimi key kept: {sum(r['winner'] == 'kimi' for r in rows)}")
    for g in GENRES:
        rs = [r for r in rows if r["ctype"] == g]
        print(f"  {g:10} n={len(rs):3} kimi wins={sum(r['winner'] == 'kimi' for r in rs):3} "
              f"facts fail={sum(r['why'] == 'facts' for r in rs):3} broken={sum(r['why'] == 'broken' for r in rs)} "
              f"votes={dict(Counter(r.get('kimi_wins') for r in rs if r['why'] == 'judge'))}")


def assemble(genres: str = "", version: str = "v4") -> None:
    """genres (comma-separated) limits the swaps to those content types; version names the output folder."""
    rows = [json.loads(line) for line in (b.HERE / "v1" / "sft" / "train_2364.jsonl").read_text().splitlines()]
    keep = set(genres.split(",")) if genres else set(GENRES)
    swaps = [r for r in b.Store("rekey").rows.values() if r["winner"] == "kimi" and r["ctype"] in keep]
    for r in swaps:
        i = int(r["key"].split("-")[1])
        user, old = rows[i]["messages"]
        if old["content"].strip() != r["glm"].strip():
            raise ValueError(f"{r['key']}: the v1 answer is not the GLM key this pick compared against")
        rows[i] = {"messages": [user, {"role": "assistant", "content": r["kimi"]}]}
    out = b.HERE / version / "sft" / f"train_{len(rows)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(swaps)} GLM keys replaced by Kimi -> {out}")


if __name__ == "__main__":
    a.load_env()
    stage, *args = sys.argv[1:]
    {"pick": lambda n="10": pick(int(n)), "summary": summary, "assemble": assemble}[stage](*args)
