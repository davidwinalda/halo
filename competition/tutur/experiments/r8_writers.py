"""R8 writer contest: which model writes the most natural Indonesian answer keys (edit targets)?

20 R7 drafts (2 per content type, mixed generators) are rewritten by 7 candidate writers with the same strong
editor prompt (style-guide rules + real examples). Three open judges rank the 7 anonymized outputs per item;
a judge's own output is excluded from its ranking (self-preference). David blind-rates a 10-item subset.

Usage (from tutur/experiments/):
  ../.venv/bin/python r8_writers.py write    → r8/outputs.jsonl
  ../.venv/bin/python r8_writers.py judge    → r8/judgments.jsonl
  ../.venv/bin/python r8_writers.py sheet    → r8/david_sheet.md + r8/david_key.json
  ../.venv/bin/python r8_writers.py report   → printed summary + r8/report.md
"""

import json
import random
import re
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import r7_audit as a
from aiisme import score as aiisme_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "r8"
WRITERS = {
    "kimi-k3": ("nebius", "moonshotai/Kimi-K3"),
    "deepseek-v4.1-flash": ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    "glm-5.3": ("nebius", "zai-org/GLM-5.3"),
    "qwen3.8-27b": ("nebius", "Qwen/Qwen3.8-27B"),
    "gpt-5.6-sol": ("openrouter", "openai/gpt-5.6-sol"),
    "gemini-4-carbon": ("openrouter", "google/gemini-4-carbon"),
    "claude-opus-5.5": ("openrouter", "anthropic/claude-opus-5.5"),
}
JUDGES = {"kimi-k3": WRITERS["kimi-k3"], "deepseek-v4.1-flash": WRITERS["deepseek-v4.1-flash"], "glm-5.3": WRITERS["glm-5.3"]}
LETTERS = "ABCDEFG"
JUDGE_PROMPT = """Kamu editor senior bahasa Indonesia, penutur asli. Di bawah ada satu draf buatan AI, kebutuhannya (brief),
dan {n} hasil suntingan (A–{last}) dari editor berbeda. Nilai mana yang paling terdengar ditulis orang Indonesia asli
yang jago menulis untuk kebutuhan itu, TANPA mengubah atau menambah fakta (nama, angka, harga, tanggal, CTA).

Brief: {brief}

Draf awal:
<<<
{draft}
>>>

{candidates}

Keluarkan JSON saja:
{{"ranking": ["huruf terbaik", "...", "huruf terburuk"],
"unnatural": ["huruf yang masih jelas terasa AI/kaku/terjemahan"],
"facts_changed": ["huruf yang mengubah, menghilangkan, atau menambah fakta"]}}"""


def pick_items() -> list[dict]:
    drafts = [json.loads(l) for l in (HERE / "r7" / "drafts.jsonl").read_text().splitlines()]
    rng = random.Random(8)
    items = []
    for ctype in a.CONTENT_TYPES:
        pool = [d for d in drafts if d["ctype"] == ctype and len(d["draft"].split()) < 450]
        for d in rng.sample(pool, 2):
            items.append(d)
    return items


def write() -> None:
    OUT.mkdir(exist_ok=True)
    items = pick_items()
    prompts = {d["id"]: p["prompt"] for d in items for p in [x for x in a.edit_prompts() if x["id"] == d["id"]
                                                             and x["variant"] == "strong"][:1]}
    jobs = [(d, w) for d in items for w in WRITERS]

    def one(job):
        d, w = job
        prov, model = WRITERS[w]
        text = a.call(prov, model, prompts[d["id"]], temperature=0.7, max_tokens=8000)
        return {"id": d["id"], "ctype": d["ctype"], "writer": w, "output": text}

    with ThreadPoolExecutor(14) as pool:
        rows = list(pool.map(one, jobs))
    (OUT / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    (OUT / "outputs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    missing = [(r["id"], r["writer"]) for r in rows if not r["output"]]
    print(f"{len(rows) - len(missing)}/{len(rows)} outputs; missing: {missing}")


def load_outputs() -> tuple[list[dict], dict]:
    items = json.loads((OUT / "items.json").read_text())
    outs = defaultdict(dict)
    for l in (OUT / "outputs.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["output"]:
            outs[r["id"]][r["writer"]] = r["output"]
    return items, outs


def judge() -> None:
    items, outs = load_outputs()
    jobs = []
    for d in items:
        for j in JUDGES:
            for rep in range(2):  # two shuffles per judge, to average out position bias
                writers = list(outs[d["id"]])
                random.Random(f"{d['id']}{j}{rep}").shuffle(writers)
                jobs.append((d, j, rep, writers))

    def one(job):
        d, j, rep, writers = job
        cands = "\n\n".join(f"{LETTERS[k]}:\n<<<\n{outs[d['id']][w]}\n>>>" for k, w in enumerate(writers))
        prov, model = JUDGES[j]
        res = a.parse_json(a.call(prov, model, JUDGE_PROMPT.format(n=len(writers), last=LETTERS[len(writers) - 1],
                           brief=d["brief"], draft=d["draft"], candidates=cands), temperature=0, max_tokens=3000,
                           json_mode=True, thinking=False))
        to_w = lambda xs: [writers[LETTERS.index(x)] for x in (xs or []) if isinstance(x, str) and x[:1] in LETTERS[:len(writers)]]
        return {"id": d["id"], "judge": j, "rep": rep, "ok": res is not None,
                "ranking": to_w((res or {}).get("ranking")), "unnatural": to_w((res or {}).get("unnatural")),
                "facts_changed": to_w((res or {}).get("facts_changed"))}

    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(one, jobs))
    (OUT / "judgments.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} judgments ok")


def sheet() -> None:
    items, outs = load_outputs()
    rng = random.Random(2027)
    chosen = rng.sample([d for d in items if len(outs[d["id"]]) == len(WRITERS)], 10)
    lines = ["# R8 writer contest: which version sounds most like a good Indonesian writer?", "",
             "For each item: one stiff AI draft, then 7 rewrites (A–G) by different writers, in random order.",
             "Answer: **best** letter, **worst** letter, and (optional) any letter that **changed facts**.",
             "Reply like: `1 best C worst F, 2 best A worst D (E ubah harga), ...`", ""]
    key = {}
    for n, d in enumerate(chosen, 1):
        writers = list(WRITERS)
        rng.shuffle(writers)
        key[n] = {"id": d["id"], "order": writers}
        lines += [f"## {n}. {a.CONTENT_TYPES[d['ctype']]}", "", f"<sub>Brief: {re.sub(chr(10), ' ', d['brief'])[:300]}</sub>", "",
                  "**Draf awal (AI):**", "", "> " + d["draft"].strip()[:900].replace("\n", "\n> "), ""]
        for k, w in enumerate(writers):
            lines += [f"**{LETTERS[k]}:**", "", "> " + outs[d["id"]][w].strip().replace("\n", "\n> "), ""]
        lines += ["Answer: best ___ worst ___", "", "---", ""]
    (OUT / "david_sheet.md").write_text("\n".join(lines))
    (OUT / "david_key.json").write_text(json.dumps(key, indent=1))
    print("sheet: r8/david_sheet.md (10 items)")


def report() -> None:
    items, outs = load_outputs()
    rows = [json.loads(l) for l in (OUT / "judgments.jsonl").read_text().splitlines()]
    pos = defaultdict(list)   # normalized rank 0 (best) .. 1 (worst), own output excluded
    wins = defaultdict(int)
    unnatural = defaultdict(int)
    facts = defaultdict(int)
    seen = defaultdict(int)
    for r in rows:
        if not r["ok"]:
            continue
        rank = [w for w in r["ranking"] if w != r["judge"]]
        for k, w in enumerate(rank):
            pos[w].append(k / max(1, len(rank) - 1))
        if rank:
            wins[rank[0]] += 1
        for w in outs[r["id"]]:
            if w == r["judge"]:
                continue
            seen[w] += 1
            unnatural[w] += w in r["unnatural"]
            facts[w] += w in r["facts_changed"]
    lines = ["# R8 writer contest (judges: Kimi-K3, DeepSeek-V4.1-Flash, GLM-5.3; own output excluded)", "",
             "| Writer | mean rank (0 best, 1 worst) | judge wins | flagged unnatural | flagged facts changed | AI-isme | median words |",
             "|---|---|---|---|---|---|---|"]
    order = sorted(pos, key=lambda w: statistics.mean(pos[w]))
    for w in order:
        texts = [o[w] for o in outs.values() if w in o]
        lines.append(f"| {w} | {statistics.mean(pos[w]):.2f} | {wins[w]} | {100 * unnatural[w] / seen[w]:.0f}% | "
                     f"{100 * facts[w] / seen[w]:.0f}% | {statistics.mean(aiisme_score(t)['score'] for t in texts):.2f} | "
                     f"{statistics.median(len(t.split()) for t in texts):.0f} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a.load_env()
    {"write": write, "judge": judge, "sheet": sheet, "report": report}[sys.argv[1]]()
