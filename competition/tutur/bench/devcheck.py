"""Quick variant checks on the TuturData v1 dev split, never on TuturBench, so tuning does not touch the exam.

Run from competition/tutur/:
  devcheck.py prompts <name> [plain|restructure|brief]   write runs/dev-<name>/prompts.jsonl (45 edit drafts, source A/B)
  devcheck.py score <name> <ref>                    judge dev-<name> against dev-<ref> (same judges and question as
                                                    the exam, both orders) and check hard facts
  devcheck.py summary <name>...                     human votes vs the reference, hard facts kept, length ratio
Answers come from bench/generate_q35_modal.py::variants.
"""

import json
import sys
from pathlib import Path
from statistics import mean, median

import score as s

DEV = s.HERE.parent / "data" / "v1" / "dev.jsonl"
RESTRUCTURE = ("Kamu boleh menyusun ulang urutan dan memendekkan teks seperti penulis Indonesia asli menulisnya, "
               "tapi semua fakta tetap ada dan jangan menambah fakta atau kejadian baru.")

BRIEF_ONLY = ("Tulis teks ini seperti penulis Indonesia asli menulisnya. Semua fakta di kebutuhan harus ada, "
              "jangan menambah fakta atau kejadian baru.")


def items() -> list[dict]:
    rows = [json.loads(line) for line in DEV.read_text().splitlines()]
    return [{"id": f"dev-{i:03d}", "ctype": r["ctype"], "brief": r["brief"], "draft": r["input"]}
            for i, r in enumerate(rows) if r["source"] in ("A", "B")]


def build_prompt(it: dict, style: str) -> str:
    if style == "brief":  # the draft's prose removed: write from the request alone (a diagnostic, not a product mode)
        return f"{BRIEF_ONLY}\n\nKebutuhan: {it['brief']}"
    extra = {"plain": "", "restructure": " " + RESTRUCTURE}[style]
    return f"{s.TUTUR_INSTRUCTION}{extra}\n\nKebutuhan: {it['brief']}\n\nTeks:\n{it['draft']}"


def prompts(name: str, style: str = "plain") -> None:
    run = s.RUNS / f"dev-{name}"
    run.mkdir(parents=True, exist_ok=True)
    rows = [{"id": it["id"], "prompt": build_prompt(it, style)} for it in items()]
    (run / "prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} prompts -> {run / 'prompts.jsonl'}")


def score(name: str, ref: str) -> None:
    ours, theirs = s.answers(f"dev-{name}"), s.answers(f"dev-{ref}")
    todo = [it for it in items() if it["id"] in ours]
    store = s.b.Store(f"scores_vs_{ref}", s.RUNS / f"dev-{name}")

    def one(it):
        text = ours[it["id"]]
        facts = s.b.fact_check(it["brief"], it["draft"], text, hard=True)
        if facts is None:
            return None
        row = {"ctype": it["ctype"], "words_in": len(it["draft"].split()), "words_out": len(text.split()),
               "words_ref": len(theirs[it["id"]].split()), "facts": facts}
        if name != ref:
            votes = s.judge_pair(it["brief"], text, theirs[it["id"]])
            if None in votes.values():
                return None
            row["votes"] = votes
        return row

    store.run([{"key": it["id"], **it} for it in todo], one, f"dev {name} vs {ref}")
    print("tokens used [in, out]:", s.a.USAGE)


def summary(*names: str) -> None:
    for path in sorted(p for n in names for p in (s.RUNS / f"dev-{n}").glob("scores_vs_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        ok = [not (r["facts"]["added"] or r["facts"]["changed"] or r["facts"]["missing"]) for r in rows]
        voted = [r for r in rows if "votes" in r]
        human = mean(sum(r["votes"].values()) / 4 for r in voted) if voted else 0.5
        fair = mean((sum(r["votes"].values()) / 4 if "votes" in r else 0.5) * k for r, k in zip(rows, ok, strict=True))
        print(f"{path.parent.name:22} {path.stem:22} n={len(rows):3} human={human:.2f} fair={fair:.2f} "
              f"hard_ok={mean(ok):.2f} len/in={median(r['words_out'] / max(r['words_in'], 1) for r in rows):.2f}")


if __name__ == "__main__":
    s.a.load_env()
    stage, *rest = sys.argv[1:]
    {"prompts": prompts, "score": score, "summary": summary}[stage](*rest)
