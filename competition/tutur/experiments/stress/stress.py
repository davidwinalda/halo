"""Stress test of Tutur Studio's two features on 500 new requests, to find what TuturLM v5 gets wrong.

Half the requests go through "Rapikan draf" (a draft from a big chat model, then TuturLM edits it), half through
"Tulis dari nol" (base Qwen3.5-4B drafts one version, then TuturLM edits it). Every request is new: briefs that share
8-grams with TuturBench or with TuturData's training briefs are dropped.

Stages (run from competition/tutur/):
  python experiments/stress/stress.py briefs [limit]     50 requests per content type -> work/briefs.json
  python experiments/stress/stress.py drafts             chat-model drafts for the Rapikan half -> work/drafts.jsonl
  python experiments/stress/stress.py write_prompts      bench/runs/stress-write/prompts.jsonl (base drafts)
  modal run --detach bench/generate_q35_modal.py::start --system stress-write
  modal run bench/generate_q35_modal.py::fetch --system stress-write
  python experiments/stress/stress.py edit_prompts       bench/runs/stress-edit/prompts.jsonl (TuturLM edits)
  modal run --detach bench/generate_q35_modal.py::start --system stress-edit --adapter <v5 checkpoint>
  modal run bench/generate_q35_modal.py::fetch --system stress-edit
  python experiments/stress/stress.py review [limit]     hard facts + problem labels -> work/review.jsonl
  python experiments/stress/stress.py report            work/report.txt
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "data"))
import build as b  # noqa: E402
import r7_audit as a  # noqa: E402

WORK = HERE / "work"
RUNS = ROOT / "bench" / "runs"
PER_TYPE = 50
DRAFT_SUFFIX = "\n\nTulis satu versi saja."  # the Studio's write-from-scratch prompt
INSTRUCTION = b.INSTRUCTIONS[0]  # the Studio's (and the exam's) edit instruction
# Baseten only (OpenRouter and Nebius are out of credit); Kimi is left out for cost
USER_MODELS = ["glm-5.3", "gpt-oss-120b"]  # "your own model" drafts; DeepSeek stays free for the exam judges
WRITER = b.GENERATORS["glm-5.3"]  # writes the requests
FACTS = b.FACT_CHECKER  # the exam's hard-fact checker (DeepSeek-V4.1-Flash)
JUDGE = b.GENERATORS["glm-5.3"]  # problem labels, on a second model so both run under Baseten's per-model cap
PROBLEMS = {
    "odd_word": "kata janggal, salah pilih kata, atau kata yang tidak ada artinya di kalimat itu",
    "grammar": "tata bahasa atau ejaan yang salah",
    "tone_flat": "nada terlalu datar/kaku untuk kebutuhannya (misal promo tanpa ajakan, caption tanpa rasa)",
    "over_trim": "memotong isi atau nuansa yang diminta di kebutuhan (selain fakta keras), sampai terasa kurang",
    "wrong_register": "register tidak sesuai kebutuhan (formal jadi santai/slang, atau santai jadi kaku)",
    "gender_guess": "menebak gender/sapaan (Pak, Bu, Mas, Mbak) yang tidak ada di kebutuhan atau draf",
    "story_to_summary": "cerita/dialog/narasi berubah jadi ringkasan atau kehilangan adegan dan ucapan",
    "still_ai": "masih terasa tulisan AI: markdown, pembuka/penutup chatbot, klise brosur, hype berlebihan",
    "incomplete": "terpotong, tidak selesai, atau mengulang-ulang",
    "added_claim": "menambah klaim, janji, atau detail yang tidak ada di kebutuhan atau draf",
}
JUDGE_PROMPT = """Kamu editor senior bahasa Indonesia, penutur asli. Sebuah alat AI merapikan DRAF menjadi HASIL untuk
KEBUTUHAN di bawah. Nilai HASIL seperti editor manusia yang akan memakainya hari ini.

Masalah yang mungkin ada (pilih semua yang benar-benar terjadi, boleh kosong):
{problems}

KEBUTUHAN:
{brief}

DRAF:
{draft}

HASIL:
{answer}

Keluarkan JSON saja:
{{"problems": ["kode", ...], "evidence": "kutipan pendek dari HASIL yang bermasalah, atau kosong",
"ready": 1-5 (5 = siap dipakai tanpa diedit, 1 = tidak bisa dipakai), "note": "satu kalimat"}}"""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def seen_ngrams() -> set:
    """8-grams of every TuturData training brief (TuturBench is checked by b.bench_overlap)."""
    grams = set()
    for name in ("briefs_new.json", "briefs_v2.json"):
        for row in json.loads((ROOT / "data" / "work" / name).read_text()):
            grams |= b.ngrams(row["brief"])
    return grams


def briefs(limit: str = "") -> None:
    store = b.Store("brief_batches", WORK)
    jobs = [{"key": f"{c}-b{k}", "ctype": c, "batch": 400 + k} for c in a.CONTENT_TYPES for k in range(PER_TYPE // 10 + 2)]
    jobs = jobs[:int(limit)] if limit else jobs
    train = seen_ngrams()

    def one(job):
        inds = a.INDUSTRIES[job["batch"] % 10:] + a.INDUSTRIES[:job["batch"] % 10]
        prompt = a.BRIEF_PROMPT.format(ctype=a.CONTENT_TYPES[job["ctype"]], industries="; ".join(inds))
        prompt += f"\n(Variasi #{job['batch']}: pilih situasi, brand, dan kota yang berbeda dari biasanya.)"
        d = a.parse_json(a.call(*WRITER, prompt, temperature=1.0, max_tokens=12000, json_mode=True, thinking=False))
        keep = []
        for x in (d or {}).get("briefs", []):
            if not (isinstance(x, dict) and x.get("brief")):
                continue
            grams = b.ngrams(x["brief"])
            if b.bench_overlap(x["brief"]) > 0.2 or (grams and len(grams & train) / len(grams) > 0.2):
                continue
            keep.append(x)
        return {"ctype": job["ctype"], "briefs": keep} if keep else None

    store.run(jobs, one, "brief batches")
    per = defaultdict(list)
    for r in store.rows.values():
        per[r["ctype"]] += [dict(x, ctype=r["ctype"]) for x in r["briefs"]]
    final = []
    for ctype in a.CONTENT_TYPES:
        for k, x in enumerate(per[ctype][:PER_TYPE]):
            final.append(dict(x, id=f"st-{ctype}-{k:03d}", mode="rapikan" if k % 2 == 0 else "tulis"))
    (WORK / "briefs.json").write_text(json.dumps(final, ensure_ascii=False, indent=1))
    print(len(final), "briefs", Counter(x["ctype"] for x in final), Counter(x["mode"] for x in final))


def load_briefs() -> list[dict]:
    return json.loads((WORK / "briefs.json").read_text())


def drafts() -> None:
    rows = [x for x in load_briefs() if x["mode"] == "rapikan"]
    store = b.Store("drafts", WORK)
    jobs = [{"key": x["id"], "brief": x, "generator": USER_MODELS[k % len(USER_MODELS)]} for k, x in enumerate(rows)]

    def one(job):
        text = a.call(*b.GENERATORS[job["generator"]], job["brief"]["brief"], temperature=0.8, max_tokens=8000)
        return {"draft": text, "generator": job["generator"]} if text else None

    store.run(jobs, one, "drafts")


def write_prompts() -> None:
    rows = [{"id": x["id"], "prompt": x["brief"] + DRAFT_SUFFIX} for x in load_briefs() if x["mode"] == "tulis"]
    write_jsonl(RUNS / "stress-write" / "prompts.jsonl", rows)
    print(len(rows), "write prompts")


def all_drafts() -> dict:
    """id -> (draft, who wrote it) for both halves."""
    out = {r["key"]: (r["draft"], r["generator"]) for r in b.Store("drafts", WORK).rows.values()}
    for r in read_jsonl(RUNS / "stress-write" / "outputs.jsonl"):
        out[r["id"]] = (r["answer"], "qwen3.5-4b-base")
    return out


def edit_prompts() -> None:
    d = all_drafts()
    rows = [{"id": x["id"], "prompt": f"{INSTRUCTION}\n\nKebutuhan: {x['brief']}\n\nTeks:\n{d[x['id']][0]}"}
            for x in load_briefs() if x["id"] in d]
    write_jsonl(RUNS / "stress-edit" / "prompts.jsonl", rows)
    print(len(rows), "edit prompts")


def review(limit: str = "") -> None:
    d = all_drafts()
    answers = {r["id"]: r for r in read_jsonl(RUNS / "stress-edit" / "outputs.jsonl")}
    todo = [dict(x, key=x["id"]) for x in load_briefs() if x["id"] in answers and x["id"] in d]
    todo = todo[:int(limit)] if limit else todo
    store = b.Store("review", WORK)
    menu = "\n".join(f"- {k}: {v}" for k, v in PROBLEMS.items())

    def one(x):
        draft, answer = d[x["id"]][0], answers[x["id"]]["answer"]
        hard = a.parse_json(a.call(*FACTS, b.HARD_FACT_PROMPT.format(brief=x["brief"], draft=draft, target=answer),
                                   temperature=0, max_tokens=2000, json_mode=True, thinking=False))
        j = a.parse_json(a.call(*JUDGE, JUDGE_PROMPT.format(problems=menu, brief=x["brief"], draft=draft, answer=answer),
                                temperature=0, max_tokens=1500, json_mode=True, thinking=False))
        if hard is None or j is None:
            return None
        hard = {k: [f for f in (hard.get(k) or []) if isinstance(f, str) and f.strip()] for k in ("added", "changed", "missing")}
        return {"hard": hard, "problems": [p for p in j.get("problems", []) if p in PROBLEMS],
                "evidence": j.get("evidence", ""), "ready": j.get("ready"), "note": j.get("note", ""),
                "finish": answers[x["id"]].get("finish_reason")}

    store.run(todo, one, "review")


def report() -> None:
    briefs_by_id = {x["id"]: x for x in load_briefs()}
    d = all_drafts()
    answers = {r["id"]: r["answer"] for r in read_jsonl(RUNS / "stress-edit" / "outputs.jsonl")}
    rows = list(b.Store("review", WORK).rows.values())
    for r in rows:
        r.update(briefs_by_id[r["key"]])
        h = r["hard"]
        r["hard_ok"] = not (h["added"] or h["changed"] or h["missing"])
    lines = [f"# Stress test: TuturLM v5 on {len(rows)} new requests\n"]

    def table(group_key: str, title: str) -> None:
        groups = defaultdict(list)
        for r in rows:
            groups[r[group_key]].append(r)
        lines.append(f"\n## By {title}\n")
        lines.append("| " + title + " | n | hard facts kept | ready (1-5) | " + " | ".join(PROBLEMS) + " |")
        lines.append("|" + "---|" * (4 + len(PROBLEMS)))
        for g, rs in sorted(groups.items()):
            n = len(rs)
            ready = [r["ready"] for r in rs if isinstance(r["ready"], (int, float))]
            cells = [f"{sum(p in r['problems'] for r in rs) / n:.0%}" for p in PROBLEMS]
            lines.append(f"| {g} | {n} | {sum(r['hard_ok'] for r in rs) / n:.0%} | "
                         f"{sum(ready) / max(len(ready), 1):.2f} | " + " | ".join(cells) + " |")

    for r in rows:
        r["all"] = "all"
    table("all", "all")
    table("mode", "mode")
    table("ctype", "content type")
    lines.append("\n## Hard-fact failures\n")
    lines.append(f"missing: {sum(bool(r['hard']['missing']) for r in rows)}, added: "
                 f"{sum(bool(r['hard']['added']) for r in rows)}, changed: {sum(bool(r['hard']['changed']) for r in rows)}")
    lines.append("\n## Worst 40 (lowest ready, then most problems)\n")
    worst = sorted(rows, key=lambda r: (r["ready"] if isinstance(r["ready"], (int, float)) else 0, -len(r["problems"])))
    for r in worst[:40]:
        lines.append(f"\n### {r['key']} ({r['mode']}, {r['ctype']}, ready {r['ready']}): {', '.join(r['problems'])}")
        lines.append(f"**Kebutuhan:** {r['brief']}\n")
        lines.append(f"**Hard facts:** {r['hard']}\n")
        lines.append(f"**Judge:** {r['note']} | evidence: {r['evidence']}\n")
        lines.append(f"**Draft ({d[r['key']][1]}):**\n```\n{d[r['key']][0][:1500]}\n```")
        lines.append(f"**TuturLM:**\n```\n{answers[r['key']]}\n```")
    (WORK / "report.txt").write_text("\n".join(lines))
    print("report ->", WORK / "report.txt")


if __name__ == "__main__":
    a.load_env()
    stages = {f.__name__: f for f in (briefs, drafts, write_prompts, edit_prompts, review, report)}
    stages[sys.argv[1]](*sys.argv[2:])
