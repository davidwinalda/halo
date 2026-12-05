"""TuturBench v0 builder: the frozen exam for tutur. (built before any training data).

Part 1 "familiar" (140): new briefs; drafts from generator families that training also uses.
Part 2 "unseen" (100): new briefs; drafts from families training never uses (Mistral, Meta Llama).
Part 3 "dont_touch" (36): good real human texts (r/indonesia CC-BY-4.0, Tokopedia reviews Apache-2.0)
  that an editor should leave almost unchanged; their sources are excluded from training.
Briefs are written by Qwen3.8-27B (training briefs come from Kimi-K3) and checked for overlap with training briefs.

Usage (from competition/tutur/): python bench/build.py briefs|drafts|dont_touch|freeze
"""

import hashlib
import itertools
import json
import random
import re
import sys
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
import r7_audit as a  # noqa: E402

OUT = HERE / "v0"
BRIEF_WRITER = ("nebius", "Qwen/Qwen3.8-27B")
FAMILIAR = ["kimi-k3", "deepseek-v4.1-flash", "glm-5.3", "qwen3.8-27b", "gpt-oss-120b", "gpt-5.4-mini", "gemini-3.8-flash"]
UNSEEN = {"mistral-medium-3.5": ("openrouter", "mistralai/mistral-medium-3-5"),
          "llama-4-maverick": ("openrouter", "meta-llama/llama-4-maverick")}
PER_TYPE = {"familiar": 14, "unseen": 10}
JUDGE = ("nebius", "moonshotai/Kimi-K3")

BRIEF_PROMPT = """Buat {n} permintaan (brief) realistis yang diketik orang Indonesia ke chatbot AI untuk membuat: {ctype}.
Industri, berurutan: {industries}.

Syarat:
- Tulis seperti orang sungguhan: variasikan panjang dan gaya (singkat-santai dengan typo wajar, rapi-detail, formal).
- Sertakan fakta konkret yang harus dipertahankan: nama brand/orang/tempat (fiktif), harga, tanggal, angka, CTA.
- Sebut platform/tujuan dan nada. Register campur: kira-kira sepertiga santai, sepertiga netral, sepertiga formal.
- Situasi harus berbeda-beda dan spesifik; hindari ide umum seperti "promo diskon akhir tahun" berulang.
- Jangan minta AI "terdengar natural".
{avoid}
Keluarkan JSON saja:
{{"briefs": [{{"industry": "...", "register": "formal|neutral|casual", "brief": "...", "facts": ["fakta penting", "..."]}}]}}"""


def ngrams(text: str, n: int = 8) -> set:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap(text: str, pool: list[set]) -> float:
    g = ngrams(text)
    return max((len(g & p) / len(g) for p in pool if g), default=0.0)


def briefs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train_briefs = [ngrams(b["brief"]) for b in json.loads((HERE.parent / "experiments" / "r7" / "briefs.json").read_text())]
    need = PER_TYPE["familiar"] + PER_TYPE["unseen"]  # 24 per content type

    def one(ctype: str) -> list[dict]:
        got = []
        for batch in range(4):  # 12 per call, until 24 kept
            inds = [a.INDUSTRIES[(batch * 12 + k) % 10] for k in range(12)]
            avoid = "" if not got else "- Jangan mengulang situasi ini: " + "; ".join(b["brief"][:60] for b in got[-12:])
            d = a.parse_json(a.call(*BRIEF_WRITER, BRIEF_PROMPT.format(n=12, ctype=a.CONTENT_TYPES[ctype],
                             industries="; ".join(inds), avoid=avoid), temperature=0.9, max_tokens=12000,
                             json_mode=True, thinking=False))
            for b in (d or {}).get("briefs", []):
                if isinstance(b, dict) and b.get("brief") and overlap(b["brief"], train_briefs) <= 0.2:
                    got.append({"ctype": ctype, **b})
            if len(got) >= need:
                break
        return got[:need]

    with ThreadPoolExecutor(10) as pool:
        rows = [b for batch in pool.map(one, a.CONTENT_TYPES) for b in batch]
    for k, b in enumerate(rows):
        b["id"] = f"tb-{b['ctype']}-{k:03d}"
    (OUT / "briefs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(len(rows), "briefs", Counter(b["ctype"] for b in rows), Counter(b.get("register") for b in rows))


def drafts() -> None:
    rows = json.loads((OUT / "briefs.json").read_text())
    rng = random.Random(13)
    jobs = []
    for ctype in a.CONTENT_TYPES:
        bs = [b for b in rows if b["ctype"] == ctype]
        rng.shuffle(bs)
        fam = bs[:PER_TYPE["familiar"]]
        uns = bs[PER_TYPE["familiar"]:PER_TYPE["familiar"] + PER_TYPE["unseen"]]
        jobs += [(b, "familiar", FAMILIAR[k % len(FAMILIAR)]) for k, b in enumerate(fam)]
        jobs += [(b, "unseen", list(UNSEEN)[k % len(UNSEEN)]) for k, b in enumerate(uns)]

    def one(job):
        b, part, gen = job
        prov, model = UNSEEN.get(gen) or a.GENERATORS[gen]
        draft = a.call(prov, model, b["brief"], temperature=0.8, max_tokens=8000)
        return {**b, "part": part, "generator": gen, "draft": draft}

    with ThreadPoolExecutor(16) as pool:
        items = list(pool.map(one, jobs))
    ok = [i for i in items if i["draft"]]
    (OUT / "items_edit.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in ok))
    print(f"{len(ok)}/{len(items)} drafts", Counter((i["part"], i["generator"]) for i in ok))


def dont_touch() -> None:
    from datasets import load_dataset  # noqa: PLC0415  (heavy, only this step needs it)
    warnings.filterwarnings("ignore")
    rng = random.Random(21)
    red = [r["body"] for r in itertools.islice(load_dataset("jonathanjordan21/reddit-id-sarcasm-enriched", split="train",
           streaming=True), 20000) if r.get("body") and 12 <= len(r["body"].split()) <= 80 and "http" not in r["body"]]
    tok = [r["text"] for r in itertools.islice(load_dataset("farhamu/tokopedia-product-reviews-2019", split="train",
           streaming=True), 20000) if r.get("text") and 12 <= len(r["text"].split()) <= 80]
    cands = [("reddit", t) for t in rng.sample(red, 220)] + [("tokopedia", t) for t in rng.sample(tok, 220)]
    prompt = ("Teks berikut ditulis orang Indonesia. Apakah ini contoh tulisan yang natural DAN rapi untuk jenisnya "
              "(tidak asal-asalan, tidak penuh typo, kalimat jelas, bukan spam), sehingga editor yang baik tidak perlu "
              "mengubahnya? Jawab JSON saja: {{\"natural\": 1-5, \"careful\": 1-5}}\n\nTeks:\n{t}")

    def rate(c):
        d = a.parse_json(a.call(*JUDGE, prompt.format(t=c[1]), temperature=0, max_tokens=300, json_mode=True, thinking=False))
        return {"source": c[0], "text": c[1], **(d or {})}

    with ThreadPoolExecutor(12) as pool:
        rated = list(pool.map(rate, cands))
    keep = []
    for src in ("reddit", "tokopedia"):
        good = [r for r in rated if r["source"] == src and r.get("natural", 0) >= 4 and r.get("careful", 0) >= 4]
        keep += good[:18]
    rows = [{"id": f"tb-keep-{k:03d}", "part": "dont_touch", "ctype": "casual" if r["source"] == "reddit" else "product_review",
             "source": r["source"], "license": "CC-BY-4.0" if r["source"] == "reddit" else "Apache-2.0",
             "brief": "(teks asli, sudah natural)", "draft": r["text"]} for k, r in enumerate(keep)]
    (OUT / "items_dont_touch.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), "dont-touch items", Counter(r["source"] for r in rows), "| rated", len(rated))


def freeze() -> None:
    rows = [json.loads(l) for f in ("items_edit.jsonl", "items_dont_touch.jsonl")
            for l in (OUT / f).read_text().splitlines()]
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    (OUT / "tuturbench_v0.jsonl").write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()
    (OUT / "FROZEN.json").write_text(json.dumps({"items": len(rows), "sha256": digest,
                                                 "parts": Counter(r["part"] for r in rows)}, indent=1))
    print(len(rows), "items frozen, sha256", digest[:16], Counter(r["part"] for r in rows))


if __name__ == "__main__":
    a.load_env()
    {"briefs": briefs, "drafts": drafts, "dont_touch": dont_touch, "freeze": freeze}[sys.argv[1]]()
