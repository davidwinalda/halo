"""R2: a large open model (Kimi-K3 on Nebius) edits the same 30 stiff drafts → the ceiling.
R3: AI-ify 10 real Indonesian Instagram captions two ways, to see which yields realistic stiff drafts:
    (a) direct: "rewrite this the way a generic AI assistant would"
    (b) via brief: write the brief behind the caption, then answer the brief like an assistant (meaning may drift)

Usage (from tutur/experiments/): ../.venv/bin/python r2r3_nebius.py
"""

import csv
import json
import os
import random
import ssl
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aiisme import score  # noqa: E402
from r1_qwen_modal import EDITOR_INSTRUCTION  # noqa: E402

SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
NEBIUS = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "moonshotai/Kimi-K3"

AIIFY_DIRECT = (
    "Tulis ulang caption Instagram di bawah dengan gaya khas asisten AI generik yang kaku: bahasa baku seperti brosur, "
    "frasa klise pemasaran, struktur rapi, nada terlalu sopan. Pertahankan semua fakta, nama, dan maksudnya. "
    "Keluarkan hanya hasilnya.\n\nCaption:\n{caption}"
)
BRIEF = (
    "Caption Instagram di bawah ditulis seseorang. Tulis satu kalimat permintaan (brief) yang mungkin diketik "
    "orang itu ke asisten AI untuk menghasilkan caption seperti ini. Sebut fakta penting (nama, produk, acara). "
    "Keluarkan hanya brief-nya.\n\nCaption:\n{caption}"
)


def load_env() -> None:
    for line in (HERE.parents[2] / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def chat(content: str, temperature: float = 0.7) -> str:
    body = {"model": MODEL, "temperature": temperature, "max_tokens": 3000,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(NEBIUS, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {os.environ['NEBIUS_API_KEY']}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300, context=SSL_CONTEXT) as r:
        return (json.load(r)["choices"][0]["message"].get("content") or "").strip()


def r2() -> None:
    drafts = json.loads((HERE / "editor_drafts.json").read_text())
    with ThreadPoolExecutor(6) as pool:
        outs = list(pool.map(lambda d: chat(EDITOR_INSTRUCTION.format(brief=d["brief"], draft=d["draft"])), drafts))
    out = HERE / "r1_editor" / "kimi-k3.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps({**d, "editor_model": MODEL, "answer": a}, ensure_ascii=False) + "\n"
                           for d, a in zip(drafts, outs)))
    print("R2 saved", out)


def r3() -> None:
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(HERE / "datasets" / "captions.csv", encoding="utf-8", errors="replace")))
    indo = [r["post_caption"].strip() for r in rows
            if len(r["post_caption"].split()) >= 12 and not score(r["post_caption"])["flags"]["english_heavy"]]
    random.seed(11)
    sample = random.sample(indo, 10)

    def one(caption: str) -> dict:
        direct = chat(AIIFY_DIRECT.format(caption=caption))
        brief = chat(BRIEF.format(caption=caption), temperature=0.3)
        via_brief = chat(brief)
        return {"human": caption, "aiify_direct": direct, "brief": brief, "aiify_via_brief": via_brief}

    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(one, sample))
    out = HERE / "r3_aiify.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    for key in ("human", "aiify_direct", "aiify_via_brief"):
        s = [score(r[key])["score"] for r in results]
        w = sorted(len(r[key].split()) for r in results)[len(results) // 2]
        print(f"R3 {key:16s} mean AI-isme {sum(s)/len(s):.3f}  median words {w}")
    print("R3 saved", out)


if __name__ == "__main__":
    load_env()
    r2()
    r3()
