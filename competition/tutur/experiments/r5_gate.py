"""R5 gate: does prompted base Qwen3-4B already edit AI drafts into human-quality Indonesian?

Items: 10 Instagram captions (R3) + 10 r/indonesia comments (CC-BY), each with a realistic AI draft made "via brief".
Editors: base Qwen3-4B (prompted, Modal) and Kimi-K3 (prompted, Nebius).
Judge: pairwise, blind, both orders, via OpenRouter; asks which reads as written by a native Indonesian person.

Steps (from tutur/):
  .venv/bin/python experiments/r5_gate.py build     # Nebius: reddit briefs + drafts, Kimi edits
  .venv/bin/modal run experiments/r5_gate.py         # Modal: Qwen3-4B edits
  .venv/bin/python experiments/r5_gate.py judge     # OpenRouter: blind pairwise judge
"""

import itertools
import json
import random
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ITEMS = HERE / "r5_items.json"
QWEN_OUT = HERE / "r5_qwen.jsonl"
JUDGE_MODEL = "openai/gpt-oss-120b"

app = modal.App("tutur-r5-qwen")
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.11.0", "transformers>=4.56,<5")
hf_cache = modal.Volume.from_name("tutur-hf-cache", create_if_missing=True)


@app.function(gpu="L4", image=image, timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def qwen_edit(prompts: list[str]) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model="Qwen/Qwen3-4B-Instruct-2507", max_model_len=8192, gpu_memory_utilization=0.9, seed=7)
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0.7, max_tokens=512, seed=7))
    return [o.outputs[0].text for o in outs]


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(HERE))
    from r1_qwen_modal import EDITOR_INSTRUCTION

    items = json.loads(ITEMS.read_text())
    edits = qwen_edit.remote([EDITOR_INSTRUCTION.format(brief=i["brief"], draft=i["draft"]) for i in items])
    QWEN_OUT.write_text("".join(json.dumps({"id": i["id"], "qwen_edit": e}, ensure_ascii=False) + "\n" for i, e in zip(items, edits)))
    print("saved", QWEN_OUT)


def build() -> None:
    sys.path.insert(0, str(HERE))
    from datasets import load_dataset

    import r2r3_nebius as nb
    from aiisme import score
    from r1_qwen_modal import EDITOR_INSTRUCTION

    nb.load_env()
    rows = list(itertools.islice(load_dataset("jonathanjordan21/reddit-id-sarcasm-enriched", split="train", streaming=True), 4000))
    pool = [r["body"].strip() for r in rows if r.get("body") and r["body"] not in ("[deleted]", "[removed]")
            and 15 <= len(r["body"].split()) <= 80 and "http" not in r["body"] and not score(r["body"])["flags"]["english_heavy"]]
    random.seed(21)
    reddit = random.sample(pool, 10)
    brief_q = ("Komentar di bawah ditulis seseorang di forum online Indonesia. Tulis satu kalimat permintaan (brief) yang "
               "mungkin diketik orang itu ke asisten AI untuk menghasilkan komentar seperti ini, termasuk poin-poin "
               "pentingnya. Keluarkan hanya brief-nya.\n\nKomentar:\n{caption}")
    items = [{"id": f"ig{k}", "source": "instagram", "human": r["human"], "brief": r["brief"], "draft": r["aiify_via_brief"]}
             for k, r in enumerate(json.loads(l) for l in (HERE / "r3_aiify.jsonl").read_text().splitlines())]
    for k, text in enumerate(reddit):
        brief = nb.chat(brief_q.format(caption=text), temperature=0.3)
        items.append({"id": f"rd{k}", "source": "reddit", "human": text, "brief": brief, "draft": nb.chat(brief)})
    for it in items:
        it["kimi_edit"] = nb.chat(EDITOR_INSTRUCTION.format(brief=it["brief"], draft=it["draft"]))
    ITEMS.write_text(json.dumps(items, ensure_ascii=False, indent=1))
    print("built", len(items), "items →", ITEMS)


JUDGE = """Kamu penilai bahasa Indonesia yang ketat. Dua teks di bawah menjawab kebutuhan yang sama.
Mana yang lebih terdengar ditulis langsung oleh orang Indonesia asli (natural, tidak kaku, tidak seperti AI,
tidak seperti terjemahan, tanpa frasa aneh)? Abaikan panjang dan kerapian format.

Kebutuhan: {brief}

Teks A:
{a}

Teks B:
{b}

Jawab hanya satu huruf: A atau B."""


def judge() -> None:
    import os
    import ssl
    import urllib.request

    import certifi

    sys.path.insert(0, str(HERE))
    import r2r3_nebius as nb

    nb.load_env()
    ctx = ssl.create_default_context(cafile=certifi.where())
    items = {i["id"]: i for i in json.loads(ITEMS.read_text())}
    for line in QWEN_OUT.read_text().splitlines():
        r = json.loads(line)
        items[r["id"]]["qwen_edit"] = r["qwen_edit"]

    def ask(brief: str, a: str, b: str) -> str:
        body = {"model": JUDGE_MODEL, "temperature": 0, "max_tokens": 2000, "reasoning": {"effort": "low"},
                "messages": [{"role": "user", "content": JUDGE.format(brief=brief, a=a, b=b)}]}
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180, context=ctx) as resp:
            text = (json.load(resp)["choices"][0]["message"].get("content") or "").strip().upper()
        return text[:1]

    pairs = [("human", "qwen_edit"), ("human", "kimi_edit"), ("human", "draft"), ("qwen_edit", "draft")]
    results = []
    for (x, y) in pairs:
        wins = ties = total = 0
        for it in items.values():
            first = ask(it["brief"], it[x], it[y])   # x shown as A
            second = ask(it["brief"], it[y], it[x])  # x shown as B
            x_votes = (first == "A") + (second == "B")
            total += 1
            wins += x_votes == 2
            ties += x_votes == 1
        results.append((x, y, wins, ties, total))
        print(f"{x:10s} vs {y:10s}: {x} wins {wins}/{total}, split {ties}/{total}, {y} wins {total - wins - ties}/{total}")
    (HERE / "r5_judge.json").write_text(json.dumps(results))


if __name__ == "__main__":
    {"build": build, "judge": judge}[sys.argv[1]]()
