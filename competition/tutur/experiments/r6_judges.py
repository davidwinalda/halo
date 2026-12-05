"""R6 part B: which judge + question framing recognizes real human Indonesian over an AI edit?

20 pairs (human vs prompted Qwen3-4B edit, from R5), both orders, 2 framings, 5 judges.
Accuracy = share of pairs where the judge picks the human text in both orders (strict) or in one (split).
Usage (from tutur/experiments/): ../.venv/bin/python r6_judges.py
"""

import json
import os
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi

import r2r3_nebius as nb

HERE = Path(__file__).resolve().parent
CTX = ssl.create_default_context(cafile=certifi.where())
JUDGES = {
    "gpt-oss-120b (OpenRouter)": ("openrouter", "openai/gpt-oss-120b"),
    "Kimi-K3 (Nebius)": ("nebius", "moonshotai/Kimi-K3"),
    "GLM-5.3 (Nebius)": ("nebius", "zai-org/GLM-5.3"),
    "DeepSeek-V4.1-Flash (Nebius)": ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    "Qwen3.8-27B (Nebius)": ("nebius", "Qwen/Qwen3.8-27B"),
}
FRAMINGS = {
    "natural": ("Mana yang lebih terdengar ditulis langsung oleh orang Indonesia asli (natural, tidak kaku, tidak seperti "
                "AI, tidak seperti terjemahan, tanpa frasa aneh)? Abaikan panjang dan kerapian format."),
    "authorship": ("Salah satu teks ditulis oleh orang Indonesia asli di media sosial atau forum, satunya dibuat oleh AI. "
                   "Mana yang ditulis manusia? Perhatikan gaya: manusia sering singkat, spontan, tidak rapi, pakai "
                   "singkatan, tidak menjelaskan berlebihan, tidak memakai daftar bernomor atau format tebal."),
}
PROMPT = "{question}\n\nKebutuhan: {brief}\n\nTeks A:\n{a}\n\nTeks B:\n{b}\n\nJawab hanya satu huruf: A atau B."


def ask(provider: str, model: str, content: str) -> str:
    if provider == "openrouter":
        url, key = "https://openrouter.ai/api/v1/chat/completions", os.environ["OPENROUTER_API_KEY"]
    else:
        url, key = "https://api.tokenfactory.nebius.com/v1/chat/completions", os.environ["NEBIUS_API_KEY"]
    body = {"model": model, "temperature": 0, "max_tokens": 3000, "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=240, context=CTX) as r:
            text = (json.load(r)["choices"][0]["message"].get("content") or "").strip().upper()
    except Exception as e:  # a failed call counts as no answer, reported below
        return f"ERR {type(e).__name__}"
    return "A" if text.startswith("A") else "B" if text.startswith("B") else "?"


def main() -> None:
    nb.load_env()
    items = {i["id"]: i for i in json.loads((HERE / "r5_items.json").read_text())}
    for line in (HERE / "r5_qwen.jsonl").read_text().splitlines():
        r = json.loads(line)
        items[r["id"]]["qwen_edit"] = r["qwen_edit"]
    jobs = []
    for judge, (prov, model) in JUDGES.items():
        for fname, q in FRAMINGS.items():
            for it in items.values():
                jobs.append((judge, fname, it["id"], "human_A", prov, model,
                             PROMPT.format(question=q, brief=it["brief"], a=it["human"], b=it["qwen_edit"])))
                jobs.append((judge, fname, it["id"], "human_B", prov, model,
                             PROMPT.format(question=q, brief=it["brief"], a=it["qwen_edit"], b=it["human"])))
    with ThreadPoolExecutor(12) as pool:
        answers = list(pool.map(lambda j: ask(j[4], j[5], j[6]), jobs))
    votes = {}
    for (judge, fname, iid, order, *_), ans in zip(jobs, answers):
        human_letter = "A" if order == "human_A" else "B"
        votes.setdefault((judge, fname, iid), []).append(ans == human_letter if ans in "AB" else None)
    rows = []
    print(f"{'judge':30s} {'framing':11s} strict  split  wrong  errors")
    for judge in JUDGES:
        for fname in FRAMINGS:
            vs = [v for (j, f, _), v in votes.items() if j == judge and f == fname]
            strict = sum(all(x is True for x in v) for v in vs)
            wrong = sum(all(x is False for x in v) for v in vs)
            errors = sum(any(x is None for x in v) for v in vs)
            split = len(vs) - strict - wrong - errors
            rows.append({"judge": judge, "framing": fname, "strict": strict, "split": split, "wrong": wrong, "errors": errors})
            print(f"{judge:30s} {fname:11s} {strict:>3}/20  {split:>3}    {wrong:>3}    {errors:>3}")
    (HERE / "r6_judges.json").write_text(json.dumps({"rows": rows, "votes": {"|".join(k): v for k, v in votes.items()}}, indent=1))


if __name__ == "__main__":
    main()
