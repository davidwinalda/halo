"""Send the same Indonesian prompts to several candidate base models and save the answers side by side.

Usage (keys are read from the Halo checkout's .env, never printed):
    python3 compare.py --qwen-url https://<endpoint>.endpoints.huggingface.cloud [--only qwen3-4b]
Outputs: results/<model>.jsonl and report.html next to this file.
"""

import argparse
import html
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi

# python.org builds on macOS ship without a CA bundle, so trust certifi's explicitly
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
HERE = Path(__file__).resolve().parent
ENV_FILE = HERE.parents[3] / ".env"  # repo root
TEMPERATURE = 0.7
MAX_TOKENS = 512
SEED = 7

OPENROUTER = "https://openrouter.ai/api/v1"
MODELS = {
    # key: (display name, base_url or None for the HF endpoint, model id, key env var, track)
    "qwen3-4b": ("Qwen3-4B-Instruct-2507", None, "Qwen/Qwen3-4B-Instruct-2507", "HF_TOKEN", "ft-hf"),
    "ministral-3b": ("Ministral-3-3B", OPENROUTER, "mistralai/ministral-3b-2512", "OPENROUTER_API_KEY", "ft-mistral"),
    "qwen3.5-9b": ("Qwen3.5-9B", OPENROUTER, "qwen/qwen3.5-9b", "OPENROUTER_API_KEY", "ft-hf"),
    "inkling-2-mini": ("Inkling-2-Mini", OPENROUTER, "thinkingmachines/inkling-2-mini", "OPENROUTER_API_KEY", "ft-inkling"),
    "gemma-3-4b": ("Gemma-3-4B (reference)", OPENROUTER, "google/gemma-3-4b-it", "OPENROUTER_API_KEY", "reference"),
}


def load_env(path: Path) -> None:
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def chat(base_url: str, api_key: str, model: str, prompt: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
    }
    if base_url == OPENROUTER:
        body["reasoning"] = {"enabled": False}
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180, context=SSL_CONTEXT) as response:
                data = json.load(response)
            break
        except urllib.error.HTTPError as error:
            if error.code in (429, 502, 503) and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            return {"error": f"HTTP {error.code}: {error.read().decode()[:300]}"}
        except (urllib.error.URLError, TimeoutError) as error:
            if isinstance(getattr(error, "reason", None), ssl.SSLError):
                return {"error": str(error)}  # a certificate problem will not fix itself on retry
            if attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            return {"error": str(error)}
    choice = data["choices"][0]
    return {
        "answer": choice["message"].get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
        "seconds": round(time.time() - started, 1),
    }


def run_model(key: str, prompts: list[dict], qwen_url: str | None) -> list[dict]:
    name, base_url, model_id, key_env, _ = MODELS[key]
    if base_url is None:
        if not qwen_url:
            raise SystemExit("--qwen-url is required for qwen3-4b")
        base_url = qwen_url.rstrip("/") + "/v1"
    api_key = os.environ[key_env]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda p: {**p, "model": name, **chat(base_url, api_key, model_id, p["prompt"])}, prompts))
    out = HERE / "results" / f"{key}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")
    errors = sum("error" in r for r in results)
    print(f"{name}: {len(results) - errors}/{len(results)} answers saved to {out.relative_to(HERE)}")
    return results


def write_report(prompts: list[dict]) -> Path:
    by_model = {}
    for key in MODELS:
        path = HERE / "results" / f"{key}.jsonl"
        if path.exists():
            by_model[key] = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    head = "".join(f"<th>{html.escape(MODELS[k][0])}<br><small>{MODELS[k][4]}</small></th>" for k in by_model)
    rows = []
    for p in prompts:
        cells = []
        for key, answers in by_model.items():
            r = answers.get(p["id"], {})
            text = r.get("answer") or f"[{r.get('error', 'missing')}]"
            cut = " <em>(cut at max tokens)</em>" if r.get("finish_reason") == "length" else ""
            cells.append(f"<td><pre>{html.escape(text.strip())}</pre>{cut}</td>")
        rows.append(f"<tr><th class=p>{p['id']} · {p['capability']}<br>{html.escape(p['prompt'])}</th>{''.join(cells)}</tr>")
    page = f"""<!doctype html><meta charset=utf-8><title>TuturBench pilot: base model comparison</title>
<style>body{{font:14px system-ui;margin:16px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;vertical-align:top;padding:6px;min-width:260px}}
th.p{{background:#f4f4f4;text-align:left;min-width:200px}}pre{{white-space:pre-wrap;font:13px system-ui;margin:0}}</style>
<h1>Base model comparison (temperature {TEMPERATURE}, max {MAX_TOKENS} tokens, seed {SEED})</h1>
<table><tr><th>Prompt</th>{head}</tr>{''.join(rows)}</table>"""
    report = HERE / "report.html"
    report.write_text(page)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-url", help="HF Inference Endpoint URL serving Qwen3-4B")
    parser.add_argument("--only", nargs="*", choices=list(MODELS), help="run only these models")
    args = parser.parse_args()
    load_env(ENV_FILE)
    prompts = json.loads((HERE / "prompts.json").read_text())
    for key in args.only or MODELS:
        run_model(key, prompts, args.qwen_url)
    print(f"report: {write_report(prompts)}")


if __name__ == "__main__":
    main()
