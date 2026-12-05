"""R1: run base Qwen3-4B-Instruct-2507 on one Modal GPU, as a writer (20 prompts) and as an editor (30 stiff drafts).

Usage (from tutur/):  .venv/bin/modal run experiments/r1_qwen_modal.py
Writes experiments/model-compare/results/qwen3-4b.jsonl and experiments/r1_editor/qwen3-4b.jsonl.
"""

import json
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TEMPERATURE = 0.7
MAX_TOKENS = 512
SEED = 7

EDITOR_INSTRUCTION = (
    "Kamu adalah editor konten berbahasa Indonesia. Tulis ulang draf di bawah supaya terdengar natural, "
    "seperti ditulis orang Indonesia asli untuk kebutuhan tersebut. Pertahankan makna, fakta, nama, angka, dan "
    "ajakan (CTA) yang ada. Jangan menambah fakta baru. Jangan beri pembuka, penjelasan, pilihan versi, atau format "
    "markdown. Keluarkan hanya satu teks hasil akhir.\n\n"
    "Kebutuhan awal: {brief}\n\nDraf:\n{draft}"
)

app = modal.App("tutur-r1-qwen")
# vLLM 0.11 targets transformers 4.x; transformers 5 removed a tokenizer attribute it reads at load
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.11.0", "transformers>=4.56,<5")
hf_cache = modal.Volume.from_name("tutur-hf-cache", create_if_missing=True)


@app.function(gpu="L4", image=image, timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def generate(conversations: list[list[dict]]) -> list[dict]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.9, seed=SEED)
    params = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS, seed=SEED)
    outputs = llm.chat(conversations, params)
    hf_cache.commit()
    return [
        {"answer": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason, "tokens": len(o.outputs[0].token_ids)}
        for o in outputs
    ]


@app.local_entrypoint()
def main():
    here = Path(__file__).resolve().parent
    prompts = json.loads((here / "model-compare" / "prompts.json").read_text())
    drafts = json.loads((here / "editor_drafts.json").read_text())

    writer = [[{"role": "user", "content": p["prompt"]}] for p in prompts]
    editor = [[{"role": "user", "content": EDITOR_INSTRUCTION.format(brief=d["brief"], draft=d["draft"])}] for d in drafts]
    results = generate.remote(writer + editor)

    out_w = here / "model-compare" / "results" / "qwen3-4b.jsonl"
    out_w.write_text("".join(
        json.dumps({**p, "model": "Qwen3-4B-Instruct-2507", **r}, ensure_ascii=False) + "\n"
        for p, r in zip(prompts, results[: len(prompts)])
    ))
    out_e = here / "r1_editor" / "qwen3-4b.jsonl"
    out_e.parent.mkdir(exist_ok=True)
    out_e.write_text("".join(
        json.dumps({**d, "editor_model": MODEL, **r}, ensure_ascii=False) + "\n"
        for d, r in zip(drafts, results[len(prompts):])
    ))
    print(f"writer: {out_w}\neditor: {out_e}")
