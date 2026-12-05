"""R7 step 3: base Qwen3-4B-Instruct-2507 edits every R7 draft twice (simple prompt E0-P, strong prompt E0-P+).
Usage (from tutur/experiments/): ../.venv/bin/modal run r7_qwen_modal.py   → r7/edits.jsonl
"""

import json
import sys
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # same settings as R1, kept here so the cloud container needs no other file
TEMPERATURE = 0.7
SEED = 7
# vLLM 0.11 targets transformers 4.x; transformers 5 removed a tokenizer attribute it reads at load
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.11.0", "transformers>=4.56,<5")
hf_cache = modal.Volume.from_name("tutur-hf-cache", create_if_missing=True)

app = modal.App("tutur-r7-qwen")


@app.function(gpu="L4", image=image, timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def generate(prompts: list[str]) -> list[dict]:
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.9, seed=SEED)
    params = SamplingParams(temperature=TEMPERATURE, max_tokens=1024, seed=SEED)
    outputs = llm.chat([[{"role": "user", "content": p}] for p in prompts], params)
    return [{"answer": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason} for o in outputs]


@app.local_entrypoint()
def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from r7_audit import edit_prompts
    jobs = edit_prompts()
    results = generate.remote([j["prompt"] for j in jobs])
    (here / "r7" / "edits.jsonl").write_text("".join(
        json.dumps({"id": j["id"], "variant": j["variant"], **r}, ensure_ascii=False) + "\n"
        for j, r in zip(jobs, results)))
    print(f"{len(results)} edits → r7/edits.jsonl")
