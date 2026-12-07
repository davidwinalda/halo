"""Answer TuturBench prompts with Qwen3-4B-Instruct-2507, optionally with a LoRA adapter from the tutur-halo volume.
Usage (from competition/tutur/): .venv/bin/modal run bench/generate_modal.py --system base-simple
                                 .venv/bin/modal run bench/generate_modal.py --system sft-2152 --adapter /mnt/halo/<dir>
                                 (--base /mnt/halo/models/<merged> answers with a merged checkpoint instead of Qwen)
Reads bench/runs/<system>/prompts.jsonl (written by score.py prompts) and writes outputs.jsonl next to it. The answers
are also saved on the volume at /bench/<system>/outputs.jsonl, so a run started with `modal run --detach` survives the
laptop sleeping; fetch them with `modal volume get tutur-halo /bench/<system>/outputs.jsonl bench/runs/<system>/`.
"""

import json
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TEMPERATURE = 0.7
SEED = 7
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.11.0", "transformers>=4.56,<5", "peft>=0.17,<0.18")
hf_cache = modal.Volume.from_name("tutur-hf-cache", create_if_missing=True)
halo_volume = modal.Volume.from_name("tutur-halo", create_if_missing=True)

app = modal.App("tutur-bench-generate")


@app.function(gpu="L4", image=image, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache, "/mnt/halo": halo_volume})
def generate(prompts: list[str], ids: list[str], system: str, adapter: str = "", n: int = 1,
             temperature: float = TEMPERATURE, base: str = MODEL) -> list[dict]:
    """One answer per prompt, or n samples per prompt (GRPO rollouts) as "answers" and "finish_reasons"."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    # tokenizer from the Qwen release: a merged checkpoint's tokenizer file is written by transformers 5, which this
    # image's transformers 4 cannot read, and merging never changes the tokenizer
    llm = LLM(model=base, tokenizer=MODEL, max_model_len=8192, gpu_memory_utilization=0.9, seed=SEED,
              enable_lora=bool(adapter), max_lora_rank=64)
    params = SamplingParams(n=n, temperature=temperature, max_tokens=1536, seed=SEED)
    lora = LoRARequest("tutur", 1, adapter) if adapter else None
    outputs = llm.chat([[{"role": "user", "content": p}] for p in prompts], params, lora_request=lora)
    if n == 1:
        results = [{"answer": o.outputs[0].text.strip(), "finish_reason": o.outputs[0].finish_reason} for o in outputs]
    else:
        results = [{"answers": [c.text.strip() for c in o.outputs], "finish_reasons": [c.finish_reason for c in o.outputs]}
                   for o in outputs]
    out = Path("/mnt/halo/bench") / system
    out.mkdir(parents=True, exist_ok=True)
    (out / "outputs.jsonl").write_text("".join(
        json.dumps({"id": i, **r}, ensure_ascii=False) + "\n" for i, r in zip(ids, results)))
    halo_volume.commit()
    return results


@app.local_entrypoint()
def main(system: str, adapter: str = "", base: str = MODEL):
    run = Path(__file__).resolve().parent / "runs" / system
    jobs = [json.loads(line) for line in (run / "prompts.jsonl").read_text().splitlines()]
    results = generate.remote([j["prompt"] for j in jobs], [j["id"] for j in jobs], system, adapter, base=base)
    (run / "outputs.jsonl").write_text("".join(
        json.dumps({"id": j["id"], **r}, ensure_ascii=False) + "\n" for j, r in zip(jobs, results)))
    cut = sum(r["finish_reason"] == "length" for r in results)
    print(f"{len(results)} answers -> {run / 'outputs.jsonl'} ({cut} cut at max_tokens)")


@app.local_entrypoint()
def rollouts(system: str, adapter: str = "", base: str = MODEL, n: int = 8, temperature: float = 1.0):
    """GRPO rollouts: n samples per prompt of runs/<system>/prompts.jsonl -> runs/<system>/outputs.jsonl."""
    run = Path(__file__).resolve().parent / "runs" / system
    jobs = [json.loads(line) for line in (run / "prompts.jsonl").read_text().splitlines()]
    results = generate.remote([j["prompt"] for j in jobs], [j["id"] for j in jobs], system, adapter, n, temperature, base)
    (run / "outputs.jsonl").write_text("".join(
        json.dumps({"id": j["id"], **r}, ensure_ascii=False) + "\n" for j, r in zip(jobs, results)))
    cut = sum(f == "length" for r in results for f in r["finish_reasons"])
    print(f"{len(results)} prompts x {n} -> {run / 'outputs.jsonl'} ({cut} cut at max_tokens)")


@app.function(gpu="L4", image=image, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache, "/mnt/halo": halo_volume})
def merge_here(adapter: str, output_dir: str) -> str:
    """Fold a LoRA adapter into Qwen with this image's transformers 4 and peft, the stack vLLM here reads back.

    A merge written by Halo's transformers 5 loaded in this vLLM with small errors (the model looped on 3 of 40 exam
    prompts where the same adapter served unmerged looped on none).
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(MODEL).save_pretrained(output_dir)
    halo_volume.commit()
    return output_dir


@app.local_entrypoint()
def merge(adapter: str, output_dir: str):
    print("merged ->", merge_here.remote(adapter, output_dir))
