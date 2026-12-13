"""Answer TuturBench prompts with Qwen3.5-4B (thinking off), optionally with a LoRA adapter from the tutur-halo volume.
Usage (from competition/tutur/):
  .venv/bin/modal run --detach bench/generate_q35_modal.py::start --system S --adapter /mnt/halo/<checkpoint>
  .venv/bin/modal run bench/generate_q35_modal.py::fetch --system S        # writes bench/runs/S/outputs.jsonl
  .venv/bin/modal run bench/generate_q35_modal.py::ask --adapter /mnt/halo/<checkpoint> --text "..."   # one answer
Plain transformers in Halo's own image: vLLM did not serve Qwen3.5 here. The model loads as image-text-to-text because
Halo trains the full composite, so the adapter's keys only match that class (loaded as a causal LM it is silently skipped).
"""
import json
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3.5-4B"
TEMPERATURE = 0.7
SEED = 7
MAX_NEW_TOKENS = 1536
BATCH = 20
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace"}))
volume = modal.Volume.from_name("tutur-halo", create_if_missing=True, version=2)
app = modal.App("tutur-q35-generate")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def generate(prompts: list[str], ids: list, adapter: str = "", save: str = "", scale: float = 1.0,
             temperature: float = TEMPERATURE) -> list[dict]:
    """One answer per prompt (adapter "a+b" averages two adapters); with save, also written to /mnt/halo/<save> so a detached run outlives the laptop.
    scale multiplies the adapter's LoRA scaling (1.0 = as trained; above 1 pushes further in the trained direction)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel
        paths = adapter.split("+")  # "a+b": a model soup, the two adapters' weight changes averaged
        model = PeftModel.from_pretrained(model, paths[0], adapter_name="a0")
        if len(paths) > 1:
            for n, path in enumerate(paths[1:], 1):
                model.load_adapter(path, adapter_name=f"a{n}")
            # "cat" stacks the LoRA factors, so the soup is exactly the weighted sum of the adapters' deltas
            model.add_weighted_adapter([f"a{n}" for n in range(len(paths))], [1 / len(paths)] * len(paths),
                                       "soup", combination_type="cat")
            model.set_adapter("soup")
        scaled = 0
        for module in model.modules():
            if isinstance(getattr(module, "scaling", None), dict):
                module.scaling = {k: v * scale for k, v in module.scaling.items()}
                scaled += 1
        if scale != 1.0 and not scaled:
            raise RuntimeError("scale was set but no LoRA layer was found to scale")
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in prompts]
    rows, started = [], time.time()
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i + BATCH], return_tensors="pt", padding=True).to("cuda")
        torch.manual_seed(SEED)
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=temperature, top_p=0.95)
        for row in out[:, enc["input_ids"].shape[1]:]:
            toks = [x for x in row.tolist() if x != tok.pad_token_id]
            text = tok.decode(toks, skip_special_tokens=True)
            answer = text.split("</think>", 1)[1] if "</think>" in text else text  # the template's empty think block
            rows.append({"answer": answer.strip(), "finish_reason": "length" if len(toks) >= MAX_NEW_TOKENS else "stop"})
    rows = [{"id": i, **r} for i, r in zip(ids, rows, strict=True)]
    if save:
        path = Path("/mnt/halo", save)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        volume.commit()
    print(f"{len(rows)} answers in {time.time() - started:.0f}s")
    return rows


@app.local_entrypoint()
def start(system: str, adapter: str = "", limit: int = 0, temperature: float = TEMPERATURE, prompts_from: str = "") -> None:
    """prompts_from reuses another run's prompts.jsonl, so a temperature sweep shares one prompt file."""
    jobs = [json.loads(line) for line in Path("bench/runs", prompts_from or system, "prompts.jsonl").read_text().splitlines()]
    jobs = jobs[:limit] if limit else jobs
    call = generate.spawn([j["prompt"] for j in jobs], [j["id"] for j in jobs], adapter, f"bench/{system}/outputs.jsonl",
                          1.0, temperature)
    print("spawned", call.object_id)


@app.local_entrypoint()
def variants(spec: str, prompts_dir: str = "bench/runs") -> None:
    """Several runs in parallel containers, each saved to the volume. spec = "name:prompts_system:adapter:scale,..."."""
    calls = []
    for part in spec.split(","):
        name, source, adapter, scale = part.split(":")
        jobs = [json.loads(line) for line in Path(prompts_dir, source, "prompts.jsonl").read_text().splitlines()]
        calls.append(generate.spawn([j["prompt"] for j in jobs], [j["id"] for j in jobs], adapter,
                                    f"bench/{name}/outputs.jsonl", float(scale)))
        print("spawned", name, calls[-1].object_id)
    for call in calls:
        call.get()


@app.local_entrypoint()
def fetch(system: str) -> None:
    data = b"".join(volume.read_file(f"bench/{system}/outputs.jsonl"))
    Path("bench/runs", system).mkdir(parents=True, exist_ok=True)
    Path("bench/runs", system, "outputs.jsonl").write_bytes(data)
    print("answers", data.count(b"\n"))


@app.local_entrypoint()
def ask(text: str, adapter: str = "") -> None:
    print(generate.remote([text], [0], adapter)[0]["answer"])
