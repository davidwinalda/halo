"""One command that scores a model on TuturBench v0: answer the 276 items, then judge and fact-check the answers.

  python competition/tutur/bench/eval_tutur.py --seed 7                                        # base Qwen3.5-4B
  python competition/tutur/bench/eval_tutur.py --seed 7 --adapter davidwinalda/TuturLM-Qwen3.5-4B-LoRA

Needs one GPU with about 16 GB for answering (plain transformers, the public Halo image has everything) and
BASETEN_API_KEY in the environment for the judges (DeepSeek-V4.1-Flash and Kimi-K3 on Baseten Model APIs, paced
to 12 requests a minute per model, about 75 minutes per model). Prints one JSON line: fair score, sounds human,
hard facts kept. --answers scores answers made elsewhere (a JSONL of {"id", "answer"}) and skips answering.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import score as s

MODEL = "Qwen/Qwen3.5-4B"
REFERENCE_DATASET = "davidwinalda/TuturBench"  # holds the baseline's answers every vote compares against
TEMPERATURE = 0.7
TOP_P = 0.95
MAX_NEW_TOKENS = 1536
BATCH = 20


def answer(prompts: list[str], model_id: str, adapter: str, seed: int, temperature: float = TEMPERATURE) -> list[str]:
    """One sampled answer per prompt, thinking off; Qwen3.5 loads as image-text-to-text so the adapter keys match."""
    import torch  # noqa: PLC0415  (answering only; --answers runs without torch)
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter)
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in prompts]
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i + BATCH], return_tensors="pt", padding=True).to("cuda")
        torch.manual_seed(seed)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=temperature, top_p=TOP_P)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            text = tok.decode([t for t in row.tolist() if t != tok.pad_token_id], skip_special_tokens=True)
            out.append((text.split("</think>", 1)[1] if "</think>" in text else text).strip())
        print(f"  answered {len(out)}/{len(texts)}", flush=True)
    return out


def run_name(adapter: str, seed: int, temperature: float) -> str:
    """eval-<base|tuturlm>[-t03]-s<seed>; the temperature tag appears only off the default."""
    tag = "" if temperature == TEMPERATURE else f"-t{round(temperature * 10):02d}"
    return f"eval-{'tuturlm' if adapter else 'base'}{tag}-s{seed}"


def ensure_reference() -> None:
    """Put the baseline's answers where score.py reads them, from the dataset if they are not here yet."""
    path = s.RUNS / s.REFERENCE / "outputs.jsonl"
    if path.exists():
        return
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Path(hf_hub_download(REFERENCE_DATASET, "reference_base_strong.jsonl", repo_type="dataset")).read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default="", help="LoRA adapter (Hub ID or path); empty scores the base model")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--name", default="", help="run folder under bench/runs (default: derived from model and seed)")
    ap.add_argument("--answers", default="", help="score these answers instead of generating")
    ap.add_argument("--limit", type=int, default=0, help="first N items only (a smoke test)")
    args = ap.parse_args()
    name = args.name or run_name(args.adapter, args.seed, args.temperature)
    run = s.RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    items = s.items()[:args.limit] if args.limit else s.items()
    prompts = [s.build_prompt(name, it, None, None) for it in items]  # TuturLM instruction for base and adapter alike
    (run / "prompts.jsonl").write_text("".join(json.dumps({"id": it["id"], "prompt": p}, ensure_ascii=False) + "\n"
                                               for it, p in zip(items, prompts, strict=True)))
    if args.answers:
        given = {r["id"]: r["answer"] for r in map(json.loads, Path(args.answers).read_text().splitlines())}
        texts = [given[it["id"]] for it in items]
    else:
        started = time.time()
        texts = answer(prompts, args.model, args.adapter, args.seed, args.temperature)
        print(f"{len(texts)} answers in {time.time() - started:.0f}s", flush=True)
    (run / "outputs.jsonl").write_text("".join(json.dumps({"id": it["id"], "answer": t}, ensure_ascii=False) + "\n"
                                               for it, t in zip(items, texts, strict=True)))
    ensure_reference()
    s.score(name)
    s.hardfacts(name)
    m = s.summarize(name)
    edit = [json.loads(line) for line in (run / "scores.jsonl").read_text().splitlines()]
    voted = [r for r in edit if r["part"] != "dont_touch" and "votes" in r]
    m["human"] = sum(sum(r["votes"].values()) for r in voted) / (4 * len(voted)) if voted else None
    print(json.dumps({"run": name, "model": args.model, "adapter": args.adapter, "seed": args.seed, "temperature": args.temperature,
                      **{k: m.get(k) for k in ("fair", "human", "hard_ok", "hard_invented", "ai_phrases", "left_alone",
                                               "n_edit", "n_keep")}}))


if __name__ == "__main__":
    s.a.load_env()
    sys.exit(main())
