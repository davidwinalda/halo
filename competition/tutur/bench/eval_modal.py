"""Run the answering half of eval_tutur.py on a Modal GPU in the public Halo image, then score locally.

  modal run bench/eval_modal.py --seed 8 [--adapter /mnt/halo/checkpoints/sft-v5q35-2364-e4/checkpoint-574] [--limit 3]
  python bench/eval_tutur.py --seed 8 [--adapter ...] --answers bench/runs/<name>/answers_modal.jsonl

Answers are written to bench/runs/<name>/answers_modal.jsonl, the name eval_tutur.py would pick.
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env({"HF_HOME": "/mnt/halo/hf"})
         .add_local_file(HERE / "eval_tutur.py", "/code/eval_tutur.py"))
volume = modal.Volume.from_name("tutur-halo", create_if_missing=True, version=2)
app = modal.App("tutur-eval")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def answer(prompts: list[str], model_id: str, adapter: str, seed: int, temperature: float) -> list[str]:
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415

    sys.modules["score"] = type(sys)("score")  # eval_tutur imports score for scoring, which this half never calls
    spec = importlib.util.spec_from_file_location("eval_tutur", "/code/eval_tutur.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.answer(prompts, model_id, adapter, seed, temperature)


@app.local_entrypoint()
def main(seed: int = 7, adapter: str = "", model: str = "Qwen/Qwen3.5-4B", limit: int = 0, temperature: float = 0.7,
         variant: str = "") -> None:
    """variant names a second adapter's runs (eval-tuturlm-<variant>-s7) so they do not overwrite v5's."""
    import sys  # noqa: PLC0415

    sys.path.insert(0, str(HERE))
    import score as s  # noqa: PLC0415

    tag = "" if temperature == 0.7 else f"-t{round(temperature * 10):02d}"  # eval_tutur.run_name, which needs torch-free import
    name = f"eval-{'tuturlm' if adapter else 'base'}{f'-{variant}' if variant else ''}{tag}-s{seed}"
    items = s.items()[:limit] if limit else s.items()
    texts = answer.remote([s.build_prompt(name, it, None, None) for it in items], model, adapter, seed, temperature)
    out = s.RUNS / name / "answers_modal.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"id": it["id"], "answer": t}, ensure_ascii=False) + "\n"
                           for it, t in zip(items, texts, strict=True)))
    print(f"{len(texts)} answers -> {out}")
