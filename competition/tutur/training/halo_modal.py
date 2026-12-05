"""Run Halo 1.3.0 on Modal (one H100) for tutur.: SFT with LoRA on Qwen3-4B-Instruct-2507.

Smoke test (pipeline check, 30 steps on 200 rows):
  modal volume put tutur-halo training/smoke_data /data/smoke     (once, from tutur/)
  .venv/bin/modal run training/halo_modal.py::main
White Circle policies (preview, then create):
  .venv/bin/modal run training/halo_modal.py::policies
  .venv/bin/modal run training/halo_modal.py::policies --apply
Follows human-docs/modal.md of the Halo competition branch.
"""

from pathlib import Path

import modal

app = modal.App("tutur-halo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
)
volume = modal.Volume.from_name("tutur-halo", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def smoke() -> int:
    import os
    import subprocess
    import whitehalo as wh

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"], check=False)
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path("/mnt/halo/checkpoints/smoke-qwen3-4b-lora"),
        dataset=("/mnt/halo/data/smoke/train.jsonl",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="test_size", value=0.05),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=2),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="max_steps", value=30),
            wh.ConfigEntry(key="max_length", value=4096),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="eval_strategy", value="steps"),
            wh.ConfigEntry(key="eval_steps", value=15),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=30),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode




@app.function(image=image, timeout=900)
def whitecircle_policies(environment_id: str, region: str, dry_run: bool, api_key: str, policies_json: str) -> str:
    """Create (or, with dry_run, only preview) tutur's White Circle policies; returns the tool's output."""
    import os
    import subprocess

    os.chdir("/workspace")
    Path("/root/tutur_policies.json").write_text(policies_json)
    cmd = ["halo", "run", "create-whitecircle-policies", "--environment-id", environment_id,
           "--policies", "/root/tutur_policies.json", "--region", region]
    if dry_run:
        cmd.append("--dry-run")
    # The key travels only as this call's argument: no Modal secret is stored
    out = subprocess.run(cmd, env={**os.environ, "WHITECIRCLE_API_KEY": api_key}, capture_output=True, text=True)
    return out.stdout + out.stderr


@app.function(image=image, timeout=3600)
def score_offline(config_yaml: str, rows_jsonl: str, api_key: str, chunk: int = 1, pause: float = 4.0) -> str:
    """Score rows (prompt + completions) with a YAML's reward terms via Halo's score-offline-grpo; returns JSONL.

    Rows go in small chunks with a pause between, because the White Circle promo account rate-limits bursts.
    A row whose completions were dropped (failed checks) is written as {"failed": true}, so output lines match input.
    """
    import json
    import os
    import subprocess
    import time

    work = Path("/tmp/score")
    work.mkdir(parents=True, exist_ok=True)
    (work / "config.yaml").write_text(config_yaml)
    os.chdir("/workspace")
    lines = [l for l in rows_jsonl.splitlines() if l.strip()]
    out_lines, log = [], []
    for start in range(0, len(lines), chunk):
        part = lines[start:start + chunk]
        (work / "rows.jsonl").write_text("\n".join(part) + "\n")
        out = subprocess.run(["halo", "run", "score-offline-grpo", str(work / "config.yaml"),
                              "--input", str(work / "rows.jsonl"), "--output", str(work / "scored.jsonl")],
                             env={**os.environ, "WHITECIRCLE_API_KEY": api_key}, capture_output=True, text=True)
        log.append(out.stderr[-800:])
        scored = [json.loads(l) for l in (work / "scored.jsonl").read_text().splitlines()] if out.returncode == 0 else []
        for line in part:  # keep only rows that came back whole
            row = json.loads(line)
            match = next((r for r in scored if r["prompt"] == row["prompt"] and len(r["rewards"]) == len(row["completions"])), None)
            out_lines.append(json.dumps({"rewards": match["rewards"]} if match else {"failed": True}))
        time.sleep(pause)
    return "\n".join(out_lines) + "\n#LOG#\n" + "\n".join(log)[-6000:]


def read_env() -> dict:
    env = {}
    for line in (Path(__file__).resolve().parents[3] / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


@app.local_entrypoint()
def calibrate(only: str = "", limit: int = 3) -> None:
    """Score training/whitecircle/calib/rows.jsonl with each calib/*.yaml, in parallel; writes calib/scored_<name>.jsonl."""
    calib = Path(__file__).resolve().parent / "whitecircle" / "calib"
    key = read_env()["WHITECIRCLE_API_KEY"]
    rows = (calib / "rows.jsonl").read_text()
    if only:
        rows = "".join(rows.splitlines(keepends=True)[:limit])
    configs = sorted(c for c in calib.glob("*.yaml") if not only or c.stem == only)
    outs = score_offline.starmap([(c.read_text(), rows, key) for c in configs])
    for c, out in zip(configs, outs):
        data, _, log = out.partition("\n#LOG#\n")
        (calib / f"scored_{c.stem}.jsonl").write_text(data)
        (calib / f"log_{c.stem}.txt").write_text(log)
        print("scored", c.stem)


@app.local_entrypoint()
def policies(apply: bool = False, file: str = "policies.json") -> None:
    """Preview (default) or create the policies in whitecircle/<file>. Reads WHITECIRCLE_* from the repo-root .env."""
    import os

    env = {}
    for line in (Path(__file__).resolve().parents[3] / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    key, env_id = env.get("WHITECIRCLE_API_KEY", ""), env.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    if not key or not env_id:
        raise SystemExit("Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID in the repo-root .env first")
    spec = (Path(__file__).resolve().parent / "whitecircle" / file).read_text()
    print(whitecircle_policies.remote(env_id, env.get("WHITECIRCLE_REGION") or "us", not apply, key, spec))


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    if rc != 0:  # whitehalo returns the trainer's exit code instead of raising
        raise SystemExit(f"Halo SFT failed with exit code {rc}")
    print("Halo SFT smoke test passed")
