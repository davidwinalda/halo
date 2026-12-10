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
        "HALO_SCRATCH": "/mnt/halo",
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




def run_name(rows: int, data: str, epochs: int = 2, seed: int = 42) -> str:
    """sft-<rows> for TuturData v0 (the first runs), sft-<data>-<rows> for later versions; -e<n> when not 2 epochs,
    -s<seed> when not the default seed."""
    name = f"sft-{rows}" if data == "v0" else f"sft-{data}-{rows}"
    name = name if epochs == 2 else f"{name}-e{epochs}"
    return name if seed == 42 else f"{name}-s{seed}"


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def sft(rows: int, epochs: int = 2, data: str = "v0", base: str = "Qwen/Qwen3-4B-Instruct-2507", targets: str = "",
        attn: str = "", seed: int = 42) -> int:
    """LoRA SFT of base on /mnt/halo/data/tuturdata_<data>/train_<rows>.jsonl; checkpoints in /mnt/halo/checkpoints/<run name>."""
    import math
    import os
    import tempfile

    name = run_name(rows, data, epochs, seed)
    for sub in ("hf", "hf/datasets", "checkpoints", f"tmp/{name}"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    # whitehalo stages its config on a scratch volume: HALO_SCRATCH, else the largest mount it finds, which on some
    # Modal hosts is the read-only /__modal/.debug_shell; so name the volume, and keep temp files there too
    tmp = f"/mnt/halo/tmp/{name}"
    os.environ.update(HALO_SCRATCH="/mnt/halo", TMPDIR=tmp, TMP=tmp, TEMP=tmp)
    tempfile.tempdir = tmp
    import whitehalo as wh  # noqa: PLC0415 - must follow the scratch setup above

    os.chdir("/workspace")
    steps = math.ceil(rows * 0.97 / 8) * epochs  # 97% train split, 2 x 4 rows per step
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=Path(f"/mnt/halo/checkpoints/{name}"),
        dataset=(f"/mnt/halo/data/tuturdata_{data}/train_{rows}.jsonl",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="test_size", value=0.03),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            # PEFT knows Qwen3's LoRA targets but not Qwen3.5's hybrid layers, so those are named (comma-separated)
            *((wh.ConfigEntry(key="lora_target_modules", value=targets.split(",")),) if targets else ()),
            *((wh.ConfigEntry(key="attn_implementation", value=attn),) if attn else ()),
            wh.ConfigEntry(key="per_device_train_batch_size", value=2),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
            wh.ConfigEntry(key="warmup_steps", value=max(1, steps // 20)),
            wh.ConfigEntry(key="num_train_epochs", value=epochs),
            wh.ConfigEntry(key="max_length", value=8192),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="logging_steps", value=5),
            wh.ConfigEntry(key="eval_strategy", value="epoch"),
            wh.ConfigEntry(key="save_strategy", value="epoch"),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="seed", value=seed),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def dpo(name: str, base: str, beta: float = 0.1, lr: float = 5e-6, epochs: int = 1) -> int:
    """LoRA DPO + SFT anchor of base on /mnt/halo/data/dpo/<name>.jsonl (prompt/chosen/rejected); -> checkpoints/dpo-<name>.

    With LoRA the reference is base itself (adapter disabled), so training stays anchored to the student it starts from.
    """
    import os
    import tempfile

    run = f"dpo-{name}"
    for sub in ("hf", "hf/datasets", "checkpoints", f"tmp/{run}"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    tmp = f"/mnt/halo/tmp/{run}"
    os.environ.update(HALO_SCRATCH="/mnt/halo", TMPDIR=tmp, TMP=tmp, TEMP=tmp)
    tempfile.tempdir = tmp
    import whitehalo as wh  # noqa: PLC0415 - must follow the scratch setup above

    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=Path(f"/mnt/halo/checkpoints/{run}"),
        dataset=(f"/mnt/halo/data/dpo/{name}.jsonl",),
        extra=(
            wh.ConfigEntry(key="test_size", value=0.05),
            wh.ConfigEntry(key="beta", value=beta),
            wh.ConfigEntry(key="loss_type", value=["sigmoid", "sft"]),  # sft = anchor on the teacher's text
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=1),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=8),
            wh.ConfigEntry(key="learning_rate", value=lr),
            wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
            wh.ConfigEntry(key="warmup_steps", value=2),
            wh.ConfigEntry(key="num_train_epochs", value=epochs),
            wh.ConfigEntry(key="max_length", value=6144),
            wh.ConfigEntry(key="gradient_checkpointing", value=True),
            wh.ConfigEntry(key="logging_steps", value=2),
            wh.ConfigEntry(key="eval_strategy", value="epoch"),
            wh.ConfigEntry(key="save_strategy", value="epoch"),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="seed", value=42),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.dpo(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def train_dpo(name: str, base: str, beta: float = 0.1, lr: float = 5e-6, epochs: int = 1, wait: bool = True) -> None:
    """wait=False hands the run to Modal and returns at once (with --detach), so a sleeping laptop cannot cancel it."""
    if not wait:
        call = dpo.spawn(name, base, beta, lr, epochs)
        print(f"dpo-{name} spawned: {call.object_id}")
        return
    code = dpo.remote(name, base, beta, lr, epochs)
    if code:
        raise SystemExit(f"dpo-{name} exited with {code}")
    print(f"dpo-{name} done: /mnt/halo/checkpoints/dpo-{name}")


@app.local_entrypoint()
def train(rows: int, epochs: int = 2, data: str = "v0", base: str = "Qwen/Qwen3-4B-Instruct-2507", targets: str = "",
          gpu: str = "", attn: str = "", wait: bool = True, seed: int = 42) -> None:
    """gpu overrides the H100: Qwen3.5's linear-attention backward refuses this image's Triton on Hopper GPUs.
    wait=False hands the run to Modal and returns at once (with --detach), so a sleeping laptop cannot cancel it."""
    run = sft.with_options(gpu=gpu) if gpu else sft
    if not wait:
        call = run.spawn(rows, epochs, data, base, targets, attn, seed)
        print(f"{run_name(rows, data, epochs, seed)} spawned: {call.object_id}")
        return
    code = run.remote(rows, epochs, data, base, targets, attn, seed)
    name = run_name(rows, data, epochs, seed)
    if code:
        raise SystemExit(f"{name} exited with {code}")
    print(f"{name} done: /mnt/halo/checkpoints/{name}")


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


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def score_offline(config_yaml: str, rows_jsonl: str, api_key: str, chunk: int = 1, pause: float = 4.0,
                  extra_env: dict | None = None, answer_field: str = "", save_to: str = "") -> str:
    """Score rows (prompt + completions) with a YAML's reward terms via Halo's score-offline-grpo; returns JSONL.

    Rows go in small chunks with a pause between, because the White Circle promo account rate-limits bursts.
    extra_env carries other keys a term reads (OPENROUTER_API_KEY for a judge on OpenRouter) for this call only;
    answer_field names the row column a judge reads as its reference.
    A row whose completions were dropped (failed checks) is written as {"failed": true}, so output lines match input.
    save_to (a path under /mnt/halo) saves the lines after each chunk; a rerun scores only missing and failed rows.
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
    saved = Path("/mnt/halo") / save_to if save_to else None
    if saved:
        saved.parent.mkdir(parents=True, exist_ok=True)
        if saved.exists():
            out_lines = saved.read_text().splitlines()
    out_lines += [""] * (len(lines) - len(out_lines))
    todo = [i for i, o in enumerate(out_lines) if not o or '"failed"' in o]  # resume: new rows and failed rows
    for start in range(0, len(todo), chunk):
        idx = todo[start:start + chunk]
        part = [lines[i] for i in idx]
        (work / "rows.jsonl").write_text("\n".join(part) + "\n")
        cmd = ["halo", "run", "score-offline-grpo", str(work / "config.yaml"),
               "--input", str(work / "rows.jsonl"), "--output", str(work / "scored.jsonl")]
        if answer_field:
            cmd += ["--answer_field", answer_field]
        out = subprocess.run(cmd,
                             env={**os.environ, **(extra_env or {}), "WHITECIRCLE_API_KEY": api_key},
                             capture_output=True, text=True)
        log.append(out.stderr[-800:])
        scored = [json.loads(l) for l in (work / "scored.jsonl").read_text().splitlines()] if out.returncode == 0 else []
        for i, line in zip(idx, part):  # keep only rows that came back whole
            row = json.loads(line)
            match = next((r for r in scored if r["prompt"] == row["prompt"] and len(r["rewards"]) == len(row["completions"])), None)
            out_lines[i] = json.dumps({"rewards": match["rewards"]} if match else {"failed": True})
        if saved:
            saved.write_text("\n".join(o for o in out_lines if o) + "\n")
            volume.commit()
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
def judge_calib(only: str = "", rows_file: str = "rows.jsonl", answer_field: str = "") -> None:
    """Score grpo/calib/<rows_file> with each grpo/calib/judge_*.yaml (or only judge_<only>); writes scored_<name>.jsonl."""
    calib = Path(__file__).resolve().parent / "grpo" / "calib"
    env = read_env()
    rows = (calib / rows_file).read_text()
    configs = sorted(c for c in calib.glob("judge_*.yaml") if not only or c.stem == f"judge_{only}")
    outs = score_offline.starmap([(c.read_text(), rows, env["WHITECIRCLE_API_KEY"], 10, 0.0, {"OPENROUTER_API_KEY": env["OPENROUTER_API_KEY"]},
                                   answer_field) for c in configs])
    for c, out in zip(configs, outs):
        data, _, log = out.partition("\n#LOG#\n")
        (calib / f"scored_{c.stem}.jsonl").write_text(data)
        (calib / f"log_{c.stem}.txt").write_text(log)
        print("scored", c.stem, "-", data.count('"failed"'), "rows failed")


@app.local_entrypoint()
def policies(apply: bool = False) -> None:
    """Preview (default) or sync whitecircle/policies.json. Reads WHITECIRCLE_* from the repo-root .env.

    The halo-grpo condition ends up selecting exactly this file's policies, so the file must list every set in use.
    """
    import os

    env = {}
    for line in (Path(__file__).resolve().parents[3] / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    key, env_id = env.get("WHITECIRCLE_API_KEY", ""), env.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    if not key or not env_id:
        raise SystemExit("Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID in the repo-root .env first")
    spec = (Path(__file__).resolve().parent / "whitecircle" / "policies.json").read_text()
    print(whitecircle_policies.remote(env_id, env.get("WHITECIRCLE_REGION") or "us", not apply, key, spec))


GRPO_DIR = Path(__file__).resolve().parent / "grpo"
JUDGE_SHARD_ROWS = 25  # rows per parallel judge job (each row holds 8 completions)
WC_SHARDS = 2  # parallel White Circle jobs, one request (2 events) in flight each: about 4 events/s, limit 10;
# 3 jobs x 2 in flight drew rejections that left most rows unscored


@app.function(image=image, timeout=8 * 3600)
def score_jobs(jobs: list) -> list:
    """Run score_offline jobs in parallel from inside Modal, so a sleeping laptop cannot cancel the queued ones."""
    return list(score_offline.starmap(jobs, return_exceptions=True))


@app.local_entrypoint()
def grpo_score(round: int, terms: str = "vsref,facts,wc") -> None:
    """Score grpo/r<round>/rows.jsonl with reward_<term>.yaml for each term; writes grpo/r<round>/scored_<term>.jsonl.

    Every shard saves its lines on the volume (/grpo/r<round>/<term>_<shard>.jsonl) as it goes, so a rerun resumes and
    a failed shard costs only itself; a rerun after everything is saved only collects the files. White Circle shards stay few and slow to respect its rate limit.
    """
    env = read_env()
    rdir = GRPO_DIR / f"r{round}"
    lines = (rdir / "rows.jsonl").read_text().splitlines(keepends=True)
    jobs, owners = [], []
    for term in terms.split(","):
        cfg = (GRPO_DIR / f"reward_{term}.yaml").read_text()
        judge = term != "wc"
        size = JUDGE_SHARD_ROWS if judge else -(-len(lines) // WC_SHARDS)
        for shard, first in enumerate(range(0, len(lines), size)):
            jobs.append((cfg, "".join(lines[first:first + size]), env["WHITECIRCLE_API_KEY"], 5 if judge else 1,
                         0.0 if judge else 0.5, {"OPENROUTER_API_KEY": env["OPENROUTER_API_KEY"]} if judge else None,
                         "answer" if judge else "", f"grpo/r{round}/{term}_{shard:02d}.jsonl"))
            owners.append(term)
    parts, logs, broken = {t: [] for t in terms.split(",")}, [], set()
    for term, out in zip(owners, score_jobs.remote(jobs)):
        if isinstance(out, BaseException):
            broken.add(term)
            logs.append(f"== {term} FAILED: {out!r}")
            continue
        data, _, log = out.partition("\n#LOG#\n")
        parts[term].append(data if data.endswith("\n") else data + "\n")
        logs.append(f"== {term}\n{log}")
    (rdir / "score_log.txt").write_text("\n".join(logs))
    for term, chunks in parts.items():
        if term in broken:
            print(f"{term}: a shard failed (see score_log.txt); rerun with --terms {term} to resume from the volume")
            continue
        text = "".join(chunks)
        (rdir / f"scored_{term}.jsonl").write_text(text)
        print(f"{term}: {text.count(chr(10))} rows, {text.count('\"failed\"')} failed")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def grpo_train(round: int, base: str, config_yaml: str) -> int:
    """Offline GRPO with a LoRA on /mnt/halo/data/grpo/r<round>.jsonl, starting from the merged model at base."""
    import os
    import subprocess
    import tempfile

    name = f"grpo-r{round}"
    for sub in ("checkpoints", f"tmp/{name}"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = tempfile.tempdir = f"/mnt/halo/tmp/{name}"
    cfg = Path(f"/mnt/halo/tmp/{name}/config.yaml")
    cfg.write_text(config_yaml.replace("{base}", base).replace("{round}", str(round)))
    os.chdir("/workspace")
    code = subprocess.run(["python", "scripts/training/grpo/offline.py", str(cfg)]).returncode
    volume.commit()
    return code


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def merge(adapter_dir: str, output_dir: str) -> int:
    """Fold a LoRA adapter into the base its adapter_config names, so a round trains and samples one standalone model."""
    import os
    import subprocess

    os.chdir("/workspace")
    code = subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter_dir,
                           "--output_dir", output_dir]).returncode
    volume.commit()
    return code


@app.local_entrypoint()
def grpo_round(round: int, base: str) -> None:
    """Train round <round> from the merged model at base; data/grpo/r<round>.jsonl must be on the volume."""
    code = grpo_train.remote(round, base, (GRPO_DIR / "offline.yaml").read_text())
    if code:
        raise SystemExit(f"grpo-r{round} exited with {code}")
    print(f"grpo-r{round} done: /mnt/halo/checkpoints/grpo-r{round}")


@app.local_entrypoint()
def merge_adapter(adapter_dir: str, output_dir: str) -> None:
    code = merge.remote(adapter_dir, output_dir)
    if code:
        raise SystemExit(f"merge exited with {code}")
    print(f"merged -> {output_dir}")


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    if rc != 0:  # whitehalo returns the trainer's exit code instead of raising
        raise SystemExit(f"Halo SFT failed with exit code {rc}")
    print("Halo SFT smoke test passed")
