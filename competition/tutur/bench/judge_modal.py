"""Judge a bench run on Modal with the Baseten judges, so the laptop can sleep or go offline meanwhile.

  modal run bench/judge_modal.py::start --system S           # upload the run, hand the judging to Modal, return
  modal run bench/judge_modal.py::start --system S --limit 3 # small trial first
  modal run bench/judge_modal.py::start --system S --after <call id> --answers bench/x_off.jsonl  # queue behind a job
  modal run bench/judge_modal.py::fetch --system S           # copy scores.jsonl + hardfacts.jsonl back to bench/runs/S

The run folder lives on the tutur-halo volume (/judge/<S>) and is committed every minute, so a stopped job loses at most a
minute of verdicts and a rerun of start resumes from what was saved (same cache files as a local run).
"""
import json
import os
import sys
import threading
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = ["bench/score.py", "data/build.py", "experiments/r7_audit.py", "experiments/aiisme.py",
        "experiments/aitaste_phrases.json"]
RUN_FILES = ["prompts.jsonl", "outputs.jsonl"]  # inputs; scores.jsonl / hardfacts.jsonl are written on the volume
CACHES = ["scores.jsonl", "hardfacts.jsonl"]
REFERENCE = "base-strong"  # score.py's reference run: its answers are what ours are compared with

image = modal.Image.debian_slim(python_version="3.12").pip_install("certifi")
for f in CODE:
    image = image.add_local_file(ROOT / f, f"/code/{f}")
image = image.add_local_dir(HERE / "v0", "/code/bench/v0")
volume = modal.Volume.from_name("tutur-halo", version=2)
app = modal.App("tutur-judge")


def _take_answers(system: str, source: str) -> None:
    """Copy generated answers (/mnt/halo/<source>: id, answer, cut) into the run's outputs.jsonl; raise if incomplete or looping."""
    volume.reload()
    rows = [json.loads(line) for line in Path("/mnt/halo", source).read_text().splitlines()]
    run = Path("/mnt/halo/judge", system)
    wanted = len((run / "prompts.jsonl").read_text().splitlines())
    loops = sum(len(w) > 50 and len(set(w)) / len(w) < 0.3 for w in (r["answer"].split() for r in rows))
    if len(rows) != wanted or loops > 3:
        raise RuntimeError(f"{source}: {len(rows)} answers for {wanted} prompts, {loops} looping; not judged")
    (run / "outputs.jsonl").write_text("".join(json.dumps(
        {"id": r["id"], "answer": r["answer"], "finish_reason": "length" if r["cut"] else "stop"}, ensure_ascii=False) + "\n"
        for r in rows))
    volume.commit()
    print(f"answers {len(rows)}, looping {loops}")


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def judge(system: str, key: str, limit: int = 0, after: list | None = None, answers: str = "") -> dict:
    for call_id in after or []:  # one judging job at a time stays under Baseten's per-model rate limit
        try:
            modal.FunctionCall.from_id(call_id).get()
        except Exception as e:  # a failed predecessor still frees the rate limit; a missing answers file fails below
            print(f"waited on {call_id}: {e!r}")
    if answers:
        _take_answers(system, answers)
    os.environ["BASETEN_API_KEY"] = key
    runs = Path("/code/bench/runs")
    runs.mkdir(exist_ok=True)
    for name in (system, REFERENCE):  # score.py reads bench/runs/<name>; point those at the volume
        (runs / name).symlink_to(f"/mnt/halo/judge/{name}")
    stop = threading.Event()

    def save_every_minute():
        while not stop.wait(60):
            volume.commit()

    threading.Thread(target=save_every_minute, daemon=True).start()
    sys.path.insert(0, "/code/bench")
    import score as s
    try:
        s.score(system, limit or None)
        s.hardfacts(system, limit or None)
    finally:
        stop.set()
        volume.commit()
    return s.summarize(system)


def _key() -> str:
    for line in (ROOT.parents[1] / ".env").read_text().splitlines():  # same .env as r7_audit.load_env
        if line.strip().startswith("BASETEN_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("BASETEN_API_KEY missing from .env")


@app.local_entrypoint()
def start(system: str, limit: int = 0, wait: bool = False, after: str = "", answers: str = "") -> None:
    try:
        on_volume = {Path(e.path).name for e in volume.listdir(f"/judge/{system}")}
    except (FileNotFoundError, modal.exception.NotFoundError):  # a run judged for the first time
        on_volume = set()
    # verdicts already paid for locally seed the cloud cache, but never overwrite the cloud's own (it may hold more)
    seeds = [f for f in CACHES if f not in on_volume and (HERE / "runs" / system / f).exists()]
    with volume.batch_upload(force=True) as up:
        for name in (system, REFERENCE):
            for f in RUN_FILES + (seeds if name == system else []):
                p = HERE / "runs" / name / f
                if p.exists():
                    up.put_file(p, f"/judge/{name}/{f}")
    print("seeded from local:", seeds or "nothing")
    if wait:
        print(judge.remote(system, _key(), limit, after.split(",") if after else None, answers))
    else:
        call = judge.spawn(system, _key(), limit, after.split(",") if after else None, answers)
        print("spawned", call.object_id)


@app.local_entrypoint()
def fetch(system: str) -> None:
    for f in CACHES:
        data = b"".join(volume.read_file(f"/judge/{system}/{f}"))
        (HERE / "runs" / system / f).write_bytes(data)
        print(f, data.count(b"\n"), "rows")
