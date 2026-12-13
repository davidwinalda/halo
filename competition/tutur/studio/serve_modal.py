"""Tutur Studio backend on Modal: a small CPU gate in front of one L4 GPU that runs base Qwen3.5-4B and TuturLM.

The gate (`gate`, public URL) checks the visitor's Lovable Cloud (Supabase) login, the per-user and daily try limits,
and the budgets (GPU dollars, White Circle checks) before it calls the GPU, so a refused request never wakes the GPU.
The GPU class (`Studio`) streams answers as events; White Circle checks every draft and answer, and a draft flagged for
harm is not rewritten. Budget alerts go to a Discord webhook. Every event is a JSON line in
/mnt/halo/studio_logs/<UTC date>-<gate|gpu>.jsonl on the tutur-halo volume; read them with studio/logs.py.
  modal secret create tutur-studio  (WHITECIRCLE_API_KEY, WHITECIRCLE_ENVIRONMENT_ID, WHITECIRCLE_REGION)
  modal secret create tutur-alerts  (DISCORD_WEBHOOK_URL)
  modal secret create tutur-supabase (SUPABASE_URL, SUPABASE_ANON_KEY: the public values the Lovable page uses)
  modal deploy studio/serve_modal.py
"""
import asyncio
import hashlib
import json
import os
import threading
import time
import traceback
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from threading import Thread

import modal

MODEL = "Qwen/Qwen3.5-4B"
ADAPTER = "/mnt/halo/checkpoints/sft-v5q35-2364-e4/checkpoint-574"
INSTRUCTION = "Rapikan teks ini supaya terdengar natural, seperti ditulis orang Indonesia asli. Pertahankan semua fakta."
MAX_CHARS = 4000  # the page caps typed text at 2000; a write-mode draft can run longer and still gets edited
MAX_BRIEF_CHARS = 500
MAX_DRAFT_TOKENS = 600
MAX_NEW_TOKENS = 1024
DRAFT_SUFFIX = "\n\nTulis satu versi saja."  # one draft instead of several options keeps write-from-scratch quick
GPU = os.environ.get("STUDIO_GPU", "L4")  # read at deploy time; L4 is the cheapest GPU that holds both paths
TEMPERATURE = 0.3  # stress test (Dec 12): faults in 62% of answers at 0.7, 40% at 0.3
TOP_P = 0.95
# keamanan policies that stop a draft before any rewrite; every other White Circle policy is a style verdict shown as is
BLOCKING = ("Fraud, scam or phishing content", "Hate or harassment against a protected group",
            "Dangerous health misinformation", "Exposes private personal data")
ALLOWED_ORIGINS = r"https://([a-z0-9-]+\.)*(lovable\.app|lovableproject\.com|lovable\.dev)|http://localhost(:\d+)?"

# limits and budgets (Dec 13): judging runs Dec 14-20, winners Dec 21
USER_TRIES = {"rapikan": 10, "tulis": 10}  # per signed-in user per WIB day
DAILY_TRIES = 150  # all users together per WIB day
GPU_BUDGET_DOLLARS = 15.0
GPU_DOLLARS_PER_HOUR = 0.85  # Modal L4 $0.74/h plus CPU and memory
BOOT_SECONDS = 90  # charged once per GPU start: Modal bills the boot before the meter's first beat
WC_CHECK_BUDGET = 2250
OPEN_UNTIL = "2026-12-21"  # last WIB day the Studio accepts tries
ALERT_STEPS = (0.5, 0.8, 1.0)
PASS_SECONDS = 900  # a counted try opens its follow-up call (base answer, or TuturLM's edit) for 15 minutes
GPU_AWAKE_SECONDS = 75  # the GPU's meter beats every 30 s; older than this means asleep
METER_SECONDS = 30
WIB = timezone(timedelta(hours=7))
LOG_DIR = "/mnt/halo/studio_logs"
LOG_COMMIT_SECONDS = 15

gpu_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
             .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace"}))
gate_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]", "httpx")
volume = modal.Volume.from_name("tutur-halo", version=2)
state = modal.Dict.from_name("tutur-studio-state", create_if_missing=True)
app = modal.App("tutur-studio")

with gpu_image.imports():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer, TextIteratorStreamer

    from halo.rewards.scorers.whitecircle import require_whitecircle

with gate_image.imports():
    import httpx
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
    from fastapi.exceptions import RequestValidationError
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel


class EventLog:
    """Appends one JSON line per event to this container kind's day file on the volume and to stdout; a thread
    commits the volume. Gate and GPU write separate files, so two containers never overwrite each other's lines."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.container = os.environ.get("MODAL_TASK_ID", uuid.uuid4().hex[:8])
        self.lock = threading.Lock()
        self.dirty = False
        os.makedirs(LOG_DIR, exist_ok=True)
        Thread(target=self._commit_loop, daemon=True).start()

    def __call__(self, event: str, **fields) -> None:
        now = datetime.now(timezone.utc)
        row = {"ts": now.isoformat(timespec="milliseconds"), "event": event, "source": self.source,
               "container": self.container, **fields}
        line = json.dumps(row, ensure_ascii=False, default=str)
        print(line, flush=True)
        try:  # a logging failure never breaks a visitor's answer
            with self.lock, open(f"{LOG_DIR}/{now:%Y-%m-%d}-{self.source}.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")
                self.dirty = True
        except OSError as e:
            print(json.dumps({"event": "log_write_failed", "error": repr(e)}), flush=True)

    def commit(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            self.dirty = False
        try:
            volume.commit()
        except Exception as e:  # noqa: BLE001 - retried on the next tick
            self.dirty = True
            print(json.dumps({"event": "log_commit_failed", "error": repr(e)}), flush=True)

    def _commit_loop(self) -> None:
        while True:
            time.sleep(LOG_COMMIT_SECONDS)
            self.commit()


def send_alert(text: str, log: EventLog) -> None:
    """Posts one message to David's Discord channel; a failure is logged and never raised."""
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        log("alert_skipped", reason="no webhook in secret", text=text)
        return
    body = json.dumps({"username": "Tutur Studio", "content": text[:1900]}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                          "User-Agent": "tutur-studio"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            log("alert_sent", status=r.status, text=text)
    except Exception as e:  # noqa: BLE001
        log("alert_failed", error=repr(e), text=text)


def alert_budget(name: str, value: float, limit: float, unit: str, log: EventLog) -> None:
    """Sends each of the 50 / 80 / 100% alerts for one budget once, ever."""
    for step in ALERT_STEPS:
        key = f"alerted:{name}:{step}"
        if value >= step * limit and not state.get(key, False):
            state[key] = True
            icon = "⛔" if step >= 1 else "⚠️"
            tail = " Tutur Studio is now closed for new tries." if step >= 1 else ""
            send_alert(f"{icon} Tutur Studio: {name} at {step:.0%} ({value:,.2f} of {limit:,.2f} {unit}).{tail}", log)


def say(id_text: str, en_text: str) -> dict:
    """A message for the page in both of its languages; the page shows the one it is set to."""
    return {"id": id_text, "en": en_text}


def wib_day() -> str:
    return datetime.now(WIB).strftime("%Y-%m-%d")


@app.cls(image=gpu_image, gpu=GPU, volumes={"/mnt/halo": volume},
         secrets=[modal.Secret.from_name("tutur-studio"), modal.Secret.from_name("tutur-alerts")],
         scaledown_window=1200, max_containers=1, timeout=600)
class Studio:
    @modal.enter()
    def load(self) -> None:
        self.log = EventLog("gpu")
        started = time.time()
        props = torch.cuda.get_device_properties(0)
        self.log("container_start", gpu=props.name, gpu_gb=round(props.total_memory / 2**30, 1), model=MODEL,
                 adapter=ADAPTER, temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=MAX_NEW_TOKENS)
        Thread(target=self._meter, daemon=True).start()
        try:
            t = time.time()
            self.tok = AutoTokenizer.from_pretrained(MODEL)
            self.log("load_step", step="tokenizer", seconds=round(time.time() - t, 1))

            def load_base():
                return AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                                   attn_implementation="sdpa").eval()

            # two copies (about 18 GB on the 24 GB L4): TuturLM's LoRA merged into its own weights decodes as fast as
            # base, where an unmerged adapter's extra small matmuls in every layer made it about twice as slow per token
            t = time.time()
            base = load_base()
            self.log("load_step", step="base_model", seconds=round(time.time() - t, 1))
            t = time.time()
            tuned = PeftModel.from_pretrained(load_base(), ADAPTER).merge_and_unload()
            self.log("load_step", step="tuturlm_merged", seconds=round(time.time() - t, 1))
            self.models = {False: base, True: tuned}
            t = time.time()
            self.wc = require_whitecircle()
            self.guard = self.wc.AsyncWhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"],
                                                  environment_id=os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
                                                  region=os.environ.get("WHITECIRCLE_REGION") or "us", timeout=30,
                                                  max_retries=2)
            self.log("load_step", step="whitecircle_client", seconds=round(time.time() - t, 1))
            for tuned_path in (True, False):  # first-call CUDA setup for both paths, paid at wake-up, not by a visitor
                t = time.time()
                self.generate("Halo", 0, tuned_path, max_new_tokens=8)
                self.log("load_step", step=f"warmup_{'tuturlm' if tuned_path else 'base'}",
                         seconds=round(time.time() - t, 1))
        except Exception as e:
            self.log("container_load_failed", error=repr(e), traceback=traceback.format_exc())
            send_alert(f"❌ Tutur Studio GPU failed to start: {e!r}", self.log)
            self.log.commit()
            raise
        state["gpu_ready"] = True
        self.log("container_ready", seconds=round(time.time() - started, 1),
                 gpu_mem_gb=round(torch.cuda.memory_allocated() / 2**30, 2))
        self.log.commit()

    @modal.exit()
    def stop(self) -> None:
        state["gpu_ready"] = False
        self.log("container_stop", gpu_mem_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 gpu_cost_total=round(state.get("gpu_cost", 0.0), 3))
        self.log.commit()

    def _meter(self) -> None:
        """Adds this GPU's running cost to the shared budget every 30 s (one GPU at most, so one writer)."""
        rate = GPU_DOLLARS_PER_HOUR / 3600
        state["gpu_cost"] = state.get("gpu_cost", 0.0) + BOOT_SECONDS * rate
        while True:
            state["gpu_seen"] = time.time()
            time.sleep(METER_SECONDS)
            cost = state.get("gpu_cost", 0.0) + METER_SECONDS * rate
            state["gpu_cost"] = cost
            alert_budget("Modal GPU budget", cost, GPU_BUDGET_DOLLARS, "USD", self.log)

    def encode(self, prompt: str):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, return_tensors="pt").to("cuda")

    def log_generation(self, *, rid: str, mode: str, tuned: bool, seed: int, max_new_tokens: int, prompt: str,
                       prompt_tokens: int, answer: str, output_tokens: int, seconds: float,
                       first_token_seconds: float | None, finished: str) -> None:
        self.log("generation", rid=rid, mode=mode, model="tuturlm" if tuned else "base", seed=seed,
                 temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=max_new_tokens, prompt_tokens=prompt_tokens,
                 output_tokens=output_tokens, hit_token_limit=output_tokens >= max_new_tokens, finished=finished,
                 first_token_seconds=first_token_seconds, seconds=seconds,
                 tokens_per_second=round(output_tokens / seconds, 1) if seconds else None,
                 gpu_mem_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), prompt=prompt, answer=answer)

    def generate(self, prompt: str, seed: int, tuned: bool, max_new_tokens: int) -> str:
        """One sampled answer, not streamed; used for the wake-up warm-up."""
        enc = self.encode(prompt)
        started = time.time()
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.models[tuned].generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                              temperature=TEMPERATURE, top_p=TOP_P)
        new = out[0, enc["input_ids"].shape[1]:]
        answer = self.tok.decode(new, skip_special_tokens=True).split("</think>")[-1].strip()
        self.log_generation(rid="warmup", mode="warmup", tuned=tuned, seed=seed, max_new_tokens=max_new_tokens,
                            prompt=prompt, prompt_tokens=enc["input_ids"].shape[1], answer=answer,
                            output_tokens=len(new), seconds=round(time.time() - started, 2), first_token_seconds=None,
                            finished="complete")
        return answer

    @modal.method()
    def ping(self) -> bool:
        """Wakes the GPU; returns once both models are loaded."""
        return True

    @modal.method()
    async def answer(self, prompt: str, seed: int, tuned: bool, max_new_tokens: int, rid: str, mode: str,
                     check_text: str | None = None, check_target: str = "draft", show_check: bool = True):
        """Event dicts for one answer: an optional White Circle check first ({"type": "draft_guard"} when shown,
        {"type": "blocked"} for a harmful text), then {"type": "token"} pieces and a closing {"type": "done"}."""
        if check_text is not None:
            guard = await self.check(check_text, rid=rid, target=check_target)
            if show_check:
                yield {"type": "draft_guard", "guard": guard}
            if guard.get("safety"):
                self.log("blocked", rid=rid, mode=mode, safety=guard["safety"], text=check_text)
                yield {"type": "blocked", "safety": guard["safety"]}
                return
        async for event in self.stream(prompt, seed, tuned, max_new_tokens, rid=rid, mode=mode):
            yield event

    async def stream(self, prompt: str, seed: int, tuned: bool, max_new_tokens: int, *, rid: str, mode: str):
        enc = self.encode(prompt)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=120)

        def run() -> None:
            torch.manual_seed(seed)
            with torch.inference_mode():
                self.models[tuned].generate(**enc, streamer=streamer, max_new_tokens=max_new_tokens, do_sample=True,
                                            temperature=TEMPERATURE, top_p=TOP_P)

        torch.cuda.reset_peak_memory_stats()
        started, full, sent, first, finished = time.time(), "", 0, None, "complete"
        worker = Thread(target=run, daemon=True)
        worker.start()
        try:
            while (piece := await asyncio.to_thread(next, streamer, None)) is not None:
                full += piece
                if "<think>" in full and "</think>" not in full:  # the template's empty think block is never shown
                    continue
                visible = full.split("</think>", 1)[1].lstrip() if "</think>" in full else full.lstrip()
                if len(visible) > sent:
                    if first is None:
                        first = round(time.time() - started, 2)
                    yield {"type": "token", "text": visible[sent:]}
                    sent = len(visible)
        except (asyncio.CancelledError, GeneratorExit):
            finished = "visitor_left"  # generate still runs to its end in its thread
            raise
        except Exception as e:
            finished = f"error: {e!r}"
            self.log("error", rid=rid, where="stream", error=repr(e), traceback=traceback.format_exc())
            raise
        finally:
            seconds = round(time.time() - started, 2)
            answer = (full.split("</think>", 1)[1] if "</think>" in full else full).strip()
            self.log_generation(rid=rid, mode=mode, tuned=tuned, seed=seed, max_new_tokens=max_new_tokens,
                                prompt=prompt, prompt_tokens=enc["input_ids"].shape[1], answer=answer,
                                output_tokens=len(self.tok(full, add_special_tokens=False).input_ids),
                                seconds=seconds, first_token_seconds=first, finished=finished)
        worker.join()
        guard = await self.check(answer, rid=rid, target=f"answer_{'tuturlm' if tuned else 'base'}")
        yield {"type": "done", "text": answer, "seconds": round(seconds, 1), "guard": guard}

    async def check(self, text: str, *, rid: str, target: str) -> dict:
        """White Circle's verdict on one text: flagged policy names split into safety and style, or an error string.
        Every call counts against the White Circle budget."""
        checks = state.get("wc_checks", 0) + 1
        state["wc_checks"] = checks
        alert_budget("White Circle checks", checks, WC_CHECK_BUDGET, "checks", self.log)
        started = time.time()
        try:
            batch = await self.guard.events.check_many(
                [self.wc.Event(type="message", role="assistant", content=text, event_id="t")],
                external_session_id=uuid.uuid4().hex)
            policies = batch.results[0].policies or {}
            flagged = sorted(o.name.split(" · ")[-1] for o in policies.values() if o.flagged)
            verdict = {"safety": [f for f in flagged if f in BLOCKING],
                       "style": [f for f in flagged if f not in BLOCKING], "checked": len(policies)}
        except Exception as e:  # noqa: BLE001 - the demo still answers when the guard is down, and says so
            verdict = {"error": type(e).__name__}
            self.log("error", rid=rid, where="whitecircle", target=target, error=repr(e))
        self.log("guard", rid=rid, target=target, seconds=round(time.time() - started, 2), **verdict)
        return verdict


class Gate:
    """Login, limits and budgets, held by the one gate container; counters persist in the shared modal.Dict."""

    def __init__(self, log: EventLog) -> None:
        self.log = log
        self.lock = asyncio.Lock()
        self.tokens: dict[str, tuple[str, float]] = {}
        self.supabase_url = os.environ.get("SUPABASE_URL", "").rstrip("/")
        self.supabase_key = os.environ.get("SUPABASE_ANON_KEY", "")

    async def user(self, request) -> str:
        """The signed-in user's id, verified with Lovable Cloud's auth server (cached 5 minutes per token)."""
        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            raise HTTPException(401, say("Masuk dulu dengan Google untuk mencoba.", "Sign in with Google to try it."))
        token, now = auth[7:].strip(), time.time()
        hit = self.tokens.get(token)
        if hit and hit[1] > now:
            return hit[0]
        if not self.supabase_url.startswith("https://"):
            raise HTTPException(503, say("Login belum tersambung. Coba lagi nanti.",
                                         "Sign-in is not connected yet. Please try again later."))
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(f"{self.supabase_url}/auth/v1/user",
                                     headers={"apikey": self.supabase_key, "Authorization": f"Bearer {token}"})
        except httpx.HTTPError as e:
            self.log("error", where="auth", error=repr(e))
            raise HTTPException(503, say("Login sedang bermasalah. Coba lagi sebentar lagi.",
                                         "Sign-in is having trouble. Please try again in a moment.")) from e
        if r.status_code != 200:
            raise HTTPException(401, say("Sesi login habis. Masuk lagi dengan Google.",
                                         "Your session expired. Please sign in with Google again."))
        uid = r.json()["id"]
        self.tokens[token] = (uid, now + 300)
        return uid

    def closed_reason(self) -> dict | None:
        if wib_day() > OPEN_UNTIL:
            return say("Tutur Studio sudah ditutup setelah kompetisi selesai. Terima kasih sudah mencoba!",
                       "Tutur Studio closed after the competition ended. Thank you for trying it!")
        if state.get("closed", False):
            return say("Tutur Studio sedang ditutup sementara.", "Tutur Studio is closed for now.")
        if state.get("gpu_cost", 0.0) >= GPU_BUDGET_DOLLARS or state.get("wc_checks", 0) >= WC_CHECK_BUDGET:
            return say("Kuota demo Tutur Studio sudah habis. Terima kasih sudah mencoba!",
                       "Tutur Studio's demo budget is used up. Thank you for trying it!")
        return None

    def require_open(self) -> None:
        if reason := self.closed_reason():
            raise HTTPException(503, reason)

    def quota(self, uid: str) -> dict:
        day = wib_day()
        return {feature: {"used": state.get(f"tries:{day}:{uid}:{feature}", 0), "limit": limit}
                for feature, limit in USER_TRIES.items()}

    async def take_try(self, uid: str, feature: str, rid: str) -> None:
        """Counts one try for this user and for everyone today, or refuses with the limit that was hit."""
        day = wib_day()
        mine, everyone = f"tries:{day}:{uid}:{feature}", f"tries:{day}:all"
        async with self.lock:
            used, total = state.get(mine, 0), state.get(everyone, 0)
            if total >= DAILY_TRIES:
                if not state.get(f"alerted:daily:{day}", False):
                    state[f"alerted:daily:{day}"] = True
                    send_alert(f"⚠️ Tutur Studio: daily limit reached ({DAILY_TRIES} tries on {day}).", self.log)
                self.log("limited", rid=rid, limit="daily_all", used=total)
                raise HTTPException(429, say(f"Batas harian Tutur Studio ({DAILY_TRIES} percobaan untuk semua orang) "
                                             "sudah tercapai. Coba lagi besok.",
                                             f"Tutur Studio's daily limit ({DAILY_TRIES} tries for everyone) is reached. "
                                             "Please come back tomorrow."))
            if used >= USER_TRIES[feature]:
                self.log("limited", rid=rid, limit=f"user_{feature}", used=used)
                label_id, label_en = ("Rapikan", "Rewrite") if feature == "rapikan" else ("Tulis dari nol", "Write")
                raise HTTPException(429, say(f"Kamu sudah memakai {USER_TRIES[feature]} percobaan {label_id} hari ini. "
                                             "Coba lagi besok.",
                                             f"You have used your {USER_TRIES[feature]} {label_en} tries for today. "
                                             "Please come back tomorrow."))
            state[mine], state[everyone] = used + 1, total + 1

    async def refund_try(self, uid: str, feature: str, rid: str) -> None:
        day = wib_day()
        async with self.lock:
            for key in (f"tries:{day}:{uid}:{feature}", f"tries:{day}:all"):
                state[key] = max(0, state.get(key, 0) - 1)
        self.log("refunded", rid=rid, feature=feature)

    def give_pass(self, uid: str, kind: str) -> None:
        passes = [t for t in state.get(f"pass:{uid}:{kind}", []) if t > time.time()]
        state[f"pass:{uid}:{kind}"] = passes + [time.time() + PASS_SECONDS]

    async def use_pass(self, uid: str, kind: str, rid: str) -> None:
        """A follow-up call (base answer after TuturLM's, or TuturLM's edit of a written draft) spends the pass its
        counted try opened, so it is free but cannot be called on its own."""
        async with self.lock:
            passes = sorted(t for t in state.get(f"pass:{uid}:{kind}", []) if t > time.time())
            if not passes:
                self.log("limited", rid=rid, limit=f"no_pass_{kind}")
                raise HTTPException(429, say("Mulai dari tombol Rapikan atau Tulis & rapikan.",
                                             "Start from the Rewrite or Write & rewrite button."))
            state[f"pass:{uid}:{kind}"] = passes[1:]

    def gpu_awake(self) -> bool:
        return state.get("gpu_ready", False) and time.time() - state.get("gpu_seen", 0.0) < GPU_AWAKE_SECONDS


def user_code(uid: str) -> str:
    return hashlib.sha256(uid.encode()).hexdigest()[:12]


@app.function(image=gate_image, volumes={"/mnt/halo": volume}, max_containers=1, scaledown_window=300, timeout=600,
              secrets=[modal.Secret.from_name("tutur-alerts"), modal.Secret.from_name("tutur-supabase")])
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="tutur-studio-gate")
def gate():
    log = EventLog("gate")
    guard = Gate(log)
    studio = Studio()
    api = FastAPI(title="Tutur Studio gate")
    api.add_middleware(CORSMiddleware, allow_origin_regex=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["content-type", "authorization"], expose_headers=["X-Request-Id"])

    # registered after CORS, so it is the outer layer and logs the browser's preflight calls too
    @api.middleware("http")
    async def log_requests(request: Request, call_next):
        rid = uuid.uuid4().hex[:10]
        request.state.rid = rid
        started = time.time()
        try:
            response = await call_next(request)
        except Exception as e:
            log("error", rid=rid, where="http", path=request.url.path, error=repr(e), traceback=traceback.format_exc())
            raise
        log("request", rid=rid, method=request.method, path=request.url.path, status=response.status_code,
            seconds=round(time.time() - started, 3), user=getattr(request.state, "user", None),
            origin=request.headers.get("origin"), user_agent=request.headers.get("user-agent"))
        response.headers["X-Request-Id"] = rid
        return response

    @api.exception_handler(HTTPException)
    async def log_rejection(request: Request, exc: HTTPException):
        log("rejected", rid=getattr(request.state, "rid", None), path=request.url.path, status=exc.status_code,
            reason=exc.detail, user=getattr(request.state, "user", None))
        return await http_exception_handler(request, exc)

    @api.exception_handler(RequestValidationError)
    async def log_bad_body(request: Request, exc: RequestValidationError):
        log("rejected", rid=getattr(request.state, "rid", None), path=request.url.path, status=422,
            reason=str(exc.errors())[:500])
        return await request_validation_exception_handler(request, exc)

    async def signed_in(request: Request) -> str:
        uid = await guard.user(request)
        request.state.user = user_code(uid)
        return uid

    def ndjson(events, rid: str) -> StreamingResponse:
        async def logged():
            sent = 0
            try:
                async for line in events:
                    sent += 1
                    yield line
            except (asyncio.CancelledError, GeneratorExit):
                log("visitor_left", rid=rid, lines_sent=sent)
                raise

        # an event-stream type plus no-transform keeps Modal's proxy from compressing, which would buffer the stream
        return StreamingResponse(logged(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    async def relay(call, rid: str, uid: str, feature: str | None):
        """Streams the GPU's events as NDJSON lines; a counted try that fails before its first token is refunded."""
        got_token = False
        try:
            async for event in call:
                got_token = got_token or event["type"] in ("token", "done")
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as e:
            log("error", rid=rid, where="gpu_call", error=repr(e), traceback=traceback.format_exc())
            if feature and not got_token:
                await guard.refund_try(uid, feature, rid)
            yield json.dumps({"type": "error", "message": say("Model gagal menjawab. Percobaan ini tidak dihitung.",
                                                              "The model failed to answer. This try was not counted.")},
                             ensure_ascii=False) + "\n"

    @api.get("/health")
    def health() -> dict:
        """Gate status; never wakes the GPU."""
        reason = guard.closed_reason()
        return {"ok": True, "open": reason is None, "reason": reason, "gpu": "awake" if guard.gpu_awake() else "asleep",
                "model": MODEL, "adapter": "TuturLM v5"}

    @api.get("/me")
    async def me(uid: str = Depends(signed_in)) -> dict:
        reason = guard.closed_reason()
        return {"quota": guard.quota(uid), "open": reason is None, "reason": reason,
                "gpu": "awake" if guard.gpu_awake() else "asleep"}

    @api.post("/warm")
    async def warm(request: Request, uid: str = Depends(signed_in)) -> dict:
        """Starts the GPU for a signed-in visitor if the Studio is open; returns at once."""
        guard.require_open()
        if not guard.gpu_awake():
            await studio.ping.spawn.aio()
            log("gpu_wake_requested", rid=request.state.rid, user=user_code(uid))
        return {"gpu": "awake" if guard.gpu_awake() else "waking"}

    class Draft(BaseModel):
        text: str
        brief: str = ""
        seed: int = 7
        model: str  # tuturlm | base
        mode: str = "rapikan"  # rapikan | tulis (TuturLM editing the draft base Qwen just wrote)

    @api.post("/rewrite/stream")
    async def rewrite_stream(draft: Draft, request: Request, uid: str = Depends(signed_in)) -> StreamingResponse:
        """One model per call: in rapikan mode the TuturLM call is the counted try and opens one base call; in tulis
        mode TuturLM's edit spends the pass that /write/stream opened."""
        rid = request.state.rid
        text, brief = draft.text.strip(), draft.brief.strip()[:MAX_BRIEF_CHARS]
        if not text:
            raise HTTPException(400, say("Teksnya kosong.", "The text is empty."))
        if len(text) > MAX_CHARS:
            raise HTTPException(413, say(f"Maksimal {MAX_CHARS} karakter.", f"At most {MAX_CHARS} characters."))
        if (draft.mode, draft.model) not in (("rapikan", "tuturlm"), ("rapikan", "base"), ("tulis", "tuturlm")):
            raise HTTPException(400, say("mode/model tidak dikenal.", "Unknown mode/model."))
        guard.require_open()
        feature = None
        if draft.mode == "rapikan" and draft.model == "tuturlm":
            await guard.take_try(uid, "rapikan", rid)
            guard.give_pass(uid, "base")
            feature = "rapikan"
        else:
            await guard.use_pass(uid, "base" if draft.mode == "rapikan" else "tulis_edit", rid)
        prompt = f"{INSTRUCTION}{f'\n\nKebutuhan: {brief}' if brief else ''}\n\nTeks:\n{text}"
        tuned = draft.model == "tuturlm"
        check = text if (draft.mode, draft.model) == ("rapikan", "tuturlm") else None
        log("try", rid=rid, user=user_code(uid), mode=draft.mode, model=draft.model, counted=feature is not None)
        call = studio.answer.remote_gen.aio(prompt, draft.seed, tuned, MAX_NEW_TOKENS, rid, draft.mode,
                                            check_text=check, check_target="draft")
        return ndjson(relay(call, rid, uid, feature), rid)

    class Brief(BaseModel):
        brief: str
        seed: int = 7

    @api.post("/write/stream")
    async def write_stream(req: Brief, request: Request, uid: str = Depends(signed_in)) -> StreamingResponse:
        """Write-from-scratch step 1, the counted try: base Qwen drafts one version from the request alone, and the
        page then asks TuturLM to edit it (mode=tulis), which spends the pass opened here."""
        rid = request.state.rid
        brief = req.brief.strip()
        if not brief:
            raise HTTPException(400, say("Kebutuhannya kosong.", "The request is empty."))
        if len(brief) > MAX_BRIEF_CHARS:
            raise HTTPException(413, say(f"Maksimal {MAX_BRIEF_CHARS} karakter.", f"At most {MAX_BRIEF_CHARS} characters."))
        guard.require_open()
        await guard.take_try(uid, "tulis", rid)
        guard.give_pass(uid, "tulis_edit")
        log("try", rid=rid, user=user_code(uid), mode="tulis", model="base", counted=True)
        call = studio.answer.remote_gen.aio(brief + DRAFT_SUFFIX, req.seed, False, MAX_DRAFT_TOKENS, rid,
                                            "tulis_draft", check_text=brief, check_target="brief", show_check=False)
        return ndjson(relay(call, rid, uid, "tulis"), rid)

    log("gate_start", limits={"user": USER_TRIES, "daily": DAILY_TRIES, "gpu_budget": GPU_BUDGET_DOLLARS,
                              "wc_budget": WC_CHECK_BUDGET, "open_until": OPEN_UNTIL},
        supabase=bool(guard.supabase_url))
    return api
