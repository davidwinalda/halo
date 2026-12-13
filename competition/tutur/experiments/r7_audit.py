"""R7 "Rasa AI audit": which AI habits survive a good prompt, and which habits haven't we named yet?

Steps (from tutur/experiments/):
  ../.venv/bin/python r7_audit.py briefs    → r7/briefs.json      100 briefs: 10 content types × 10 industries
  ../.venv/bin/python r7_audit.py drafts    → r7/drafts.jsonl     each brief answered by 8 generators
  ../.venv/bin/modal run r7_qwen_modal.py   → r7/edits.jsonl      base Qwen3-4B edits each draft: simple + strong prompt
  ../.venv/bin/python r7_audit.py tag       → r7/tags.jsonl       habit tags with verbatim evidence (+ open NEW habits)
  ../.venv/bin/python r7_audit.py report    → r7/report.md
"""

import json
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi

HERE = Path(__file__).resolve().parent
OUT = HERE / "r7"


USAGE: dict = {}  # model -> [prompt tokens, completion tokens], for cost reports


class FatalAPIError(RuntimeError):
    """A refusal no retry can fix: no credit, bad key or no access."""


CTX = ssl.create_default_context(cafile=certifi.where())
ENDPOINTS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1/chat/completions", "BASETEN_API_KEY"),  # Model APIs
    "hf": ("https://router.huggingface.co/v1/chat/completions", "HF_TOKEN"),
}

CONTENT_TYPES = {
    "caption": "caption Instagram/TikTok",
    "social_post": "postingan atau thread (Threads, X, LinkedIn)",
    "ad_copy": "copy iklan, tagline, atau headline promo",
    "product_desc": "deskripsi produk e-commerce",
    "broadcast": "pesan promo broadcast (WhatsApp atau email blast)",
    "dialog": "dialog, adegan microdrama, atau naskah film pendek",
    "narration": "naskah narasi video (YouTube, TikTok, atau iklan)",
    "editorial": "tulisan editorial (judul + lead berita, feature, atau siaran pers)",
    "professional": "email profesional atau balasan customer service",
    "casual": "komentar santai di forum/medsos atau pesan chat ke teman/grup",
}
INDUSTRIES = ["F&B", "fashion & kecantikan", "e-commerce & ritel", "teknologi & fintech", "travel & hospitality",
              "kesehatan & wellness", "pendidikan", "media & hiburan", "perbankan & keuangan", "layanan publik / pemerintah"]
GENERATORS = {  # what Indonesian users actually reach for: big chat models, open models, small cheap ones
    "kimi-k3": ("nebius", "moonshotai/Kimi-K3"),
    "deepseek-v4.1-flash": ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    "glm-5.3": ("nebius", "zai-org/GLM-5.3"),
    "qwen3.8-27b": ("nebius", "Qwen/Qwen3.8-27B"),
    "gpt-oss-120b": ("openrouter", "openai/gpt-oss-120b"),
    "gpt-5.4-mini": ("openrouter", "openai/gpt-5.4-mini"),
    "gemini-3.8-flash": ("openrouter", "google/gemini-3.8-flash"),
    "mistral-medium-3.5": ("openrouter", "mistralai/mistral-medium-3-5"),
}
TAGGER = ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017")  # tags everything
SECOND_TAGGER = ("nebius", "moonshotai/Kimi-K3")             # tags a sample, for agreement
SECOND_SAMPLE = 300

BRIEF_PROMPT = """Buat 10 permintaan (brief) realistis yang diketik orang Indonesia ke chatbot AI (ChatGPT, Gemini, dll.)
untuk membuat: {ctype}.
Satu brief untuk tiap industri, berurutan: {industries}.

Syarat:
- Tulis seperti orang sungguhan mengetik: variasikan gaya (ada yang singkat dan santai, ada yang rapi dan detail).
- Sertakan fakta konkret yang harus dipertahankan: nama brand/orang/tempat (fiktif), harga, tanggal, angka, CTA.
- Sebut platform/tujuan dan nada yang diminta. Register campur: sekitar 4 santai, 3 netral, 3 formal.
- Jangan minta AI "terdengar natural" atau "tidak kaku"; tulis permintaan biasa saja.

Keluarkan JSON saja:
{{"briefs": [{{"industry": "...", "register": "formal|neutral|casual", "brief": "...", "facts": ["fakta penting", "..."]}}]}}"""

SIMPLE_EDIT = (  # same as E0-P (R1/R5)
    "Kamu adalah editor konten berbahasa Indonesia. Tulis ulang draf di bawah supaya terdengar natural, "
    "seperti ditulis orang Indonesia asli untuk kebutuhan tersebut. Pertahankan makna, fakta, nama, angka, dan "
    "ajakan (CTA) yang ada. Jangan menambah fakta baru. Jangan beri pembuka, penjelasan, pilihan versi, atau format "
    "markdown. Keluarkan hanya satu teks hasil akhir.\n\nKebutuhan awal: {brief}\n\nDraf:\n{draft}"
)
STRONG_EDIT = (  # E0-P+: the style guide rules + real examples of the same kind of text
    "Kamu adalah editor senior konten berbahasa Indonesia. Tulis ulang draf di bawah supaya terdengar ditulis "
    "orang Indonesia asli yang jago menulis untuk kebutuhan tersebut.\n\nAturan:\n"
    "1. Satu jawaban saja. Tanpa pembuka, pilihan versi, penjelasan, atau tawaran di akhir.\n"
    "2. Konten pendek tetap pendek. Jangan memanjangkan.\n"
    "3. Untuk medsos dan chat: teks polos, tanpa tebal/judul/daftar bernomor; emoji maksimal 1–2 bila cocok; "
    "hashtag hanya jika ada di draf/kebutuhan.\n"
    "4. Detail konkret lebih baik daripada kata sifat umum. Hindari klise brosur (\"nikmati sensasi\", "
    "\"tak terlupakan\", \"kualitas terbaik\", \"dengan bangga\").\n"
    "5. Tunjukkan, jangan menjelaskan. Di dialog, emosi muncul lewat ucapan dan tindakan; jangan ada nasihat penutup.\n"
    "6. Tulis bahasa Indonesia, bukan terjemahan bahasa Inggris (hindari \"fokus pada\", \"memainkan peran penting\", "
    "\"tidak hanya… tetapi juga\" bila tidak formal).\n"
    "7. Pakai register yang diminta secara konsisten; jangan memaksakan slang atau \"Anda\" di konten santai.\n"
    "8. Pertahankan semua fakta, nama, angka, harga, dan CTA. Jangan menambah apa pun.\n"
    "9. Kalau draf sudah natural, ubah sesedikit mungkin.\n\n"
    "Contoh tulisan asli orang Indonesia untuk jenis konten serupa (gaya saja, jangan disalin):\n{examples}\n\n"
    "Kebutuhan awal: {brief}\n\nDraf:\n{draft}\n\nKeluarkan hanya teks hasil akhir."
)
KIND_MAP = {"caption": ["caption"], "social_post": ["caption", "tweet", "reply", "essay"], "ad_copy": ["tagline", "ad_script"],
            "product_desc": ["product_description"], "broadcast": ["promo_message"], "dialog": ["dialog"],
            "narration": ["ad_script", "story"], "editorial": ["news_lead", "headline", "press_release"],
            "professional": ["email", "press_release", "reply"], "casual": ["reply", "tweet", "caption"]}

HABITS = {
    "T1": "Bingkai asisten: pembuka/penutup ala chatbot (\"Tentu!\", \"Berikut…\", \"Semoga membantu\")",
    "T2": "Menu/versi: memberi beberapa opsi atau versi, bukan satu jawaban",
    "T3": "Format berlebihan: tebal, judul, daftar bernomor, tembok emoji/hashtag yang tak cocok dengan platform",
    "T4": "Klise brosur/pemasaran (\"nikmati sensasi\", \"tak terlupakan\", \"kualitas terbaik\", \"dengan bangga\")",
    "T5": "Menjelaskan berlebihan: mengulang brief, menjelaskan emosi alih-alih menunjukkan, nasihat/moral penutup",
    "T6": "Ritme terjemahan: struktur atau ungkapan yang terasa diterjemahkan dari bahasa Inggris",
    "T7": "Register tidak pas: \"Anda\" di konten santai, slang dipaksakan, campur aku/saya/gue, terlalu kaku/terlalu akrab",
    "T8": "Kolokasi aneh atau kata karangan: gabungan kata yang tidak dipakai penutur asli",
    "T9": "Kepanjangan: jauh lebih panjang dari yang wajar untuk jenis konten ini",
    "T10": "Kesalahan makna: salah tangkap maksud/budaya, menambah fakta, harga, atau klaim yang tidak ada di brief",
}
TAG_PROMPT = """Kamu editor bahasa Indonesia penutur asli yang sangat teliti. Tugasmu: menandai setiap bagian teks yang
membuatnya terasa TIDAK ditulis orang Indonesia asli yang jago menulis.

Kategori yang sudah diketahui:
{habits}

PENTING: kami juga mencari masalah yang BELUM ada di daftar. Jika ada bagian yang terasa tidak natural, tidak
seperti penutur asli, atau "rasa AI" tapi tidak cocok dengan kategori mana pun, tandai dengan kode "NEW" dan beri
nama masalah yang singkat dan spesifik (contoh gaya penamaan: "rima dipaksakan", "metafora berlapis").

Kebutuhan (brief): {brief}
Jenis konten: {ctype}

Teks:
<<<
{text}
>>>

Untuk setiap temuan, kutip kata-kata PERSIS dari teks (maksimal 15 kata). Jika teks sudah natural, kembalikan
daftar kosong. Keluarkan JSON saja:
{{"issues": [{{"code": "T1..T10 atau NEW", "quote": "kutipan persis", "new_name": "hanya untuk NEW", "why": "alasan singkat"}}],
"overall_native": 1-5}}"""


def load_env() -> None:
    """Read the repo-root .env if there is one; keys already in the environment win, so a rerun needs no file."""
    path = HERE.parents[2] / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# Baseten Model APIs on an unverified account allow 15 requests per minute per model; stay under it
PACE_SECONDS = {"baseten": 60 / 12}
_pace_lock = threading.Lock()
_next_slot: dict = {}


def _wait_turn(provider: str, model: str) -> None:
    """Space request starts per (provider, model) so a paced provider never sees a burst."""
    gap = PACE_SECONDS.get(provider)
    if not gap:
        return
    with _pace_lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get((provider, model), now))
        _next_slot[(provider, model)] = slot + gap
    time.sleep(max(0.0, slot - now))


def call(provider: str, model: str, content: str, temperature: float = 0.7, max_tokens: int = 6000,
         json_mode: bool = False, retries: int = 2, thinking: bool = True, effort: str | None = None) -> str | None:
    url, key_name = ENDPOINTS[provider]
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if effort:  # caps reasoning where a provider would otherwise think past max_tokens
        body["reasoning_effort"] = effort
    if not thinking:  # without this DeepSeek can spend the whole token budget reasoning and never answer
        body["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
        if provider in ("hf", "openrouter", "baseten"):  # most hosted providers ignore the template switch and need this instead
            body["reasoning_effort"] = "low" if "gpt-oss" in model else "none"  # gpt-oss refuses "none" (HTTP 400)
    for attempt in range(retries + 1):
        _wait_turn(provider, model)
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {os.environ[key_name]}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300, context=CTX) as r:
                resp = json.load(r)
            u = resp.get("usage") or {}
            tot = USAGE.setdefault(model, [0, 0])
            tot[0] += u.get("prompt_tokens", 0)
            tot[1] += u.get("completion_tokens", 0)
            text = (resp["choices"][0]["message"].get("content") or "").strip()
            if text:
                return text
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403):
                raise FatalAPIError(f"{provider} {model}: HTTP {e.code} {e.reason}") from e
            if e.code == 429 and attempt < retries:  # rate limited: wait, then retry (2, 4, 8 s, with jitter)
                time.sleep(2 ** (attempt + 1) + random.random())
                continue
            if attempt == retries:
                print(f"  ! {model}: {type(e).__name__} {str(e)[:100]}", flush=True)
        except Exception as e:  # network/overload: retry, then give up and report
            if attempt == retries:
                print(f"  ! {model}: {type(e).__name__} {str(e)[:100]}", flush=True)
    return None


def parse_json(text: str | None) -> dict | None:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def briefs() -> None:
    OUT.mkdir(exist_ok=True)
    def one(ctype: str) -> list[dict]:
        for _ in range(3):
            d = parse_json(call("nebius", "moonshotai/Kimi-K3", BRIEF_PROMPT.format(
                ctype=CONTENT_TYPES[ctype], industries="; ".join(INDUSTRIES)), temperature=0.9, json_mode=True))
            if d and len(d.get("briefs", [])) >= 10:
                return [{"id": f"{ctype}-{i}", "ctype": ctype, **b} for i, b in enumerate(d["briefs"][:10])]
        print(f"  ! briefs failed for {ctype}")
        return []
    with ThreadPoolExecutor(10) as pool:
        rows = [b for batch in pool.map(one, CONTENT_TYPES) for b in batch]
    (OUT / "briefs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"{len(rows)} briefs → r7/briefs.json  registers={Counter(b.get('register') for b in rows)}")


def drafts() -> None:
    items = json.loads((OUT / "briefs.json").read_text())
    jobs = [(b, g) for b in items for g in GENERATORS]
    def one(job):
        b, g = job
        prov, model = GENERATORS[g]
        return {"id": f"{b['id']}|{g}", "brief_id": b["id"], "ctype": b["ctype"], "industry": b["industry"],
                "register": b.get("register"), "brief": b["brief"], "facts": b.get("facts", []), "generator": g,
                "draft": call(prov, model, b["brief"], temperature=0.7, max_tokens=6000)}
    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(one, jobs))
    ok = [r for r in rows if r["draft"]]
    (OUT / "drafts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ok))
    print(f"{len(ok)}/{len(rows)} drafts → r7/drafts.jsonl  missing={Counter(r['generator'] for r in rows if not r['draft'])}")


def edit_prompts() -> list[dict]:
    """Prompts for the Modal step: simple and strong edit for each draft (strong includes real examples)."""
    rng = random.Random(7)
    corpus = defaultdict(list)
    for f in ["style-corpus/examples.jsonl", "style-corpus/examples2.jsonl"]:
        for line in (HERE / f).read_text().splitlines():
            e = json.loads(line)
            if 5 <= len(e["text"].split()) <= 120:
                corpus[e.get("kind")].append(e["text"])
    out = []
    for line in (OUT / "drafts.jsonl").read_text().splitlines():
        d = json.loads(line)
        pool = [t for k in KIND_MAP[d["ctype"]] for t in corpus[k]]
        examples = "\n".join(f"- {t.strip()}" for t in rng.sample(pool, min(4, len(pool))))
        out.append({"id": d["id"], "variant": "simple", "prompt": SIMPLE_EDIT.format(brief=d["brief"], draft=d["draft"])})
        out.append({"id": d["id"], "variant": "strong",
                    "prompt": STRONG_EDIT.format(examples=examples, brief=d["brief"], draft=d["draft"])})
    return out


def tag() -> None:
    drafts_ = {json.loads(l)["id"]: json.loads(l) for l in (OUT / "drafts.jsonl").read_text().splitlines()}
    texts = [{"id": i, "stage": "raw", "text": d["draft"]} for i, d in drafts_.items()]
    for line in (OUT / "edits.jsonl").read_text().splitlines():
        e = json.loads(line)
        texts.append({"id": e["id"], "stage": e["variant"], "text": e["answer"]})
    habits = "\n".join(f"{k}: {v}" for k, v in HABITS.items())
    rng = random.Random(11)
    second = set(rng.sample(range(len(texts)), min(SECOND_SAMPLE, len(texts))))
    jobs = [(t, "primary", TAGGER) for t in texts] + [(texts[i], "second", SECOND_TAGGER) for i in second]
    def one(job):
        t, role, (prov, model) = job
        d = drafts_[t["id"]]
        res = parse_json(call(prov, model, TAG_PROMPT.format(habits=habits, brief=d["brief"],
                              ctype=CONTENT_TYPES[d["ctype"]], text=t["text"]), temperature=0, max_tokens=3000,
                              json_mode=True, thinking=False))
        issues = [i for i in (res or {}).get("issues", []) if isinstance(i, dict)]
        norm = lambda s: re.sub(r"\s+", " ", s or "").strip().lower()
        kept = [i for i in issues if norm(i.get("quote")) and norm(i.get("quote"))[:60] in norm(t["text"])]
        return {**t, "tagger": role, "ok": res is not None, "issues": kept, "dropped": len(issues) - len(kept),
                "overall_native": (res or {}).get("overall_native")}
    # Save each result as it lands, and skip work already done, so a crash or restart loses nothing
    path = OUT / "tags.jsonl"
    done = set()
    if path.exists():
        done = {(r["id"], r["stage"], r["tagger"]) for r in map(json.loads, path.read_text().splitlines()) if r["ok"]}
    jobs = [j for j in jobs if (j[0]["id"], j[0]["stage"], j[1]) not in done]
    print(f"{len(done)} already tagged, {len(jobs)} to go", flush=True)
    with ThreadPoolExecutor(16) as pool, path.open("a") as f:
        for n, row in enumerate(pool.map(one, jobs), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    print(f"{len(rows)} tagged ({sum(not r['ok'] for r in rows)} failed); "
          f"quotes dropped as not verbatim: {sum(r['dropped'] for r in rows)}")


def report() -> None:
    drafts_ = {json.loads(l)["id"]: json.loads(l) for l in (OUT / "drafts.jsonl").read_text().splitlines()}
    rows = [json.loads(l) for l in (OUT / "tags.jsonl").read_text().splitlines()]
    prim = [r for r in rows if r["tagger"] == "primary" and r["ok"]]
    codes = list(HABITS) + ["NEW"]
    stages = ["raw", "simple", "strong"]
    has = lambda r, c: any(i.get("code") == c for i in r["issues"])
    lines = ["# R7 Rasa AI audit\n", f"Texts tagged: {len(prim)} (primary tagger)\n",
             "## Share of texts with each habit\n", "| Habit | " + " | ".join(stages) + " |", "|---|---|---|---|"]
    for c in codes:
        cells = []
        for s in stages:
            rs = [r for r in prim if r["stage"] == s]
            cells.append(f"{100 * sum(has(r, c) for r in rs) / max(1, len(rs)):.0f}%")
        lines.append(f"| {c} {HABITS.get(c, 'not yet named')[:60]} | " + " | ".join(cells) + " |")
    for s in stages:
        rs = [r for r in prim if r["stage"] == s]
        sc = [r["overall_native"] for r in rs if isinstance(r["overall_native"], (int, float))]
        lines.append(f"\nMean native score ({s}): {sum(sc) / max(1, len(sc)):.2f} / 5")
    for dim in ["ctype", "industry", "generator"]:
        lines += [f"\n## Strong-prompt edits: habits left, by {dim}\n", "| " + dim + " | texts | top habits left |", "|---|---|---|"]
        groups = defaultdict(list)
        for r in prim:
            if r["stage"] == "strong":
                groups[drafts_[r["id"]][dim]].append(r)
        for g, rs in sorted(groups.items()):
            cnt = Counter(c for r in rs for c in {i.get("code") for i in r["issues"]})
            lines.append(f"| {g} | {len(rs)} | " + ", ".join(f"{c} {100 * n / len(rs):.0f}%" for c, n in cnt.most_common(4)) + " |")
    # agreement on the double-tagged sample: does the second tagger also see the habit?
    sec = {(r["id"], r["stage"]): r for r in rows if r["tagger"] == "second" and r["ok"]}
    lines += ["\n## Tagger agreement (same text, both taggers)\n", "| Habit | both | only primary | only second |", "|---|---|---|---|"]
    for c in codes:
        b = p = s2 = 0
        for r in prim:
            o = sec.get((r["id"], r["stage"]))
            if not o:
                continue
            x, y = has(r, c), has(o, c)
            b += x and y; p += x and not y; s2 += y and not x
        lines.append(f"| {c} | {b} | {p} | {s2} |")
    new = [(r["stage"], i) for r in rows if r["ok"] for i in r["issues"] if i.get("code") == "NEW"]
    (OUT / "new_habits.json").write_text(json.dumps(
        [{"stage": s, "name": i.get("new_name"), "quote": i.get("quote"), "why": i.get("why")} for s, i in new],
        ensure_ascii=False, indent=1))
    lines.append(f"\n## NEW habits: {len(new)} flags → r7/new_habits.json (clustered separately)")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    load_env()
    {"briefs": briefs, "drafts": drafts, "tag": tag, "report": report}[sys.argv[1]]()
