"""TuturData v0 builder: SFT pairs (stiff AI draft -> natural Indonesian) for TuturLM.

Sources: B = real AI drafts rewritten by GLM-5.3 / Kimi-K3 (answer keys), A = good human Indonesian (r/indonesia
CC-BY-4.0, Tokopedia reviews Apache-2.0) paired with an AI draft written from a brief holding all its facts,
D = identity pairs (good text stays unchanged). C (gold, reviewed by David) is added later.
Every kept pair passes: a 3-judge jury (unanimous), a fact gate, an AI-phrase filter and decontamination
against TuturBench v0. Each stage caches to data/work/*.jsonl and resumes where it stopped.

Usage (from competition/tutur/): python data/build.py <stage>
  briefs     new training briefs (Kimi-K3), weighted to the hard content types, type-checked, decontaminated
             (--version v2: a second set of ~600, for TuturData v2 = v1 + these)
  drafts     each new brief answered by 3 generator families that training uses
  calibrate  jury check on good human text vs. strong-prompt Qwen edits (sanity check of the jury)
  write      answer keys for every draft (R7 + new), alternating GLM-5.3 and Kimi-K3
  check      jury + fact gate + AI-phrase filter + decontamination on every answer key
  human      source A: rate human texts, reconstruct briefs, write drafts, fact gate
  assemble   build data/v0/train.jsonl, dev.jsonl and stats
"""

import hashlib
import itertools
import json
import random
import re
import sys
import threading
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "experiments"))
import r7_audit as a  # noqa: E402
from aiisme import score as aiisme  # noqa: E402

WORK = HERE / "work"
# Each version keeps its own answer keys, checks and output folder; drafts and human pairs are shared
VERSIONS = {"v0": {"style": "v0", "hard_facts": False, "suffix": ""},
            "v1": {"style": "bold", "hard_facts": True, "suffix": "_v1"},
            # v2 = v1 + new briefs; it shares v1's key and check caches, so only the new drafts are written and checked
            "v2": {"style": "bold", "hard_facts": True, "suffix": "_v1"}}
version = "v0"
BENCH = ROOT / "bench" / "v0"
FAMILIAR = ["kimi-k3", "deepseek-v4.1-flash", "glm-5.3", "qwen3.8-27b", "gpt-oss-120b", "gpt-5.4-mini", "gemini-3.8-flash"]
# Every model runs on OpenRouter since 2026-12-07 (HF credits spent, Nebius out of credit); same models as before
WRITERS = {"glm-5.3": ("baseten", "zai-org/GLM-5.3"), "kimi-k3": ("baseten", "moonshotai/Kimi-K3")}
KEY_WRITERS = ("glm-5.3",)  # writers for keys not yet cached; Kimi's earlier keys stay in the cache
JURY = {"deepseek-v4.1-flash": ("openrouter", "deepseek/deepseek-v4.1-flash-1017"),
        "qwen3.8-27b": ("openrouter", "qwen/qwen3.8-27b"),
        "gpt-oss-120b": ("openrouter", "openai/gpt-oss-120b")}
FACT_CHECKER = ("baseten", "deepseek-ai/DeepSeek-V4.1-Flash-1017")  # same model as on the HF router and OpenRouter
RATER = ("openrouter", "moonshotai/kimi-k3")
# Baseten Model APIs (paced, see r7_audit.PACE_SECONDS) for the models it hosts; Qwen stays on OpenRouter
GENERATORS = {**a.GENERATORS, "kimi-k3": ("baseten", "moonshotai/Kimi-K3"),
              "deepseek-v4.1-flash": ("baseten", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
              "glm-5.3": ("baseten", "zai-org/GLM-5.3"), "gpt-oss-120b": ("baseten", "openai/gpt-oss-120b"),
              "qwen3.8-27b": ("openrouter", "qwen/qwen3.8-27b")}
# v2 drafts skip these: on OpenRouter their long reasoning cost ~$0.02 a draft, and v1 already has their style
V2_SKIP_GENERATORS = {"gemini-3.8-flash", "gpt-5.4-mini"}
NEW_BRIEFS = {"dialog": 70, "narration": 70, "professional": 70, "social_post": 60, "editorial": 50,
              "broadcast": 40, "ad_copy": 40, "product_desc": 40, "caption": 30, "casual": 30}
# v2 leans on the content types where students sounded least human on TuturBench (ad copy, editorial, product)
NEW_BRIEFS_V2 = {"ad_copy": 90, "editorial": 90, "product_desc": 80, "professional": 70, "narration": 60,
                 "dialog": 60, "social_post": 50, "broadcast": 40, "caption": 30, "casual": 30}
DRAFTS_PER_BRIEF = 3
THREADS = 16
FAIL_STREAK = 30  # this many failed items in a row means the API is down, not one bad item

JURY_PROMPT = """Kamu editor senior bahasa Indonesia, penutur asli. Teks di bawah adalah hasil akhir untuk kebutuhan ini.

Kebutuhan: {brief}
Jenis konten: {ctype}

Teks:
<<<
{text}
>>>

Apakah teks ini layak terbit apa adanya, terdengar ditulis orang Indonesia asli yang jago menulis untuk kebutuhan itu?
Nilai "tidak" HANYA jika ada masalah yang jelas: pembuka/penutup ala chatbot, pilihan versi, format yang tidak cocok
dengan platform, klise brosur, menjelaskan berlebihan atau nasihat penutup, frasa terjemahan bahasa Inggris yang kaku,
register yang tidak cocok dengan kebutuhan, gabungan kata aneh, atau isi yang tidak masuk akal.
Bahasa santai, singkatan, partikel (sih, dong, kok), dan kata Inggris yang lazim dipakai orang Indonesia itu wajar.
Keluarkan JSON saja: {{"verdict": "layak" atau "tidak", "masalah": "kutipan singkat bila tidak"}}"""

FACT_PROMPT = """Bandingkan TEKS HASIL dengan SUMBER (kebutuhan + draf). Fakta = nama, merek, produk, angka, harga,
tanggal, waktu, tempat, persentase, syarat, janji/klaim, kontak, dan ajakan (CTA).

SUMBER
Kebutuhan: {brief}
Draf:
<<<
{draft}
>>>

TEKS HASIL:
<<<
{target}
>>>

Keluarkan JSON saja:
{{"added": ["fakta di TEKS HASIL yang tidak ada di SUMBER"],
"changed": ["fakta yang nilainya berubah, mis. harga atau tanggal berbeda"],
"missing": ["fakta penting dari kebutuhan yang hilang dari TEKS HASIL"]}}"""

HARD_FACT_PROMPT = """Bandingkan TEKS HASIL dengan SUMBER (kebutuhan + draf). Hitung HANYA fakta keras: nama orang, merek,
toko, produk, fitur, program, instansi, akun (@...), link, kode promo, angka, harga, diskon, persentase, tanggal, jam,
durasi, tempat/alamat, kontak, syarat/ketentuan (mis. "minimal belanja 200rb"), dan sumber data atau kutipan.

BUKAN fakta keras, jangan dihitung: nada, gaya, target audiens, suasana, emosi, deskripsi umum, salam, pengantar,
penutup, tagar kampanye kecuali diminta di kebutuhan, catatan produksi (durasi iklan, jumlah kata, teks on-screen,
preheader), penekanan, dan kalimat ajakan yang diringkas. Singkatan atau penulisan lain yang merujuk hal yang sama
(Jakarta Selatan = Jaksel, kapitalisasi berbeda) tidak dihitung berubah atau hilang.

SUMBER
Kebutuhan: {brief}
Draf:
<<<
{draft}
>>>

TEKS HASIL:
<<<
{target}
>>>

Keluarkan JSON saja:
{{"added": ["fakta keras di TEKS HASIL yang tidak ada di SUMBER"],
"changed": ["fakta keras yang nilainya berubah, mis. harga atau tanggal berbeda"],
"missing": ["fakta keras dari SUMBER yang hilang dari TEKS HASIL"]}}"""

RATE_PROMPT = ("Teks berikut ditulis orang Indonesia. Apakah ini contoh tulisan yang natural DAN rapi untuk jenisnya "
               "(tidak asal-asalan, tidak penuh typo, kalimat jelas, bukan spam, tidak kasar), sehingga editor yang baik "
               "tidak perlu mengubahnya? Jawab JSON saja: {{\"natural\": 1-5, \"careful\": 1-5}}\n\nTeks:\n{t}")

HUMAN_BRIEF_PROMPT = """Teks di bawah ditulis orang Indonesia sebagai {kind}. Tulis permintaan (brief) yang mungkin diketik
orang itu ke chatbot AI supaya chatbot menulis teks seperti ini. Brief WAJIB memuat SEMUA fakta, pendapat, dan detail
penting dari teks (nama, angka, harga, produk, tempat, pengalaman, keluhan, pujian), serta perkiraan panjang
(mis. "2-3 kalimat"). Jangan menyalin kalimat teksnya. Tulis seperti orang biasa mengetik permintaan.
Keluarkan JSON saja: {{"brief": "...", "facts": ["fakta", "..."]}}

Teks:
<<<
{text}
>>>"""

SLOP = ["nikmati sensasi", "tak terlupakan", "tidak terlupakan", "tanpa batas", "dengan bangga", "kualitas terbaik",
        "pengalaman yang tak", "wujudkan", "solusi terbaik", "di era digital", "memainkan peran penting",
        "jangan pernah menyerah", "berikut adalah", "berikut beberapa", "semoga bermanfaat", "semoga membantu"]

lock = threading.Lock()


class Store:
    """Append-only JSONL cache keyed by 'key'; a rerun skips keys already stored."""

    def __init__(self, name: str, folder: Path = WORK):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{name}.jsonl"
        self.rows = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.rows[r["key"]] = r

    def put(self, row: dict) -> None:
        with lock:
            self.rows[row["key"]] = row
            with self.path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def run(self, items: list, fn, label: str) -> None:
        """Run fn over uncached items; stop the whole stage on a fatal API error or FAIL_STREAK failures in a row."""
        todo = [i for i in items if i["key"] not in self.rows]
        print(f"{label}: {len(items) - len(todo)} cached, {len(todo)} to do", flush=True)
        done, streak, stop, why = 0, 0, threading.Event(), []

        def one(item):
            nonlocal done, streak
            if stop.is_set():
                return
            try:
                out = fn(item)
            except a.FatalAPIError as e:
                why.append(str(e))
                stop.set()
                return
            with lock:
                done += 1
                streak = 0 if out is not None else streak + 1
                if streak >= FAIL_STREAK:
                    why.append(f"{streak} items failed in a row")
                    stop.set()
                if done % 100 == 0:
                    print(f"  {label}: {done}/{len(todo)}", flush=True)
            if out is not None:
                self.put({"key": item["key"], **out})

        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(one, todo))
        if why:
            sys.exit(f"STOPPED {label}: {why[0]} - {len(self.rows)} rows saved, rerun to resume")


def ngrams(text: str, n: int = 8) -> set:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


_bench_grams = None


def bench_overlap(text: str) -> float:
    """Share of the text's 8-grams found in any TuturBench v0 brief or draft."""
    global _bench_grams
    if _bench_grams is None:
        _bench_grams = set()
        for line in (BENCH / "tuturbench_v0.jsonl").read_text().splitlines():
            r = json.loads(line)
            _bench_grams |= ngrams(r["brief"]) | ngrams(r["draft"])
    g = ngrams(text)
    return len(g & _bench_grams) / len(g) if g else 0.0


def excluded_human() -> set:
    return set(json.loads((BENCH / "training_exclusions.json").read_text())["excluded_human_text_sha256"])


def classify_type(brief: str) -> str | None:
    types = "\n".join(f"- {k}: {v}" for k, v in a.CONTENT_TYPES.items())
    d = a.parse_json(a.call(*RATER, f"Permintaan berikut meminta jenis konten apa? Pilih SATU kode.\n{types}\n\n"
                            f"Permintaan:\n{brief}\n\nJawab JSON saja: {{\"type\": \"kode\"}}",
                            temperature=0, max_tokens=200, json_mode=True, thinking=False))
    t = (d or {}).get("type")
    return t if t in a.CONTENT_TYPES else None


# ---------------------------------------------------------------- briefs + drafts


def briefs(limit: int | None = None) -> None:
    """New briefs; v2 writes a second set (offset variation numbers). limit = batches of 10 (a small trial)."""
    v2 = version == "v2"
    plan, tag, first = (NEW_BRIEFS_V2, "v2", 100) if v2 else (NEW_BRIEFS, "new", 0)
    store = Store(f"briefs_{tag}")
    jobs = []
    for ctype, n in plan.items():
        for batch in range(first, first + (n + 9) // 10 + 2):  # a few spare batches for rejects
            jobs.append({"key": f"{ctype}-b{batch}", "ctype": ctype, "batch": batch})
    if limit:
        jobs = jobs[::max(1, len(jobs) // limit)][:limit]

    def one(job):
        inds = a.INDUSTRIES[job["batch"] % 10:] + a.INDUSTRIES[:job["batch"] % 10]
        prompt = a.BRIEF_PROMPT.format(ctype=a.CONTENT_TYPES[job["ctype"]], industries="; ".join(inds))
        prompt += f"\n(Variasi #{job['batch']}: pilih situasi, brand, dan kota yang berbeda dari biasanya.)"
        d = a.parse_json(a.call(*RATER, prompt, temperature=1.0, max_tokens=12000, json_mode=True, thinking=False))
        out = []
        for b in (d or {}).get("briefs", []):
            if not (isinstance(b, dict) and b.get("brief")):
                continue
            if bench_overlap(b["brief"]) > 0.2 or classify_type(b["brief"]) != job["ctype"]:
                continue
            out.append(b)
        return {"ctype": job["ctype"], "briefs": out}

    store.run(jobs, one, "brief batches")
    per = defaultdict(list)
    for r in store.rows.values():
        per[r["ctype"]] += [dict(b, ctype=r["ctype"]) for b in r["briefs"]]
    final = []
    for ctype, n in plan.items():
        final += [dict(b, id=f"{'t2' if v2 else 'td'}-{ctype}-{k:03d}") for k, b in enumerate(per[ctype][:n])]
    (WORK / f"briefs_{tag}.json").write_text(json.dumps(final, ensure_ascii=False, indent=1))
    print(len(final), "new briefs", Counter(b["ctype"] for b in final))


def drafts() -> None:
    tag = "v2" if version == "v2" else "new"
    rows = json.loads((WORK / f"briefs_{tag}.json").read_text())
    rng = random.Random(31)
    jobs = []
    for b in rows:
        for g in rng.sample(FAMILIAR, DRAFTS_PER_BRIEF):
            jobs.append({"key": f"{b['id']}|{g}", "brief": b, "generator": g})
    store = Store(f"drafts_{tag}")
    if tag == "v2":  # keep drafts already written by the skipped writers, write no new ones
        jobs = [j for j in jobs if j["key"] in store.rows or j["generator"] not in V2_SKIP_GENERATORS]

    def one(job):
        prov, model = GENERATORS[job["generator"]]
        text = a.call(prov, model, job["brief"]["brief"], temperature=0.8, max_tokens=8000)
        return {"draft": text, "generator": job["generator"], **{k: job["brief"][k] for k in
                ("id", "ctype", "industry", "register", "brief", "facts") if k in job["brief"]}} if text else None

    store.run(jobs, one, "drafts")


def r7_pool() -> list[dict]:
    """R7 drafts usable for training: no Mistral (TuturBench's unseen family), brief type re-checked."""
    cache = WORK / "r7_types.json"
    briefs = json.loads((ROOT / "experiments" / "r7" / "briefs.json").read_text())
    if cache.exists():
        types = json.loads(cache.read_text())
    else:
        with ThreadPoolExecutor(THREADS) as pool:
            got = list(pool.map(lambda b: classify_type(b["brief"]), briefs))
        types = {b["id"]: t for b, t in zip(briefs, got)}
        cache.write_text(json.dumps(types, indent=1))
    out = []
    for line in (ROOT / "experiments" / "r7" / "drafts.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["generator"].startswith("mistral") or not types.get(d["brief_id"]):
            continue
        out.append({"key": d["id"], "id": d["brief_id"], "ctype": types[d["brief_id"]], "industry": d["industry"],
                    "register": d.get("register"), "brief": d["brief"], "facts": d.get("facts", []),
                    "generator": d["generator"], "draft": d["draft"], "origin": "r7"})
    return out


def all_drafts() -> list[dict]:
    new = [{**r, "origin": "new"} for r in Store("drafts_new").rows.values()]
    if version == "v2":
        new += [{**r, "origin": "v2"} for r in Store("drafts_v2").rows.values()]
    return [d for d in r7_pool() + new if bench_overlap(d["brief"]) <= 0.2]


# ---------------------------------------------------------------- answer keys


_corpus = None


BOLD_EDIT = (  # v1 answer keys: v0 (STRONG_EDIT) kept the AI draft's length and lost on "sounds human"
    "Kamu adalah penulis konten Indonesia yang jago. Draf di bawah dibuat oleh AI: terlalu panjang, terlalu rapi, "
    "penuh basa-basi. Tulis ulang jadi teks yang benar-benar akan ditulis orang Indonesia untuk kebutuhan itu.\n\n"
    "Aturan:\n"
    "1. Satu jawaban saja. Tanpa pembuka, pilihan versi, penjelasan, atau tawaran di akhir.\n"
    "2. Berani memotong. Buang setiap kalimat yang tidak membawa fakta, aksi, atau suara si penulis: pengantar, "
    "pengulangan, rangkuman, moral penutup, ajakan yang diulang-ulang.\n"
    "3. Panjang: orang Indonesia menulis {ctype_name} sekitar {length} kata. Arahkan ke situ. Boleh lebih panjang "
    "hanya sebanyak yang dibutuhkan untuk memuat fakta wajib.\n"
    "4. Pertahankan semua fakta wajib: nama, angka, harga, tanggal, tempat, syarat, dan CTA. Jangan menambah fakta, "
    "klaim, atau detail baru apa pun.\n"
    "5. Untuk medsos dan chat: teks polos, tanpa tebal/judul/daftar; emoji maksimal 1–2 bila cocok; hashtag hanya "
    "jika ada di draf/kebutuhan.\n"
    "6. Hindari klise brosur (\"nikmati sensasi\", \"tak terlupakan\", \"kualitas terbaik\") dan ritme terjemahan "
    "(\"memainkan peran penting\", \"tidak hanya… tetapi juga\", \"fokus pada\").\n"
    "7. Di cerita dan dialog: tunjukkan lewat ucapan dan tindakan, jangan menjelaskan perasaan.\n"
    "8. Pakai register yang diminta secara konsisten; jangan memaksakan slang atau \"Anda\" di konten santai.\n\n"
    "Contoh tulisan asli orang Indonesia untuk jenis konten serupa (gaya dan panjangnya saja, jangan disalin):\n"
    "{examples}\n\nKebutuhan awal: {brief}\n\nDraf:\n{draft}\n\nKeluarkan hanya teks hasil akhir."
)
# "bold-keep" adds this as rule 4b; on the TuturBench gate it sounded less human and kept no more hard facts than "bold"
KEEP_NAMES_RULE = ("4b. Yang dipotong hanya basa-basinya, bukan faktanya. Nama merek, toko, produk, dan fitur; akun (@...), "
                   "link, kode promo, harga, tanggal, lokasi, dan sumber data wajib muncul persis seperti di draf. Kalau "
                   "target panjang tidak cukup untuk semuanya, tulis lebih panjang.\n")
# Word targets per content type, from the study corpus medians/p90 (docs/STYLE_GUIDE.md section 2), widened because
# an edit must still carry the draft's facts
TARGET_WORDS = {"caption": "15–40", "social_post": "30–80", "casual": "20–60", "ad_copy": "20–60",
                "broadcast": "30–80", "product_desc": "40–90", "professional": "60–120", "editorial": "60–130",
                "dialog": "60–150", "narration": "60–150"}


def writer_prompt(ctype: str, brief: str, draft: str, rng: random.Random, style: str = "v0") -> str:
    global _corpus
    if _corpus is None:
        _corpus = defaultdict(list)
        for f in ("examples.jsonl", "examples2.jsonl"):
            p = ROOT / "experiments" / "style-corpus" / f
            for line in p.read_text().splitlines():
                e = json.loads(line)
                if 5 <= len(e["text"].split()) <= 120 and "scribd" not in e.get("url", ""):
                    _corpus[e.get("kind")].append(e["text"])
    pool = [t for k in a.KIND_MAP[ctype] for t in _corpus[k]]
    examples = "\n".join(f"- {t.strip()}" for t in rng.sample(pool, min(4, len(pool))))
    if style in ("bold", "bold-keep"):
        prompt = BOLD_EDIT.replace("5. Untuk medsos", KEEP_NAMES_RULE + "5. Untuk medsos") if style == "bold-keep" else BOLD_EDIT
        return prompt.format(ctype_name=a.CONTENT_TYPES.get(ctype, ctype), length=TARGET_WORDS[ctype],
                                examples=examples, brief=brief, draft=draft)
    return a.STRONG_EDIT.format(examples=examples, brief=brief, draft=draft)


def write(limit: int | None = None) -> None:
    done = Store("targets" + VERSIONS[version]["suffix"]).rows
    pool = all_drafts()
    if limit:
        pool = [d for d in pool if d["key"] in done] + [d for d in pool if d["key"] not in done][:limit]
    store = Store("targets" + VERSIONS[version]["suffix"])

    def one(d):
        rng = random.Random(d["key"])
        w = KEY_WRITERS[int(hashlib.md5(d["key"].encode()).hexdigest(), 16) % len(KEY_WRITERS)]
        text = a.call(*WRITERS[w], writer_prompt(d["ctype"], d["brief"], d["draft"], rng, VERSIONS[version]["style"]), temperature=0.7,
                      max_tokens=12000, effort="medium")
        return {"writer": w, "target": text.strip()} if text else None

    store.run(pool, one, "answer keys")
    print("tokens used [in, out]:", a.USAGE)


# ---------------------------------------------------------------- checks


def jury_vote(judge: str, brief: str, ctype: str, text: str) -> bool | None:
    d = a.parse_json(a.call(*JURY[judge], JURY_PROMPT.format(brief=brief, ctype=a.CONTENT_TYPES.get(ctype, ctype), text=text),
                            temperature=0, max_tokens=1500, json_mode=judge != "gpt-oss-120b", thinking=False))
    v = (d or {}).get("verdict")
    return None if v is None else str(v).strip().lower().startswith("layak")


def fact_check(brief: str, draft: str, target: str, hard: bool = False) -> dict | None:
    """Facts added, changed and missing; hard=True counts only concrete facts (names, numbers, links, conditions)."""
    prompt = HARD_FACT_PROMPT if hard else FACT_PROMPT
    d = a.parse_json(a.call(*FACT_CHECKER, prompt.format(brief=brief, draft=draft, target=target),
                            temperature=0, max_tokens=2000, json_mode=True, thinking=False))
    if d is None:
        return None
    clean = lambda xs: [x for x in (xs or []) if isinstance(x, str) and x.strip()]
    return {"added": clean(d.get("added")), "changed": clean(d.get("changed")), "missing": clean(d.get("missing"))}


def slop_hits(text: str, ctype: str) -> list[str]:
    low = text.lower()
    hits = [p for p in SLOP if p in low]
    s = aiisme(text)
    hits += [f for f in ("assistant_opener", "menu", "assistant_closer") if s["flags"][f]]
    if ctype in ("caption", "social_post", "casual", "broadcast") and s["flags"]["markdown"]:
        hits.append("markdown")
    return hits


def calibrate() -> None:
    """Jury acceptance on good human text (should be high) vs strong-prompt Qwen edits (should be lower)."""
    warnings.filterwarnings("ignore")
    from datasets import load_dataset  # noqa: PLC0415  (heavy, only this stage needs it)
    rng = random.Random(77)
    excl = excluded_human()
    red = [r["body"] for r in itertools.islice(load_dataset("jonathanjordan21/reddit-id-sarcasm-enriched", split="train",
           streaming=True), 8000) if r.get("body") and 12 <= len(r["body"].split()) <= 80 and "http" not in r["body"]]
    red = [t for t in red if hashlib.sha256(t.encode()).hexdigest() not in excl]
    items = [{"key": f"human-{k}", "kind": "human", "ctype": "casual", "brief": "komentar santai di forum", "text": t}
             for k, t in enumerate(rng.sample(red, 40))]
    edits = [json.loads(l) for l in (ROOT / "experiments" / "r7" / "edits.jsonl").read_text().splitlines()]
    drafts_ = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "experiments" / "r7" / "drafts.jsonl").read_text().splitlines()}
    for e in rng.sample([e for e in edits if e["variant"] == "strong"], 40):
        d = drafts_[e["id"]]
        items.append({"key": f"edit-{e['id']}", "kind": "qwen_strong_edit", "ctype": d["ctype"], "brief": d["brief"], "text": e["answer"]})
    contest = [json.loads(l) for l in (ROOT / "experiments" / "r8" / "outputs.jsonl").read_text().splitlines()]
    r8items = {i["id"]: i for i in json.loads((ROOT / "experiments" / "r8" / "items.json").read_text())}
    for o in contest:
        if o["writer"] in WRITERS and o["output"]:
            i = r8items[o["id"]]
            items.append({"key": f"writer-{o['id']}-{o['writer']}", "kind": f"writer_{o['writer']}", "ctype": i["ctype"],
                          "brief": i["brief"], "text": o["output"]})
    store = Store("calibration")
    store.run(items, lambda it: {"kind": it["kind"], **{j: jury_vote(j, it["brief"], it["ctype"], it["text"]) for j in JURY}},
              "calibration")
    by = defaultdict(list)
    for r in store.rows.values():
        by[r["kind"]].append(r)
    print(f"\n{'kind':22s} {'n':>3s} " + " ".join(f"{j[:12]:>12s}" for j in JURY) + "   unanimous   >=2 of 3")
    for kind, rs in sorted(by.items()):
        cols = [100 * sum(r[j] is True for r in rs) / len(rs) for j in JURY]
        una = 100 * sum(all(r[j] is True for j in JURY) for r in rs) / len(rs)
        maj = 100 * sum(sum(r[j] is True for j in JURY) >= 2 for r in rs) / len(rs)
        print(f"{kind:22s} {len(rs):3d} " + " ".join(f"{c:11.0f}%" for c in cols) + f"   {una:8.0f}%   {maj:7.0f}%")


def check() -> None:
    pool = {d["key"]: d for d in all_drafts()}
    targets = Store("targets" + VERSIONS[version]["suffix"]).rows
    items = [{"key": k, **pool[k], "target": t["target"], "writer": t["writer"]} for k, t in targets.items() if k in pool]
    store = Store("checks" + VERSIONS[version]["suffix"])

    def one(it):
        votes = {j: jury_vote(j, it["brief"], it["ctype"], it["target"]) for j in JURY}
        facts = fact_check(it["brief"], it["draft"], it["target"], VERSIONS[version]["hard_facts"])
        if None in votes.values() or facts is None:  # an API failure is retried next run, never cached
            return None
        return {"votes": votes, "facts": facts, "slop": slop_hits(it["target"], it["ctype"]),
                "overlap": round(bench_overlap(it["target"]), 3)}

    store.run(items, one, "checks")
    summarize_checks(items, store.rows)
    print("tokens used [in, out]:", a.USAGE)


def passes(c: dict, need: int) -> tuple[bool, str]:
    votes = [v for v in c["votes"].values()]
    if None in votes:
        return False, "jury error"
    if sum(votes) < need:
        return False, "jury"
    f = c["facts"]
    if f is None:
        return False, "fact check error"
    if f["added"] or f["changed"]:
        return False, "facts added/changed"
    if len(f["missing"]) > 0:
        return False, "facts missing"
    if c["slop"]:
        return False, "AI phrases"
    if c["overlap"] > 0.2:
        return False, "bench overlap"
    return True, "kept"


def summarize_checks(items: list, checks: dict) -> None:
    for need in (3, 2):
        reasons = Counter(passes(checks[i["key"]], need)[1] for i in items if i["key"] in checks)
        print(f"jury needs {need}/3:", dict(reasons))


# ---------------------------------------------------------------- source A (human)


def human() -> None:
    warnings.filterwarnings("ignore")
    from datasets import load_dataset  # noqa: PLC0415  (heavy, only this stage needs it)
    rng = random.Random(41)
    excl = excluded_human()
    red = [r["body"] for r in itertools.islice(load_dataset("jonathanjordan21/reddit-id-sarcasm-enriched", split="train",
           streaming=True), 60000) if r.get("body") and 12 <= len(r["body"].split()) <= 100 and "http" not in r["body"]]
    tok = [r["text"] for r in itertools.islice(load_dataset("farhamu/tokopedia-product-reviews-2019", split="train",
           streaming=True), 60000) if r.get("text") and 12 <= len(r["text"].split()) <= 100]
    cands = [("reddit", t) for t in rng.sample(red, min(4000, len(red)))] + [("tokopedia", t) for t in rng.sample(tok, min(4000, len(tok)))]
    cands = [(s, t) for s, t in dict.fromkeys(cands) if hashlib.sha256(t.encode()).hexdigest() not in excl]
    ratings = Store("human_ratings")
    ratings.run([{"key": hashlib.sha256(t.encode()).hexdigest()[:16], "source": s, "text": t} for s, t in cands],
                lambda it: {"source": it["source"], "text": it["text"], **(a.parse_json(a.call(*RATER, RATE_PROMPT.format(t=it["text"]),
                            temperature=0, max_tokens=300, json_mode=True, thinking=False)) or {})}, "human ratings")
    good = [r for r in ratings.rows.values() if r.get("natural", 0) >= 4 and r.get("careful", 0) >= 4]
    print(len(good), "good human texts", Counter(r["source"] for r in good))
    rng.shuffle(good)
    (WORK / "human_good.json").write_text(json.dumps(good, ensure_ascii=False, indent=1))
    pairs = Store("human_pairs")

    def one(r):
        kind = "komentar santai di forum Reddit r/indonesia" if r["source"] == "reddit" else "ulasan produk di Tokopedia"
        b = a.parse_json(a.call(*RATER, HUMAN_BRIEF_PROMPT.format(kind=kind, text=r["text"]), temperature=0.7,
                                max_tokens=2000, json_mode=True, thinking=False))
        if not b or not b.get("brief"):
            return None
        g = FAMILIAR[int(r["key"], 16) % len(FAMILIAR)]
        draft = a.call(*a.GENERATORS[g], b["brief"], temperature=0.8, max_tokens=8000)
        if not draft:
            return None
        facts = fact_check(b["brief"], draft, r["text"])  # every fact of the human target must be in the brief/draft
        return {"source": r["source"], "text": r["text"], "brief": b["brief"], "facts_list": b.get("facts", []),
                "generator": g, "draft": draft, "facts": facts, "slop": [],
                "overlap": round(bench_overlap(r["text"]), 3)}

    pairs.run([{**r, "key": r["key"]} for r in good[:900]], one, "human pairs")
    ok = [p for p in pairs.rows.values() if p["facts"] is not None and not p["facts"]["added"] and not p["facts"]["changed"]
          and p["overlap"] <= 0.2]
    print(f"human pairs kept after fact gate: {len(ok)}/{len(pairs.rows)}")


# ---------------------------------------------------------------- assemble


INSTRUCTIONS = [
    "Rapikan teks ini supaya terdengar natural, seperti ditulis orang Indonesia asli. Pertahankan semua fakta.",
    "Tolong edit tulisan ini biar nggak kerasa kayak tulisan AI. Fakta, angka, dan CTA jangan diubah.",
    "Sunting draf berikut menjadi bahasa Indonesia yang natural dan enak dibaca, tanpa mengubah isi.",
    "Bikin teks ini lebih luwes dan manusiawi. Jangan tambah info baru.",
    "Perbaiki gaya bahasa teks ini supaya cocok untuk kebutuhannya, tetap dengan fakta yang sama.",
]


def make_prompt(rng: random.Random, brief: str | None, draft: str) -> str:
    instr = rng.choice(INSTRUCTIONS)
    if brief and rng.random() < 0.6:  # users often paste only the draft, so the brief is sometimes left out
        return f"{instr}\n\nKebutuhan: {brief}\n\nTeks:\n{draft}"
    return f"{instr}\n\nTeks:\n{draft}"


def assemble(need: int = 3) -> None:
    rng = random.Random(2026)
    pool = {d["key"]: d for d in all_drafts()}
    sfx = VERSIONS[version]["suffix"]
    targets, checks = Store("targets" + sfx).rows, Store("checks" + sfx).rows
    rows = []
    for k, c in checks.items():
        if k in pool and passes(c, need)[0]:
            d, t = pool[k], targets[k]
            rows.append({"source": "B", "ctype": d["ctype"], "industry": d["industry"], "generator": d["generator"],
                         "writer": t["writer"], "brief": d["brief"], "input": d["draft"], "output": t["target"]})
    for p in Store("human_pairs").rows.values():
        f = p["facts"]
        if f is not None and not f["added"] and not f["changed"] and p["overlap"] <= 0.2:
            rows.append({"source": "A", "ctype": "casual" if p["source"] == "reddit" else "review", "industry": None,
                         "generator": p["generator"], "writer": "human", "license": "CC-BY-4.0" if p["source"] == "reddit" else "Apache-2.0",
                         "brief": p["brief"], "input": p["draft"], "output": p["text"]})
    used = {p["text"] for p in Store("human_pairs").rows.values()}
    good = [g for g in json.loads((WORK / "human_good.json").read_text()) if g["text"] not in used]
    b_rows = [r for r in rows if r["source"] == "B"]
    ident = [{"source": "D", "ctype": "casual" if g["source"] == "reddit" else "review", "industry": None, "generator": None,
              "writer": "human", "brief": None, "input": g["text"], "output": g["text"]} for g in good[:150]]
    ident += [{**r, "source": "D", "generator": None, "input": r["output"]} for r in rng.sample(b_rows, min(60, len(b_rows)))]
    rows += ident
    for r in rows:
        r["messages"] = [{"role": "user", "content": make_prompt(rng, r["brief"], r["input"])},
                         {"role": "assistant", "content": r["output"]}]
    seen, uniq = set(), []
    for r in rows:
        h = hashlib.sha256((r["input"] + "\x00" + r["output"]).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            uniq.append(r)
    rng.shuffle(uniq)
    dev, train = uniq[:60], uniq[60:]
    out = HERE / version
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("dev", dev)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
    stats = {"train": len(train), "dev": len(dev), "by_source": Counter(r["source"] for r in uniq),
             "by_ctype": Counter(r["ctype"] for r in uniq), "by_writer": Counter(r["writer"] for r in uniq),
             "by_generator": Counter(r["generator"] for r in uniq), "jury_needs": need, "version": version,
             **VERSIONS[version]}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    a.load_env()
    if "--version" in sys.argv:  # e.g. build.py write --version v1
        i = sys.argv.index("--version")
        version = sys.argv.pop(i + 1)
        sys.argv.pop(i)
    stage = sys.argv[1]
    if stage == "assemble":
        assemble(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif stage == "write":
        write(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif stage == "briefs":
        briefs(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        {"briefs": briefs, "drafts": drafts, "calibrate": calibrate, "write": write, "check": check, "human": human}[stage]()
