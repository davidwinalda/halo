"""TuturData v6: v5's AI-written answer keys audited for the faults David found in the stress check, and fixed.

David's 20-row check (stress test, Dec 12) found what the AI judges missed: odd words and grammar slips, forced
"AI slang" ("bestie", "auto viral"), concrete details of the draft silently dropped (account numbers, QRIS, titles,
deadlines, links) and meaning shifts ("cukup" for a minimum). v6 audits every AI-written key for exactly these, has a
second model fix only what the audit lists, and keeps the fix only if a re-audit by another model finds nothing.
A key still faulty after one fix is dropped. Human-written keys (sources A and D) are left as they are.
v6 also adds keys for half of the stress-test requests (the other half stays held out for the re-test), so the model
also learns from base Qwen's one-version drafts, the Studio's write-from-scratch mode.

Usage (from competition/tutur/): python data/v6.py <stage> [limit]
  audit [n]     audit v5's AI keys -> work/v6_audit.jsonl
  fix [n]       fix the flagged keys, re-audit with the other model -> work/v6_fix.jsonl
  stress [n]    keys for the training half of the stress requests -> work/v6_stress.jsonl
  summary       counts per stage
  assemble      data/v6/sft/train_<n>.jsonl
"""

import json
import random
import sys

import build as b

a = b.a
sys.path.insert(0, str(b.ROOT / "experiments" / "stress"))
import stress as st  # noqa: E402

AUDITORS = [b.GENERATORS["deepseek-v4.1-flash"], b.GENERATORS["glm-5.3"]]  # split the load; Baseten caps each model
FIXER = b.WRITERS["kimi-k3"]  # writes the fixes and the stress keys; it wrote none of the GLM keys it repairs
ISSUES = ("missing", "changed", "added", "odd_words", "grammar", "ai_slang", "meaning")
AUDIT_PROMPT = """Kamu editor senior bahasa Indonesia, penutur asli, sangat teliti. TEKS HASIL adalah suntingan DRAF
untuk KEBUTUHAN di bawah. Cari HANYA masalah nyata berikut:

- missing: detail konkret dari KEBUTUHAN atau DRAF yang dibutuhkan pembaca tetapi hilang: nama, angka, harga, tanggal,
  hari, jam, tenggat, alamat, nomor rekening, metode bayar (QRIS, transfer), link, akun, judul, syarat. Detail yang
  hanya basa-basi atau klaim pemasaran di draf tidak dihitung.
- changed: detail konkret yang nilainya berubah, atau hari yang tidak cocok dengan tanggalnya.
- added: fakta, janji, atau klaim baru yang tidak ada di KEBUTUHAN atau DRAF ("dana tak akan pernah habis").
- odd_words: kata atau ungkapan janggal/salah pakai ("menggigit kopi" untuk minum, "gigi karang", "SAAT Rp55.000",
  "siap-siap gigit jari" untuk hal yang menyenangkan).
- grammar: tata bahasa, imbuhan, atau ejaan yang salah ("Luncurkan" untuk "Diluncurkan", "energic").
- ai_slang: slang atau istilah Inggris yang dipaksakan dan terasa buatan AI ("bestie", "stop scroll", "auto viral",
  "double dose caffeine"), atau gaya yang tidak cocok dengan registernya (bahasa gaul di siaran pers).
- meaning: makna bergeser dari sumber ("cukup Rp10 juta" untuk setoran MINIMAL, "mulai Rp3 juta" jadi angka pasti,
  pelaku atau kutipan yang diubah).

Jangan menghukum teks karena pendek, santai, atau membuang basa-basi; itu disengaja.

KEBUTUHAN: {brief}

DRAF:
<<<
{draft}
>>>

TEKS HASIL:
<<<
{target}
>>>

Keluarkan JSON saja; setiap daftar berisi kutipan pendek + perbaikan singkat, kosong bila tidak ada:
{{"missing": [], "changed": [], "added": [], "odd_words": [], "grammar": [], "ai_slang": [], "meaning": []}}"""
FIX_PROMPT = """Kamu penulis konten Indonesia yang jago. TEKS di bawah adalah suntingan DRAF untuk KEBUTUHAN, dan sudah
terdengar seperti tulisan orang Indonesia. Seorang editor menemukan masalah berikut:

{issues}

Perbaiki HANYA masalah itu. Pertahankan gaya, panjang, nada, dan semua bagian lain apa adanya. Detail yang hilang
dimasukkan dengan wajar, bukan ditempel sebagai daftar. Jangan menambah fakta, klaim, atau basa-basi baru. Jangan pakai
markdown, pembuka, atau penjelasan.

KEBUTUHAN: {brief}

DRAF:
<<<
{draft}
>>>

TEKS:
<<<
{target}
>>>

Keluarkan hanya teks hasil perbaikan."""


def ai_rows() -> list[dict]:
    """v5's rows whose answer key an AI wrote (source B), with the key v5 actually trains on."""
    meta = [json.loads(line) for line in (b.HERE / "v1" / "train.jsonl").read_text().splitlines()]
    v5 = [json.loads(line) for line in (b.HERE / "v5" / "sft" / "train_2364.jsonl").read_text().splitlines()]
    return [{"key": f"train-{i:04d}", "i": i, "ctype": m["ctype"], "brief": m["brief"], "draft": m["input"],
             "target": v5[i]["messages"][1]["content"]} for i, m in enumerate(meta) if m["source"] == "B"]


def audit_text(auditor: tuple, brief: str, draft: str, target: str) -> dict | None:
    d = a.parse_json(a.call(*auditor, AUDIT_PROMPT.format(brief=brief, draft=draft, target=target),
                            temperature=0, max_tokens=2500, json_mode=True, thinking=False))
    if d is None:
        return None
    return {k: [str(x) for x in (d.get(k) or []) if str(x).strip()] for k in ISSUES}


def faults(audit: dict) -> list[str]:
    return [f"- {k}: {x}" for k in ISSUES for x in audit[k]]


def fix_text(it: dict, audit: dict) -> str | None:
    text = a.call(*FIXER, FIX_PROMPT.format(issues="\n".join(faults(audit)), brief=it["brief"], draft=it["draft"],
                                            target=it["target"]), temperature=0.3, max_tokens=8000, effort="low")
    return text.strip() if text and not st_bad(text) else None


def st_bad(text: str) -> bool:
    return bool(text.lstrip().startswith(("Berikut", "Tentu", "```")) or "<|" in text)


def audit(limit: str = "") -> None:
    rows = ai_rows()
    rows = rows[:int(limit)] if limit else rows
    store = b.Store("v6_audit")

    def one(it):
        auditor = AUDITORS[it["i"] % 2]
        out = audit_text(auditor, it["brief"], it["draft"], it["target"])
        return None if out is None else {"i": it["i"], "auditor": auditor[1], "audit": out}

    store.run(rows, one, "v6 audit")


def fix(limit: str = "") -> None:
    audits = b.Store("v6_audit").rows
    rows = [dict(it, audit=audits[it["key"]]) for it in ai_rows() if it["key"] in audits and faults(audits[it["key"]]["audit"])]
    rows = rows[:int(limit)] if limit else rows
    store = b.Store("v6_fix")

    def one(it):
        fixed = fix_text(it, it["audit"]["audit"])
        if fixed is None:
            return None
        other = AUDITORS[(it["i"] + 1) % 2]  # the model that did not flag it re-checks the fix
        again = audit_text(other, it["brief"], it["draft"], fixed)
        if again is None:
            return None
        return {"i": it["i"], "fixed": fixed, "reaudit": again, "clean": not faults(again)}

    store.run(rows, one, "v6 fix")


def stress_train() -> list[dict]:
    """The first 25 stress requests of each content type (both modes); the rest stay held out for the re-test."""
    d = st.all_drafts()
    return [{"key": x["id"], "i": int(x["id"].rsplit("-", 1)[1]), "ctype": x["ctype"], "brief": x["brief"],
             "draft": d[x["id"]][0], "mode": x["mode"]}
            for x in st.load_briefs() if int(x["id"].rsplit("-", 1)[1]) < 25 and x["id"] in d]


def stress(limit: str = "") -> None:
    rows = stress_train()
    rows = rows[:int(limit)] if limit else rows
    store = b.Store("v6_stress")

    def one(it):
        prompt = b.writer_prompt(it["ctype"], it["brief"], it["draft"], random.Random(it["key"]), "bold")
        key = a.call(*FIXER, prompt, temperature=0.7, max_tokens=8000, effort="low")
        if not key or st_bad(key):
            return None
        key = key.strip()
        auditor = AUDITORS[it["i"] % 2]
        first = audit_text(auditor, it["brief"], it["draft"], key)
        if first is None:
            return None
        if not faults(first):
            return {"key_text": key, "clean": True, "rounds": 0}
        fixed = fix_text(dict(it, target=key), first)
        if fixed is None:
            return {"key_text": key, "clean": False, "rounds": 1}
        again = audit_text(AUDITORS[(it["i"] + 1) % 2], it["brief"], it["draft"], fixed)
        return {"key_text": fixed, "clean": again is not None and not faults(again), "rounds": 1}

    store.run(rows, one, "v6 stress keys")


def summary() -> None:
    aud = b.Store("v6_audit").rows.values()
    flagged = [r for r in aud if faults(r["audit"])]
    print(f"audited {len(aud)}, flagged {len(flagged)}")
    for k in ISSUES:
        print(f"  {k:10} {sum(bool(r['audit'][k]) for r in aud)}")
    fx = list(b.Store("v6_fix").rows.values())
    print(f"fixed {len(fx)}, clean after fix {sum(r['clean'] for r in fx)}")
    ss = list(b.Store("v6_stress").rows.values())
    print(f"stress keys {len(ss)}, clean {sum(r['clean'] for r in ss)}")


def assemble() -> None:
    v5 = [json.loads(line) for line in (b.HERE / "v5" / "sft" / "train_2364.jsonl").read_text().splitlines()]
    audits, fixes = b.Store("v6_audit").rows, b.Store("v6_fix").rows
    out, replaced, dropped = [], 0, 0
    unaudited = [it["key"] for it in ai_rows() if it["key"] not in audits]  # the auditors' JSON failed on these
    by_i = {it["i"]: it["key"] for it in ai_rows()}
    for i, row in enumerate(v5):
        key = by_i.get(i)
        if key is None or key in unaudited or not faults(audits[key]["audit"]):
            out.append(row)
        elif key in fixes and fixes[key]["clean"]:
            out.append({"messages": [row["messages"][0], {"role": "assistant", "content": fixes[key]["fixed"]}]})
            replaced += 1
        else:
            dropped += 1
    rng = random.Random(6)
    added = 0
    for r in b.Store("v6_stress").rows.values():
        if r["clean"]:
            it = next(x for x in stress_train() if x["key"] == r["key"])
            out.append({"messages": [{"role": "user", "content": b.make_prompt(rng, it["brief"], it["draft"])},
                                     {"role": "assistant", "content": r["key_text"]}]})
            added += 1
    path = b.HERE / "v6" / "sft" / f"train_{len(out)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"v6: {len(out)} rows ({replaced} keys fixed, {dropped} faulty keys dropped, {added} stress rows added, "
          f"{len(unaudited)} unaudited keys kept as in v5) -> {path}")


if __name__ == "__main__":
    a.load_env()
    stage, *args = sys.argv[1:]
    {"audit": audit, "fix": fix, "stress": stress, "summary": summary, "assemble": assemble}[stage](*args)
