"""Human-target pairs for the weak genres: licensed human Indonesian text is the answer, an AI draft written from a
brief holding its facts is the input (the source-A recipe of build.py, applied to narration and dialog).

Facts are checked both ways: the human text adds nothing the brief/draft lacks, and the draft adds nothing the
human text lacks, so training never teaches the model to invent or to delete a fact.

Usage (from competition/tutur/): python data/reverse.py <stage> [limit]
  fetch   Wikibuku Indonesia, Proyek Yuwana stories (CC BY-SA 4.0) -> work/rev_src.jsonl, with title, URL, date
  pairs   chunk, rate, brief, draft, fact-check both ways -> work/rev_pairs.jsonl (limit = chunks to try)
  show    print kept pairs and the yield
  assemble [fixes]  data/v3/sft/train_<n>.jsonl = v1 with David's 30 fixes replacing their GLM answers (each shown twice)
            + the kept Wikibuku pairs
"""

import difflib
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import build as b

a = b.a
API = "https://id.wikibooks.org/w/api.php"
UA = {"User-Agent": "tutur-research/0.1 (dataset building script)"}
KIMI = ("baseten", "moonshotai/Kimi-K3")
DRAFTERS = ["kimi-k3", "deepseek-v4.1-flash", "glm-5.3"]  # Baseten-hosted; gpt-oss there emits <|reserved_...|> runs
BAD_DRAFT = re.compile(r"<\|reserved|Opsi 2|Pilihan 2|Versi 2", re.I)  # broken output, or a menu instead of one draft
SKIP_SECTIONS = re.compile(r"pengantar|tokoh|daftar pustaka|referensi|penulis|biodata|sinopsis|amanat|profil", re.I)
NOT_STORIES = re.compile(r"Permainan|Kaulinan|Daftar|Jejak Perempuan|Penggerak Ekonomi", re.I)  # non-fiction pages
COPYEDIT_PROMPT = """Perbaiki HANYA ejaan, huruf kapital, dan tanda baca pada teks di bawah (EYD/PUEBI). Jangan mengganti kata,
jangan mengubah susunan kalimat, gaya, atau isi, jangan menambah atau membuang kalimat. Keluarkan teks hasil saja.

Teks:
<<<
{text}
>>>"""
MAX_PER_STORY = 10  # one long text (Satur Karo gave 27) must not set the style of a whole genre
MIN_WORDS_KEPT = 0.95  # a copy-edit that changes more than 5% of the words is no longer the writer's own text
KINDS = {"dialog": "adegan dialog dalam cerita pendek atau naskah drama pendek",
         "narration": "naskah narasi untuk video cerita/dongeng di YouTube"}


def api(**params) -> dict:
    """One MediaWiki API call, spaced 2 s apart and retried on HTTP 429 (the API's rate limit)."""
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    for wait in (2, 10, 30, 60):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60, context=a.CTX) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
    raise RuntimeError("Wikibuku API kept answering HTTP 429; wait a few minutes and rerun")


def fetch() -> None:
    hits = api(action="query", list="search", srsearch="Yuwana", srlimit=100)["query"]["search"]
    out = []
    for h in hits:
        if NOT_STORIES.search(h["title"]):
            continue
        page = list(api(action="query", titles=h["title"], prop="extracts|revisions", explaintext=1,
                        rvlimit=1, rvdir="newer", rvprop="timestamp")["query"]["pages"].values())[0]
        text = page.get("extract", "")
        if "Yuwana" not in text or len(text.split()) < 300:
            continue
        out.append({"title": page["title"], "created": page["revisions"][0]["timestamp"], "text": text,
                    "url": "https://id.wikibooks.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_")),
                    "license": "CC BY-SA 4.0"})
        print(f"{page['title'][:50]:50} {page['revisions'][0]['timestamp'][:10]} {len(text.split())} words")
    (b.WORK / "rev_src.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(len(out), "pages")


def chunks(text: str, lo: int = 80, hi: int = 220) -> list[str]:
    """Paragraph-aligned story passages of lo..hi words, front matter sections dropped."""
    body, skip = [], False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("=="):
            skip = bool(SKIP_SECTIONS.search(line))
            continue
        if line and not skip:
            body.append(line)
    out, cur = [], []
    for para in body:
        cur.append(para)
        n = sum(len(p.split()) for p in cur)
        if n >= lo:
            if n <= hi:
                out.append("\n".join(cur))
            cur = []
    return out


def ctype_of(passage: str) -> str:
    quoted = len(re.findall(r"[\"“”]", passage))
    return "dialog" if quoted >= 6 else "narration"


def words_kept(before: str, after: str) -> float:
    """Share of the original words that survive, in order, in the edited text (capitals and punctuation ignored)."""
    norm = lambda t: [w for w in re.sub(r"[^\w\s-]", " ", t.lower()).split() if w]
    old, new = norm(before), norm(after)
    return sum(m.size for m in difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()) / len(old)


def pairs(limit: int = 20) -> None:
    src = [json.loads(line) for line in (b.WORK / "rev_src.jsonl").read_text().splitlines()]
    items = []
    for s in src:
        for c in chunks(s["text"]):
            items.append({"key": hashlib.sha256(c.encode()).hexdigest()[:16], "title": s["title"], "url": s["url"],
                          "license": s["license"], "text": c, "ctype": ctype_of(c)})
    items = items[::max(1, len(items) // limit)][:limit]  # spread the trial over many stories
    store = b.Store("rev_pairs")
    # natural but untidy passages (typos, capitals) were rejected before the copy-edit step: rerun them, keep their rating
    redo = {k: r for k, r in store.rows.items() if r["why"] == "rating" and (r.get("natural") or 0) >= 4
            and r.get("careful") == 3 and "copyedit" not in r}
    if redo:
        store.rows = {k: r for k, r in store.rows.items() if k not in redo}
        store.path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in store.rows.values()))

    def one(it):
        r = redo.get(it["key"]) or a.parse_json(a.call(*KIMI, b.RATE_PROMPT.format(t=it["text"]), temperature=0,
                                                         max_tokens=300, json_mode=True, thinking=False)) or {}
        row = {**it, "natural": r.get("natural"), "careful": r.get("careful")}
        if (r.get("natural") or 0) < 4 or (r.get("careful") or 0) < 3:
            return {**row, "kept": False, "why": "rating"}
        if r["careful"] == 3:
            fixed = a.call(*KIMI, COPYEDIT_PROMPT.format(text=it["text"]), temperature=0, max_tokens=2000, thinking=False)
            if not fixed:
                return None
            fixed = fixed.strip().strip("<>").strip()
            kept = words_kept(it["text"], fixed)
            row = {**row, "original": it["text"], "text": fixed, "copyedit": round(kept, 3)}
            if kept < MIN_WORDS_KEPT:
                return {**row, "kept": False, "why": "copyedit"}
            it = {**it, "text": fixed}
        br = a.parse_json(a.call(*KIMI, b.HUMAN_BRIEF_PROMPT.format(kind=KINDS[it["ctype"]], text=it["text"]),
                                 temperature=0.7, max_tokens=2000, json_mode=True, thinking=False))
        if not br or not br.get("brief"):
            return None
        g = DRAFTERS[int(it["key"], 16) % len(DRAFTERS)]
        draft = a.call(*b.GENERATORS[g], br["brief"], temperature=0.8, max_tokens=4000, thinking=False)
        if not draft or BAD_DRAFT.search(draft):
            return None
        human_extra = b.fact_check(br["brief"], draft, it["text"], hard=True)  # human adds/changes/misses nothing
        draft_extra = b.fact_check(br["brief"], it["text"], draft, hard=True)  # draft invents nothing beyond the human
        if human_extra is None or draft_extra is None:
            return None
        ok = not any(human_extra.values()) and not draft_extra["added"] and not draft_extra["changed"]
        return {**row, "brief": br["brief"], "generator": g, "draft": draft, "facts_human": human_extra,
                "facts_draft": draft_extra, "overlap": round(b.bench_overlap(it["text"]), 3),
                "kept": ok, "why": "" if ok else "facts"}

    store.run(items, one, "reverse pairs")
    print("tokens used [in, out]:", a.USAGE)


def show() -> None:
    rows = list(b.Store("rev_pairs").rows.values())
    kept = [r for r in rows if r["kept"]]
    print(f"kept {len(kept)}/{len(rows)}; dropped:", {w: sum(r['why'] == w for r in rows) for w in ("rating", "copyedit", "facts")})
    for r in kept:
        print(f"\n=== {r['title']} · {r['ctype']} · {r['generator']} · human {len(r['text'].split())}w, "
              f"draft {len(r['draft'].split())}w\nBRIEF: {r['brief']}\n--- DRAFT ---\n{r['draft'][:700]}\n--- HUMAN ---\n{r['text']}")


def assemble(only: str = "") -> None:
    """only='fixes' leaves the Wikibuku pairs out."""
    rng = random.Random(2026)
    v1 = [json.loads(line) for line in (b.HERE / "v1" / "sft" / "train_2364.jsonl").read_text().splitlines()]
    fixes = [json.loads(line) for line in (b.WORK / "human_fix.jsonl").read_text().splitlines()]
    rows, extra = list(v1), []
    for f in fixes:
        i = int(f["key"].split("-")[1])
        user = rows[i]["messages"][0]
        rows[i] = {"messages": [user, {"role": "assistant", "content": f["fixed"]}]}
        # second copy with a fresh instruction, so the repeat is not a verbatim duplicate
        extra.append({"messages": [{"role": "user", "content": b.make_prompt(rng, f["brief"], f["draft"])},
                                   {"role": "assistant", "content": f["fixed"]}]})
    pairs, per_story = [], {}
    for r in sorted(b.Store("rev_pairs").rows.values(), key=lambda r: r["key"]):
        if only != "fixes" and r["kept"] and r["overlap"] <= 0.2 and per_story.get(r["title"], 0) < MAX_PER_STORY:
            per_story[r["title"]] = per_story.get(r["title"], 0) + 1
            pairs.append(r)
    for p in pairs:
        extra.append({"messages": [{"role": "user", "content": b.make_prompt(rng, p["brief"], p["draft"])},
                                   {"role": "assistant", "content": p["text"]}]})
    rows += extra
    rng.shuffle(rows)
    out = b.HERE / "v3" / "sft" / f"train_{len(rows)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(fixes)} fixes (replaced + 1 extra copy), {len(pairs)} Wikibuku pairs -> {out} ({len(rows)} rows)")


if __name__ == "__main__":
    a.load_env()
    stage, *args = sys.argv[1:]
    {"fetch": fetch, "pairs": lambda n="20": pairs(int(n)), "show": show, "assemble": assemble}[stage](*args)
