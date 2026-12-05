"""Crawl A, round 2: a bigger study-only corpus of real, well-written Indonesian brand, creator and media text.

Focus: pages that QUOTE real posts (viral admin replies, campaigns), high-quality casual essays, real product copy.
Never published; used for the style guide, the AI-isme list and the target quality filter.
Usage (from tutur/experiments/style-corpus/): ../../.venv/bin/python collect2.py → raw/pages2.jsonl
Budget: about 40 queries × (2 + 8) credits ≈ 400 credits.
"""

import json
import os
import time
from pathlib import Path

import collect

HERE = Path(__file__).resolve().parent
RESULTS_PER_QUERY = 8

QUERIES = {
    "social_media": [
        "cuitan admin twitter brand Indonesia viral kocak dibahas netizen",
        "balasan admin akun brand lokal di media sosial yang viral",
        "caption instagram brand lokal yang dipuji netizen relate",
        "konten media sosial Gojek Tokopedia Shopee viral copywriting dibahas",
        "admin Indomie Kopi Kenangan Fore twitter jawab netizen kocak",
        "postingan Threads viral orang Indonesia tentang kerja dan hidup",
        "caption Instagram kreator lokal yang relate dan jujur",
        "contoh konten TikTok brand Indonesia yang viral naskah",
    ],
    "story_script": [
        "naskah iklan Ramadan brand Indonesia yang bikin nangis dialog",
        "dialog iklan televisi Indonesia legendaris kutipan",
        "skrip web series Indonesia dialog sehari-hari",
        "cerpen Indonesia gaya bahasa sehari-hari dialog natural",
        "naskah film pendek Indonesia dialog keluarga",
        "monolog stand up comedy Indonesia transkrip",
    ],
    "ad_copy": [
        "copywriting iklan Indonesia terbaik analisis contoh kalimat",
        "kampanye iklan brand lokal Indonesia tagline kreatif dibahas",
        "deskripsi produk UMKM lokal yang menjual contoh nyata",
        "iklan cetak Indonesia klasik copy terbaik",
        "Citra Pariwara pemenang copywriting iklan",
        "slogan iklan Indonesia ikonik sepanjang masa dan artinya",
        "copywriting promo e-commerce Indonesia yang efektif contoh nyata",
    ],
    "casual_codeswitch": [
        "Terminal Mojok esai pengalaman sehari-hari",
        "Mojok esai anak muda kerja gaji Jakarta",
        "esai santai bahasa Indonesia sehari-hari tentang perantauan",
        "tulisan blog personal Indonesia gaya santai pengalaman",
        "thread twitter Indonesia panjang cerita pengalaman viral",
        "bahasa gaul anak Jaksel contoh kalimat which is literally",
        "obrolan grup WhatsApp keluarga Indonesia lucu contoh",
    ],
    "editorial": [
        "Tirto.id laporan mendalam gaya penulisan",
        "Narasi newsroom artikel feature",
        "Kompas feature human interest cerita",
        "Project Multatuli liputan feature",
        "Detik hot news judul artikel hiburan",
        "Kumparan artikel lifestyle gaya bahasa",
        "IDN Times artikel tips gaya bahasa santai",
        "Magdalene artikel opini Indonesia",
        "Vice Indonesia artikel gaya bahasa",
        "The Conversation Indonesia artikel analisis",
    ],
}


def main() -> None:
    collect.load_env(collect.ENV_FILE)
    api_key = os.environ["FIRECRAWL_API_KEY"]
    collect.RESULTS_PER_QUERY = RESULTS_PER_QUERY
    old = {json.loads(l)["url"] for l in (HERE / "raw" / "pages.jsonl").read_text().splitlines()}
    out = HERE / "raw" / "pages2.jsonl"
    seen, kept = set(old), 0
    with out.open("w") as f:
        for capability, queries in QUERIES.items():
            for query in queries:
                results = collect.search(query, api_key)
                for r in results:
                    url = r.get("url") or r.get("metadata", {}).get("sourceURL")
                    markdown = (r.get("markdown") or "")[: collect.MAX_CHARS_PER_PAGE]
                    if not url or url in seen or len(markdown) < 300:
                        continue
                    seen.add(url)
                    kept += 1
                    f.write(json.dumps({"capability": capability, "query": query, "url": url,
                                        "title": r.get("title", ""), "markdown": markdown}, ensure_ascii=False) + "\n")
                print(f"{capability:18s} {len(results)} results  {query}", flush=True)
                time.sleep(collect.SECONDS_BETWEEN_SEARCHES)
    print(f"kept {kept} new pages → {out}")


if __name__ == "__main__":
    main()
