"""Collect public web pages that show real Indonesian brand, creator and media writing (style study only, never published).

Usage: python3 collect.py   → raw/pages.jsonl (url, title, query, capability, markdown)
Costs Firecrawl credits: 2 per search + 1 per scraped page (about 7 per query here).
"""

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

import certifi

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE.parents[3] / ".env"  # repo root
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
RESULTS_PER_QUERY = 5
SECONDS_BETWEEN_SEARCHES = 7  # Free-plan limit: 10 searches per minute
MAX_CHARS_PER_PAGE = 20000

QUERIES = {
    "social_media": [
        "contoh caption Instagram brand lokal Indonesia paling kreatif",
        "copywriting Tokopedia media sosial kocak viral",
        "twitter Indomie balasan admin lucu viral",
        "caption Instagram Kopi Kenangan copywriting",
        "admin Gojek twitter copywriting kampanye",
        "caption Instagram Erigo Somethinc brand lokal",
        "contoh thread Threads viral bahasa Indonesia santai",
    ],
    "story_script": [
        "naskah iklan Gojek cerita keluarga",
        "iklan Ramadan Tokopedia cerita mudik",
        "contoh naskah microdrama vertikal Indonesia dialog",
        "cerpen mudik kereta malam takbiran",
    ],
    "ad_copy": [
        "tagline brand Indonesia terbaik sepanjang masa",
        "contoh deskripsi produk sambal di Tokopedia",
        "contoh teks broadcast WhatsApp promo bisnis",
        "copywriting promo 12.12 brand lokal",
        "Traveloka tiket.com kampanye iklan copywriting",
    ],
    "casual_codeswitch": [
        "Mojok esai santai bahasa sehari-hari",
        "bahasa anak Jaksel which is literally contoh percakapan",
        "IDN Times artikel gaul bahasa santai tips gajian",
        "Narasi konten media sosial gaya bahasa anak muda",
    ],
    "editorial": [
        "kumparan berita banjir Jakarta Utara",
        "Tirto artikel jurnalisme gaya penulisan",
        "detik siaran pers peluncuran program beasiswa",
        "IDN Times judul artikel konser sold out band indie",
        "contoh email formal ke klien permintaan maaf keterlambatan",
    ],
}


def load_env(path: Path) -> None:
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def search(query: str, api_key: str) -> list[dict]:
    body = {
        "query": query,
        "limit": RESULTS_PER_QUERY,
        "location": "Indonesia",
        "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True},
    }
    request = urllib.request.Request(
        "https://api.firecrawl.dev/v2/search",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120, context=SSL_CONTEXT) as response:
                data = json.load(response)
            return data.get("data", {}).get("web", [])
        except urllib.error.HTTPError as error:
            if error.code == 429 and attempt < 2:
                time.sleep(30)
                continue
            print(f"  ! {query!r}: HTTP {error.code} {error.read().decode()[:200]}")
            return []
    return []


def main() -> None:
    load_env(ENV_FILE)
    api_key = os.environ["FIRECRAWL_API_KEY"]
    out = HERE / "raw" / "pages.jsonl"
    out.parent.mkdir(exist_ok=True)
    seen, kept = set(), 0
    with out.open("w") as f:
        for capability, queries in QUERIES.items():
            for query in queries:
                results = search(query, api_key)
                for r in results:
                    url = r.get("url") or r.get("metadata", {}).get("sourceURL")
                    markdown = (r.get("markdown") or "")[:MAX_CHARS_PER_PAGE]
                    if not url or url in seen or len(markdown) < 300:
                        continue
                    seen.add(url)
                    kept += 1
                    f.write(json.dumps({"capability": capability, "query": query, "url": url,
                                        "title": r.get("title", ""), "markdown": markdown}, ensure_ascii=False) + "\n")
                print(f"{capability:18s} {len(results)} results  {query}")
                time.sleep(SECONDS_BETWEEN_SEARCHES)
    print(f"kept {kept} pages → {out}")


if __name__ == "__main__":
    main()
