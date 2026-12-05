"""Pull the real Indonesian writing samples (captions, taglines, ad copy, headlines, dialog, leads) out of collected pages.

Usage: python3 extract.py   reads raw/pages.jsonl → examples.jsonl
Uses an open model on Nebius Token Factory. Only text quoted on the page is kept, with its source URL.
"""

import json
import os
import ssl
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE.parents[3] / ".env"  # repo root
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
NEBIUS = "https://api.tokenfactory.nebius.com/v1"
MODEL = "moonshotai/Kimi-K3"
MAX_CHARS = 12000

INSTRUCTIONS = """You extract REAL examples of Indonesian writing from a web page, for a study of natural Indonesian style.

Keep only text that the page shows as an actual example written by a brand, creator, account, ad, or media outlet:
social media captions or posts, replies by brand admins, taglines, slogans, ad scripts or dialog, product descriptions,
promo messages, headlines, news leads, press-release openings, short stories, essay passages.
For a news or essay page, also keep its headline and first paragraph as an editorial example.

Do NOT keep: the article's own explanations about copywriting, SEO filler, navigation, comments by random users,
anything you write or paraphrase yourself, or text that is not Indonesian.

Copy each example VERBATIM. Return JSON only:
{"examples": [{"text": "...", "kind": "caption|tweet|reply|tagline|ad_script|dialog|product_description|promo_message|headline|news_lead|press_release|story|essay|email|other",
"source": "brand, account or outlet name if stated, else empty", "register": "formal|neutral|casual|slang"}]}
Return {"examples": []} if there are none."""


def load_env(path: Path) -> None:
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def extract(page: dict, api_key: str) -> list[dict]:
    body = {
        "model": MODEL,
        "temperature": 0,
        "max_tokens": 8000,  # the model reasons before answering, so leave room for both
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"URL: {page['url']}\nTITLE: {page['title']}\n\n{page['markdown'][:MAX_CHARS]}"},
        ],
    }
    request = urllib.request.Request(
        f"{NEBIUS}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300, context=SSL_CONTEXT) as response:
            choice = json.load(response)["choices"][0]
        content = choice["message"].get("content")
        if not content:
            print(f"  ! {page['url']}: empty answer (finish_reason={choice.get('finish_reason')})")
            return []
        examples = json.loads(content).get("examples", [])
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, AttributeError) as error:
        print(f"  ! {page['url']}: {type(error).__name__} {str(error)[:120]}")
        return []
    # Keep an example only if it really appears on the page, so nothing paraphrased slips in
    return [
        {**e, "capability": page["capability"], "url": page["url"]}
        for e in examples
        if isinstance(e, dict) and e.get("text") and e["text"].strip()[:40] in page["markdown"]
    ]


def main(pages_file: str = "raw/pages.jsonl", out_file: str = "examples.jsonl") -> None:
    load_env(ENV_FILE)
    api_key = os.environ["NEBIUS_API_KEY"]
    pages = [json.loads(line) for line in (HERE / pages_file).read_text().splitlines()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        batches = list(pool.map(lambda p: extract(p, api_key), pages))
    seen, rows = set(), []
    for batch in batches:
        for e in batch:
            key = e["text"].strip()
            if key not in seen:
                seen.add(key)
                rows.append(e)
    out = HERE / out_file
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    by_cap = {}
    for r in rows:
        by_cap[r["capability"]] = by_cap.get(r["capability"], 0) + 1
    print(f"{len(rows)} verbatim examples from {len(pages)} pages → {out.name}  {by_cap}")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])
