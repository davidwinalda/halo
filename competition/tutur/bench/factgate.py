"""Rule-based fact gate: the hard facts a request names (numbers, prices, dates, @handles, #tags, links, quoted proper
names) and which of them an answer leaves out. No model calls, so it can run on every candidate at answer time."""

import re

NUMBER = re.compile(r"\d[\d.,:/-]*\d|\d")
HANDLE = re.compile(r"@[A-Za-z0-9_.]+")
HASHTAG = re.compile(r"#[A-Za-z0-9_]+")
LINK = re.compile(r"(?:https?://)?(?:www\.)?[\w-]+(?:\.[\w-]+)*\.(?:com|id|co\.id|net|org|io|ly|me|app)(?:/[\w./?=&%-]*)?", re.I)
QUOTED = re.compile(r"[\"'“”‘’]([^\"'“”‘’\n]{2,40})[\"'“”‘’]")


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def facts(brief: str, draft: str = "") -> dict:
    """Hard facts to keep, by kind. Numbers (2+ digits), tags and quoted proper names come from the brief; handles and
    links also from the draft. Numbers are digit strings, so 189.000
    matches 189000; names are matched without spaces or punctuation, so 'Gadget Kita' matches 'GadgetKita'."""
    source = brief + "\n" + draft
    nums = {_digits(n) for n in NUMBER.findall(brief)}  # draft numbers are mostly timings and list markers
    return {
        "numbers": sorted(n for n in nums if len(n) >= 2),
        "handles": sorted({h.rstrip(".").lower() for h in HANDLE.findall(source)}),
        "tags": sorted({t.lower() for t in HASHTAG.findall(brief)}),
        "links": sorted({l.lower().rstrip("/.") for l in LINK.findall(source)}),
        "names": sorted({q.strip() for q in QUOTED.findall(brief) if q.strip()[:1].isupper() and len(q.split()) <= 5}),
    }


def missing(brief: str, answer: str, draft: str = "") -> list[str]:
    """The hard facts of brief (and draft) that the answer does not contain."""
    f = facts(brief, draft)
    low, flat = answer.lower(), _squash(answer)
    answer_digits = {_digits(n) for n in NUMBER.findall(answer)}
    for m in re.finditer(r"(\d[\d.,]*)\s*(rb|ribu|k)\b", low):  # 25rb / 25 ribu / 25k carry 25000
        answer_digits.add(_digits(m.group(1)) + "000")
    for m in re.finditer(r"(\d+)[.,]?(\d*)\s*(jt|juta)\b", low):
        answer_digits.add(m.group(1) + (m.group(2) + "000000")[:6])
    all_digits = _digits(answer)
    out = [n for n in f["numbers"] if n not in answer_digits and n not in all_digits]
    out += [h for h in f["handles"] if h not in low]
    out += [t for t in f["tags"] if t not in low]
    out += [l for l in f["links"] if _squash(l.split("//")[-1].replace("www.", "")) not in flat]
    out += [q for q in f["names"] if _squash(q) not in flat]
    return out
