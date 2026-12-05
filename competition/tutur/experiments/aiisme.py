"""AI-isme detector v0: counts habits that make Indonesian text read as written by an AI assistant.

Deterministic, no model calls. score(text, max_words=None) returns per-flag booleans and a 0..1 score
(share of flags raised; lower is more natural). v0 is a research prototype, to be frozen before TuturBench.
"""

import re

ASSISTANT_OPENER = re.compile(
    r"^\s*(berikut( ini)?|tentu(lah| saja)?[,!]?|baik[,!]|oke[,!]|siap[,!]|wah,? pertanyaan|here (is|are)|sure[,!])",
    re.I,
)
MARKDOWN = re.compile(r"(\*\*[^*]+\*\*|^#{1,6} |^\s*[-*•] |^\s*\d+[.)] )", re.M)
MENU = re.compile(r"\b(opsi|pilihan|alternatif|versi)\s*(\d+|[a-c]\b|lain)|\bkalau mau versi\b", re.I)
CLICHES = [
    "nikmati sensasi", "sensasi", "tak terlupakan", "tidak terlupakan", "tanpa batas", "jangan lewatkan",
    "wujudkan", "kenikmatan", "pengalaman yang", "dijamin", "kualitas terbaik", "harga terjangkau",
    "jangan pernah menyerah", "tahukah kamu", "di era digital", "tidak hanya", "namun demikian",
    "oleh karena itu", "dengan demikian", "solusi terbaik", "siap menemani", "mood booster",
]
CLOSER = re.compile(r"(semoga (bermanfaat|membantu)|ada yang (bisa|ingin) .{0,20}(bantu|tanyakan)|jangan ragu untuk)", re.I)
ENGLISH_WORDS = re.compile(
    r"\b(the|and|you|your|this|that|with|for|are|is|of|to|in|it|be|here|some|caption|captions)\b", re.I
)
FLAGS = ("assistant_opener", "markdown", "menu", "cliche", "assistant_closer", "english_heavy", "too_long")


def score(text: str, max_words: int | None = None) -> dict:
    words = text.split()
    n = max(len(words), 1)
    hits = [c for c in CLICHES if c in text.lower()]
    flags = {
        "assistant_opener": bool(ASSISTANT_OPENER.search(text)),
        "markdown": bool(MARKDOWN.search(text)),
        "menu": bool(MENU.search(text)),
        "cliche": bool(hits),
        "assistant_closer": bool(CLOSER.search(text)),
        "english_heavy": len(ENGLISH_WORDS.findall(text)) / n > 0.15,
        "too_long": max_words is not None and len(words) > max_words,
    }
    return {
        "score": round(sum(flags.values()) / len(FLAGS), 3),
        "flags": flags,
        "cliches": hits,
        "words": len(words),
    }
