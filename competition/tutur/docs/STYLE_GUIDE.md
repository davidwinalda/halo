# tutur. — Style guide and Indonesian AI-taste taxonomy (v0)

Status: draft v0, 2026-12-05 · Built from measured data, to be refreshed after the large draft
generation (Dec 6). Used for: generating natural targets (source B), the AI-isme detector, the judge
rubric, White Circle policies (GRPO reward), and the TuturBench report.

Data behind v0 (`experiments/`):
- AI text: 240 texts from 7 models across ~40 briefs (pilot, editor tests, AI-ify drafts)
- Human text: 2,314 verbatim examples (study corpus, never published) + 3,000 r/indonesia comments
  (CC-BY) + 3,000 Tokopedia reviews (Apache-2.0)
- Phrase ratios: `aitaste_phrases.json` (phrases used by AI across ≥ 6 topics, ≥ 6× more than humans)

## 1. Taxonomy: "rasa AI" in Indonesian (T1–T10)

Mapped to the LAMP taxonomy (Chakrabarty et al. 2024) where it applies.

| ID | Habit | Examples (from our measured AI text) | How we detect it | LAMP |
|---|---|---|---|---|
| T1 | **Assistant framing** | "Tentu, ini…", "Berikut beberapa…" (151× human), "Semoga membantu!" | Regex / phrase list | — |
| T2 | **Menu and versions** instead of one answer | "Opsi 1 / Opsi 2" (93×), "versi yang lebih singkat" (97×), "pilih yang paling cocok" (81×) | Regex / phrase list | — |
| T3 | **Format overload** | Bold headers and numbered lists in a caption or a forum comment; emoji or hashtag walls | Regex + per-type stats | — |
| T4 | **Brochure clichés** | "Nikmati sensasi…", "tak terlupakan", "dengan bangga" (66×), "kualitas terbaik", "Kenikmatan Tanpa Batas" | Phrase list (refreshed from data) | Clichés, purple prose |
| T5 | **Over-explaining** | Restating the brief, explaining emotions instead of showing them, motivational tails ("Jangan pernah menyerah!") | Judge + White Circle policy | Unnecessary exposition, lack of specificity |
| T6 | **Translated rhythm** | "fokus pada" (55×), "memainkan peran penting", "tidak hanya… tetapi juga…", relative "di mana" | Phrase list + judge | Poor sentence structure |
| T7 | **Register mismatch** | "Anda" in a casual caption; forced slang ("guys" 11×, "vibe" 22×); mixing gue/aku/saya | Rules + judge | Awkward word choice |
| T8 | **Odd collocations and invented words** | "ngemil ketenangan", "di-berlakuan ulang" | Judge + White Circle policy | Awkward word choice |
| T9 | **Length inflation** | 112-word median for short-form tasks vs 8 for a real caption | Deterministic, per content type (table below) | — |
| T10 | **Meaning errors** | Misreading "terserah"; adding facts, prices or claims the draft didn't have | Meaning-kept check + judge | — |

T1–T3 and T9 are surface habits: prompting already fixes most of them (R1). **T4–T8 and T10 are
the deep habits TuturLM must fix.** They are the core of the judge rubric and the White Circle policies.

## 2. What real Indonesian writing looks like (measured, study corpus)

| Kind | n | Median words | p90 words | Emoji | Hashtag | "!" | Casual/slang |
|---|---|---|---|---|---|---|---|
| Caption | 416 | 8 | 21 | 6% | 4% | 12% | 63% |
| Tagline | 266 | 4 | 7 | 0% | 3% | 8% | 58% |
| Headline | 761 | 10 | 13 | 0% | 0% | 7% | 21% |
| Promo message | 145 | 12 | 50 | 7% | 2% | 46% | 43% |
| Product description | 66 | 14 | 52 | 0% | 2% | 21% | 9% |
| Dialog | 172 | 14 | 61 | 0% | 0% | 16% | 81% |
| Ad script | 22 | 8 | 42 | 0% | 0% | 41% | 55% |
| News lead | 184 | 22 | 44 | 0% | 1% | 4% | 10% |
| Press release | 32 | 26 | 54 | 0% | 0% | 3% | 0% |
| Essay | 95 | 41 | 87 | 1% | 0% | 1% | 36% |

Caveat: some examples come from articles quoting part of a post, so true lengths may be a bit longer.
Casual reference text (r/indonesia, Tokopedia) is short too: median 12 and 8 words.

## 3. Writing rules for natural targets (v0)

1. **One answer.** No preamble, no options, no closing offer. (T1, T2)
2. **Short-form stays short.** Aim for the median above, never above p90 unless the brief asks. (T9)
3. **Plain text in casual and social formats.** No bold, headers or numbered lists; at most 1–2 emoji
   when the platform fits; hashtags only if the brief or draft had them. (T3)
4. **Concrete over generic.** A specific, ordinary detail ("tempat duduk di pojokan") beats an adjective
   ("suasana yang nyaman"). (T4, T5)
5. **Show, don't explain.** In dialog and scripts, emotion comes through what people say and do. (T5)
6. **Write Indonesian, not translated English.** Prefer natural word order; avoid "fokus pada",
   "memainkan peran penting", "tidak hanya… tetapi juga" unless the register is formal. (T6)
7. **Keep the register the brief asks for.** Casual = kamu/aku or gue/lo, used consistently; professional
   = Anda/Bapak/Ibu, without stiffness; never force slang. (T7)
8. **Keep every fact, name, number, price and call to action.** Add nothing. (T10)
9. **If the draft is already natural, change as little as possible.** (don't-break-good-text)

## 4. Next refresh
After the Dec 6 draft generation (thousands of AI drafts across 10 types × 10 industries): rerun the
phrase analysis for T4/T6 lists, check rules against David's spot-check, and freeze v1 together with TuturBench.
