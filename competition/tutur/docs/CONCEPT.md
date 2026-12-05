# tutur. — Concept: Tutur Penyunting

> **Bahasa yang terasa dekat.**
> Any AI can write Indonesian. Tutur makes it sound like an Indonesian wrote it.

Status: decided 2026-12-05 · Replaces the "writer" framing in PLAN.md · Living document

## 1. Problem statement

Indonesian creators and marketers already draft content with large AI models. The output
reads as "AI": assistant framing, markdown menus, brochure clichés, translated-English rhythm
and missed social subtext. Fixing it by hand is the slow last mile of every AI-assisted post.
Small open models, the ones people can run locally and cheaply, are even worse at it.

Evidence (our pilot, 80 answers from 4 small open models on 20 Indonesian creative prompts,
Dec 3–4, `experiments/model-compare/`):

| Pattern | Rate |
|---|---|
| Markdown (bold/headers/lists) even for a single caption | 74% |
| Assistant opener ("Berikut beberapa pilihan…", "Tentu, ini…") | 46% |
| Brochure clichés ("Kenikmatan Tanpa Batas", "sensasi", "tak terlupakan") | 28% |
| Menu of options instead of one answer | 24% |
| Median length of short-form answers (caption/tagline/headline) | 112 words |

Plus cultural misreads (e.g. "terserah" explained as "everyone can choose for themselves").

Research findings (Dec 4–5, `experiments/`):
- Prompting fixes the surface: base Qwen3-4B told to edit cuts AI-isme 0.39 → 0.09 (Kimi-K3: 0.08),
  but keeps the deeper AI taste: odd phrases ("ngemil ketenangan"), brochure clichés (23% of edits),
  invented words, numbered lists in casual comments.
- The best judges (Kimi-K3, DeepSeek-V4.1, asked "which did a human write?") still spot the prompted
  edit vs the real human text 18/20 times → the gap is real.
- Generic LLM judges are unreliable here: gpt-oss-120b asked "which is more natural?" preferred the
  raw AI draft over real human text 14/20, and picked the human text in 1/20 pairs.
- Human-written ≠ natural: a native rater (David) preferred the AI edit in 8/20 pairs, mostly where
  the human text was careless (typos, hashtag walls). The target is good native writing, not any human text.

## 2. Solution

**TuturLM**: a small model (Qwen3-4B, post-trained with Halo) that rewrites an AI-sounding,
stiff or translated Indonesian draft into natural Indonesian, while keeping its meaning,
facts and requested format. It works after any model (ChatGPT, Gemini, Claude, open models)
and runs locally.

    draft (any AI) ──► TuturLM ──► natural Indonesian, same meaning
    "Nikmati sensasi kopi berkualitas      "Kadang yang dibutuhin cuma kopi enak,
     dengan suasana yang nyaman dan         tempat duduk di pojokan, dan satu jam
     pengalaman yang tak terlupakan!"       tanpa ditanyain kerjaan."

Input: the draft + optional context (platform, audience, tone, length limit).
Output: only the rewritten text. No preamble, no menu, no markdown unless asked.

Design principle: a small specialist that repairs a generalist's output
(cf. Vercel v0 composite models), instead of competing with big models at writing.

TuturLM removes the AI taste that prompting leaves behind: odd collocations, brochure clichés,
unnecessary exposition, translated rhythm, list structure in casual text. It keeps meaning and facts,
and doesn't overshoot (good text stays almost unchanged).
Positioning: a quality editor for natural Indonesian. Not a tool to evade AI detectors; we never
optimize against detectors.

## 3. What makes it different

1. An **editor, not a writer**. It sits after any model, so it's useful with the tools people already use.
2. **Real human writing as the target**, not AI writing (see 4.1).
3. **Objective, countable metrics** for "sounds like AI", not only a subjective judge.
4. **"Don't break good text" test**: natural human text must come back almost unchanged.
5. **Fresh test items on demand**: new drafts can be generated from any model at any time.

## 4. TuturData — how we build training pairs

### 4.1 Key idea: "AI-ify" real human writing (reverse pairs)
Take real, natural Indonesian written by people → ask a model to rewrite it the way an
AI assistant would (stiff, brochure, menu, markdown, translated rhythm) → train TuturLM to go back.

    real human text (target)  ──AI-ify──►  stiff draft (input)
    TuturLM learns: stiff draft ──► real human text

So the target is genuinely native writing, not an AI's idea of natural Indonesian.

Method, validated in R3 ("via brief"): real human text → a model writes the brief behind it
(facts + target length) → a different model answers the brief like an assistant → pair
(AI draft → human text). Briefs fix length and content, so drafts don't add points.

Quality filter on human targets: drop typo-heavy, hashtag-wall and careless texts; calibrate the
filter on David's labels; David reviews a sample.

### 4.2 Sources

| Source | License | Use |
|---|---|---|
| r/indonesia comments (jonathanjordan21/reddit-id-sarcasm-enriched) | CC-BY-4.0 | Published targets (casual, code-switching) |
| Tokopedia reviews 2019 (farhamu/tokopedia-product-reviews-2019) | Apache-2.0 | Published targets (everyday voice) |
| Indonesian Wikipedia | CC-BY-SA | Formal/editorial targets, if needed |
| Gold examples written/reviewed by David + Claude | Ours | Captions, ads, scripts (no open source exists) |
| IndoPref (522 prompts, 4,099 native annotations) | CC-BY-4.0 | Judge calibration on native taste |
| Style corpus: 2,314 verbatim examples (Mojok, Tirto, kumparan, brands…) | Copyrighted | Study only: style guide, AI-isme list, quality bar. Never published |
| Instagram captions (AzrilFahmiardi) | Research / non-commercial | Internal evaluation only, not in published TuturData |
| Informal↔formal corpus (ir-nlp-csui) | No license | Not used |
| indo-informal (lesserfield) | MIT, but AI-generated | Not a target; possible negative example |

Drafts come from several generators (Nebius, Mistral, Baseten, OpenAI) to spread the watermark effect.

Only sources whose license allows redistribution go into the **published** TuturData.
No employer (MNC) data. References: `docs/research/reference-dataset-*.md`.

### 4.3 Formats
- **SFT:** (instruction + context + draft) → rewrite
- **DPO:** chosen = natural rewrite · rejected = the stiff draft itself, or the base model's weaker rewrite
- Target size: ~150 gold + 2,000–3,000 filtered pairs, across the 5 content types
  (social media, story/script, ad copy, casual chat with code-switching, editorial)

## 5. TuturBench — how we prove it works

Frozen before training. Built from briefs, generator models and human texts kept out of training.

**Main score:** blind native-speaker preference (David + friends + Toloka), A/B positions balanced,
TuturLM vs prompted base Qwen3-4B (E0-P).
**AI-fingerprint score:** Kimi-K3 + DeepSeek-V4.1 asked "which did a human write?" (18/20 on R6).
**Judge calibration** is reported in the writeup: each judge's agreement with native labels (best ≈ 69%).
Not used: gpt-oss-120b with the "more natural?" question (1/20 on R6).

| # | Test | Type | Measures |
|---|---|---|---|
| 1 | **AI-isme score** | Deterministic script | Markdown in short-form, assistant openers, menus, cliché list, length vs limit, English leakage |
| 2 | **Meaning kept** | Script + judge | Names, numbers, prices and CTA preserved; no invented facts |
| 3 | **Naturalness** | Pairwise LLM judge, order swapped | TuturLM vs base Qwen3-4B (same rewrite prompt) vs input |
| 4 | **Don't break good text** | Script + judge | Human-written natural text → minimal edits |
| 5 | **Unseen generators** | All of the above | Drafts from a model never used in training |
| 6 | **General check** | Small standard sets | No drop in instruction following / knowledge |
| 7 | **Blind human A/B** | Native speakers (friends + Toloka) | Which version sounds more Indonesian |

One command: `<eval cmd> --model <id> --seed <n>` → JSON. Run × 3 seeds.

## 6. Experiments

| ID | Setup | Question |
|---|---|---|
| E0 | Base Qwen3-4B + best rewrite prompt | Can prompting alone fix it? (honest baseline) |
| E0+ | Large model (e.g. Kimi-K3) + same prompt | Reference ceiling |
| E1 | SFT (LoRA) on TuturData | Does targeted data fix it? |
| E2 | SFT + DPO | Does preference training remove the remaining AI-isms? |
| E3 | + GRPO, White Circle policies (our Indonesian AI-taste taxonomy) + meaning-kept reward | Core (White Circle best-use is nearly empty) |

DPO only lightly and with diversity checks: Antislop (2025) found DPO lowered writing quality and variety.

## 7. Partners (meaningful use only)

| Partner | Role |
|---|---|
| Modal | All Halo training and eval runs |
| Nebius Token Factory | AI-ify step and forward drafts with large open models |
| OpenRouter | Judge for naturalness and meaning-kept |
| White Circle | Policies ("assistant framing in a caption", "translated rhythm") as RL reward + data audit |
| Firecrawl / Tavily | Style corpus for the style guide and AI-isme list |
| Lovable / HF Space | Tutur Studio: paste a draft → Tutur version, AI-isms highlighted |
| Hugging Face | TuturLM + TuturData hosting |

## 8. Timeline (WIB)

**Deadline extended to Dec 13** — Discord #announcements, Thu Dec 4 02:11 WIB:
"due to a few troubles around credit issuances we're extending the competition deadline to
Dec 13th". The organizers' stats chart also says "day 3 of 13". No time of day was given;
the written rules (README, AGENTS.md, manifest template) still say Dec 10 and have not been
updated yet. If the old 11:59 PM CET carries over, the cutoff is **Sun Dec 14, 05:59 WIB**;
the earliest possible reading is Sat Dec 13, 06:00 WIB. **Our target: Fri Dec 12, 20:00 WIB**,
safe under every reading. Ask #support for the exact time.

| Day (WIB) | Goal |
|---|---|
| Fri Dec 5 | Style guide + AI-isme detector; 150 gold pairs (David reviews); Halo smoke test on Modal; TuturBench v0 + E0 baseline |
| Sat Dec 6 | Data pipeline (AI-ify reverse pairs + forward pairs) → 2–3k pairs |
| Sun Dec 7 | SFT v1 (E1) + evaluation |
| Mon Dec 8 | DPO (E2) + evaluation; data fixes from E1 errors |
| Tue Dec 9 | Light GRPO with White Circle reward (E3) or buffer |
| Wed Dec 10 | Final eval × 3 seeds; blind human A/B (friends + Toloka) |
| Thu Dec 11 | Tutur Studio; writeup; model and dataset cards |
| Fri Dec 12 | Submit by 20:00 (buffer before the cutoff) |

Competition context (organizers' commit stats, Dec 4, day 3 of 13): post-training commits by
track: HuggingFace 43%, Gemma 20%, Inkling 16%, Mistral 8%, gpt-oss 5%, Meta 5%, Nemotron 3%,
White Circle best-use <1%. `ft-hf` is the most crowded track; White Circle best-use is almost empty.

## 9. Honest note vs the application
The application proposed a model that **writes** natural Indonesian content. After measuring
the real failure (assistant voice, not grammar), we narrowed it to a model that **edits** AI
drafts into natural Indonesian. Same goal (native, culturally relevant Indonesian), sharper
and more measurable focus. The writeup will say so.

## 10. Research basis
- Chakrabarty et al. 2024, *Can AI writing be salvaged?* (LAMP: 7-category AI-writing taxonomy, expert edits) — arXiv 2409.14509
- Paech et al. 2025, *Antislop* (slop >1,000× vs human; DPO hurts quality/diversity; FTPO) — arXiv 2510.15061
- Paneru 2026, *Please Make it Sound like Human* (AI-to-human style transfer; overshoot) — arXiv 2604.11687
- Chakravorty 2026, *InMyStyle* (0.5–7B LoRA rewriters are enough) — arXiv 2607.29238
- Vernikos et al. 2023, *Small LMs Improve Giants by Rewriting Their Outputs* (LMCor) — arXiv 2305.13514
- Li et al. 2023 *Humpback* (instruction backtranslation) — arXiv 2308.06259; *LongForm* reverse instructions — arXiv 2304.08460
- Judge reliability: arXiv 2509.26072, 2606.19544, 2608.18091; LitBench 2507.00769
- Gap: no Indonesian AI-to-human editor found (Firecrawl Research Index search, Dec 5).
Full list: `experiments/research/papers.jsonl`.

## 11. Paper goal
David's goal: turn this into a paper after the competition. Keep every experiment reproducible
(scripts, seeds, raw outputs in `experiments/`), and log negative results too (e.g. the R5 judge failure).

## 12. Coverage (approved Dec 5)

All six demo scenes are in scope: creator demo, don't-break-good-text, scripts/microdrama,
results page, developer use, X post.

Content types (10): social caption · social post/thread · ad copy/tagline/headline promo ·
product description · promo broadcast (WA/email) · dialog/microdrama/script · video narration ·
editorial (headline, lead, feature, press release) · professional (email, customer service) ·
casual chat/forum comment (code-switching).
Industries (10): F&B · fashion & beauty · e-commerce & retail · tech & fintech · travel & hospitality ·
health & wellness · education · media & entertainment · banking & finance · public service.
Registers (3): formal · neutral · casual/slang. Tutur keeps the register the brief asks for.

Training pairs (~2,500):
| Source | Covers | Pairs | Published |
|---|---|---|---|
| A. Real human text, reverse via brief (r/indonesia CC-BY, Tokopedia Apache) | casual, customer voice | ~900 | yes |
| B. Natural targets by a strong model, guided by style guide + real examples; gate: AI-fingerprint judges can't tell from human, AI-isme 0, David spot-checks 30 | types 1–9 × 10 industries | ~1,400 | yes |
| C. Gold set (David + Claude) | hard cases: scripts, culture, subtext | ~150 | yes |
| D. Don't-break-good-text (good text → same text) | all | ~100 | yes |

TuturBench: 200 items (10 types × 10 industries × 2, mixed registers), drafts from 2 generators unseen
in training, + 20 don't-break items; native preference on 100 pairs with balanced A/B positions.

Timeline (WIB): Sat 5 style guide + taxonomy + briefs + freeze bench + smoke test · Sun 6 data ·
Mon 7 SFT · Tue 8 GRPO (White Circle) · Wed 9 final eval + native raters · Thu 10 Studio + cards ·
Fri 11 writeup · Fri 12 submit by 20:00.
Budget caps: Nebius ≤ $90 · Mistral/Baseten/OpenAI ≤ $40 each · Modal ≤ $150 · White Circle ≤ $300 ·
Firecrawl ≤ 1,000 more credits.

## 13. Training infrastructure (approved Dec 5)
- SFT: Modal, 1 × H100 (Halo 1.3.0 image). Smoke test passed Dec 5: 30 steps in 23 s.
- White Circle RL: online GRPO on HuggingFace Jobs, 2 × H200 in one network group (vLLM rollout
  server + Halo trainer), about $10/hour from the HF credits. Halo has no Modal recipe for online GRPO.
- Backup: offline GRPO on Modal, completions scored with White Circle via `score_offline_grpo.py`.
- NVIDIA Brev ($100) not received yet; extra GPU time if it arrives.
