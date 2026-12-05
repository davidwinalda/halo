# tutur. — Halo Competition Plan

> **tutur.** — Native Indonesian Language Intelligence
> A small open-weight model that doesn't just speak Indonesian, but writes the way
> Indonesians actually communicate, tell stories and create content.

| Part | What it is |
|---|---|
| **TuturLM** | The post-trained open-weight small language model (trained with Halo) |
| **TuturBench** | Indonesian creative-writing benchmark (automated + human) |
| **TuturData** | Training dataset (licensed + native-written + synthetic) |
| **Tutur Studio** | Playground: base vs TuturLM side by side (HF Space / Lovable) |

Owner: David Winalda (solo = team lead) · Created: 2026-12-03 · Living document — update as we learn.

> ⚠️ **Direction changed on 2026-12-05 → see [CONCEPT.md](CONCEPT.md): "Tutur Penyunting".**
> TuturLM is now an **editor** that rewrites AI-sounding Indonesian drafts into natural Indonesian
> (meaning kept), not a writer from briefs. Where this plan and CONCEPT.md disagree
> (data, TuturBench, experiments, timeline), **CONCEPT.md wins**. Admin, credits, rules and
> submission steps below still apply.

---

## 0. Hard facts

| Item | Value | Source |
|---|---|---|
| Deadline | **Extended to Dec 13** (Discord #announcements, Dec 4 02:11 WIB). Time not stated; if 11:59 PM CET carries over = **Sun Dec 14, 05:59 WIB**. Written rules still say Dec 10 | Discord |
| Our target finish | **Fri Dec 12, 20:00 WIB** (safe under every reading) | our choice |
| The one rule | Everything runs on **Halo**. No Halo → no prize | Guide |
| Versions | **whitehalo 1.3.0 + Halo 1.3.0 only**. `pip install whitehalo`, never `halo` | Guide |
| Hardware | H100/H200/B200/B300/RTX 6000 PRO on x86_64 Linux. **Not on Mac** → Modal / NVIDIA Brev / HF Jobs | Compute |
| Size advice | Post-train models **under 30B params** or credits run out | Post-training |
| Late commits | Nothing after cutoff counts — checked on GitHub **and** HuggingFace | FAQ |
| Prompt injection | Manipulating reviewer agents = instant disqualification, no appeal | How to submit |

---

## 1. What we promised in the application (Nov 29) → how we deliver it

| Promise | Deliverable | Phase |
|---|---|---|
| Post-train an open-weight model with Halo for native Indonesian creative & media writing | **TuturLM** on HF (public at submission) | 5 |
| SFT, preference optimization, RL where feasible | SFT → DPO → GRPO + White Circle (light) | 5 |
| Licensed Indonesian content + native-speaker-authored examples + quality-controlled synthetic data | **TuturData** on HF with dataset card | 4 |
| Native-speaker preference data | Human-picked DPO pairs (part of TuturData) | 4 |
| Benchmark: naturalness, cultural relevance, creativity, tone, instruction following, factual consistency | **TuturBench** (code + data + one command) | 3 |
| Automated eval + blind human preference testing vs base | LLM-judge score + blind A/B study | 3, 6 |
| Reproducible post-training pipelines | Configs, seed, commands in public fork | 5, 8 |
| Technical report comparing before/after | Writeup (HF Space / Lovable) | 7 |
| Interactive demo | **Tutur Studio** | 7 |

Target capabilities (application wording):
1. Social media content and audience-specific communication
2. Creative storytelling and scriptwriting (short film, microdrama, TV/YouTube)
3. Advertising and commercial copywriting
4. Natural conversational Indonesian — informal expressions and code-switching
5. Editorial writing and professional media communication

Research question: *Can targeted post-training with Halo make a small open-weight model
write Indonesian that native speakers prefer — natural, culturally relevant, right tone —
without losing its general abilities?*

---

## 2. Model & tracks

### Base model: small language model (SLM)

Checked against Halo's `competition` branch example configs (Dec 3):

| Model | Track | Halo examples available | GPUs | Verdict |
|---|---|---|---|---|
| **Qwen3-4B-Instruct-2507** | **`ft-hf`** | SFT (LoRA / QLoRA / full), online GRPO, **GRPO + White Circle** | **1 GPU** (LoRA peak ~25 GiB) | ✅ **Default** |
| Qwen3.5-9B | `ft-hf` | DPO, KTO, SMPO, reward model | 1 node | Fallback (bigger) |
| Ministral 3 8B | `ft-mistral` | SFT full, DPO, SMPO, offline GRPO | 8 GPUs in their tests | Fallback, only if organizers confirm it counts for ft-mistral |
| Gemma 4 26B-A4B | `ft-gemma` | SFT, DPO, GRPO | 1 node | Not an SLM |
| gpt-oss-20b | `ft-gpt-oss` | SFT example = 2 nodes × 8 GPUs | 16 GPUs | ❌ Not feasible on our budget |

Consistency with application: gpt-oss was the primary choice, and **Gemma or HuggingFace
post-training were the stated alternatives**. We use the HF alternative because gpt-oss
needs ~16 GPUs for SFT. To mention briefly and honestly in the writeup.

Open check (Phase 2): no Qwen3-4B-specific DPO example exists; Halo's DPO script is generic
— confirm it runs before relying on it.

### Tracks

| Type | Track | Status |
|---|---|---|
| **Main** | **`ft-hf`** — Best HuggingFace post-training (Qwen3-4B) | default |
| Best-use | **Modal** — training GPUs | planned |
| Best-use | **Nebius Token Factory** — synthetic data, base-vs-tuned comparison | planned |
| Best-use | **OpenRouter** — judge | planned |
| Best-use | **Firecrawl** — real Indonesian web text | planned |
| Best-use | **White Circle** — naturalness policies as RL reward + offline scoring | planned (light) |
| Best-use | Lovable — Tutur Studio / writeup | if codes get fixed |
| Best-use | Baseten / Meta | only if actually used |
| Auto | AWS Best overall project — needs our **trajectories** | automatic |

A best-use track counts only if the platform appears in **3 places**: writeup
"Platforms used" table + `partner_tracks` in the manifest + section 6 (partner).
Only list platforms we used meaningfully.

---

## 3. How post-training is judged — design everything around this

| Criterion | Points | What it means for us |
|---|---|---|
| Objective result (our eval + fresh items, measured by them) | 35 | TuturBench must re-run with **one command** and match our numbers within noise over **3 seeds** |
| Usefulness | 20 | Real use cases: socmed posts, scripts, ad copy for Indonesian audiences |
| Data & evals make sense and drive the result | 20 | Clean, documented TuturData; they read **100 random rows** |
| Writeup | 25 | Clear, honest, **no AI slop**; before/after; real applications tried |

Their process: (1) rerun our eval on base + ours, 3 seeds → (2) **fresh items** from our
generator → (3) **contamination check** train vs eval → (4) **general check**
(instruction following, knowledge, math, tool use; big drop = disqualified) →
(5) read 100 training rows → (6) measure any efficiency claims →
(7) top 5: **retrain from our recipe + seed**.

Their rerun environment: public Halo image · sandbox, internet **download only**
(uploads only to partner services → OpenRouter/Nebius/OpenAI judge is OK) ·
**30-minute limit** for everything except retraining and evaluation.

---

## 4. Credits → what we use them for

Source: each partner page under Credits (re-read Dec 3).

| Partner | Amount | Our use in tutur. | Phase | Key limits |
|---|---|---|---|---|
| **Modal** | $200 ✅ (redeemed Dec 4; workspace `davidwinalda94`) | **Main training GPUs** (SFT, DPO, GRPO); generating TuturBench answers | 2, 5, 6 | H100 ≈ $3.95/h → ~50 GPU-h. Card required. Set **workspace budget**. Max 8 GPUs/container |
| **HuggingFace** | 150 credits ✅ | **Required hosting** for TuturLM + TuturData; Tutur Studio Space | 4, 5, 7 | H200 $5/h, RTX 6000 PRO $2.75/h. **HF Jobs need Pro plan.** GPU Spaces may need PRO; set sleep time. Credits expire |
| **Nebius Token Factory** | $100 ✅ (+$50 Builders) | **Bulk synthetic data** with large open models; base-vs-tuned comparison | 4, 6 | Promo codes expire. Watch rate limits |
| **Mistral** | $100 + 2 months Pro ✅ (Dec 3) | Indonesian data generation/labelling; Vibe coding agent | 4 | Zero balance → HTTP 402. Credits don't raise rate limits |
| **OpenAI** | $100 ✅ | Strong **judge** for TuturBench; labelling; Codex | 3, 6 | Credits are per organization. Expire ~1 year |
| **OpenRouter** | $15 ✅ | **Judge only** — Halo's `judge` reward uses OpenRouter by default | 3, 5 | Small! **Set key credit limit.** Free models 20 RPM |
| **Firecrawl** | 10,000 ✅ | **Real Indonesian web text**: style references, grounding, eval ideas | 3, 4 | Scrape 1 credit/page, search 2 per 10 results. **Always set crawl limit.** 10 RPM. Check publishing rights |
| **White Circle** | $500 ✅ | Naturalness **policies** as GRPO reward (e.g. "stiff textbook Indonesian when casual was asked", "reads like translated English"); offline scoring to filter data | 4, 5 | **1 API call per completion per reward term.** Test small first |
| **Baseten** | $200 ✅ ($100 Model APIs shown + $100 sandboxes not yet shown in console) | Optional extra data generation | 4 | Unverified: 15 RPM → email support@baseten.co to verify |
| **Meta** | $100 (not claimed) | Optional data generation | 4 | Card + ~$20 temporary hold. Form deadline Dec 9, 3 PM PST |
| **NVIDIA Brev** | $100 (page under construction) | **Backup GPUs** if Modal is late or runs out | 2, 5 | Idle instances still cost. Zero balance may delete instances |
| **Tavily** | 50,000 credits ✅ (Dec 4) | Optional 2nd web-search tool for collecting real Indonesian content (next to Firecrawl) | 4 | — |
| **Lovable** | 100 ✅ (redeemed Dec 4) | Tutur Studio front end / writeup host | 7 | Plan msg = 1 credit, build msg = 0.5–2 |

Rules for all credits: use the **Luma email** in every form · keys only in Halo's `.env` ·
set spending limits · shut down idle GPUs/Spaces · if we generate data with an API model,
**follow that provider's terms** — prefer **open-weight models on Nebius** for bulk training data.

---

## 5. Step-by-step plan

### Phase 0 — Admin (Dec 3)
- [ ] Credits pending: Baseten (check Billing), NVIDIA Brev (code on private codes page), Lovable (bug), NVIDIA (check page), Meta (by Dec 9, 3 PM PST)
- [ ] **GitHub handle on Luma is unconfirmed** → if missing/different, post in #support: name, Luma email, GitHub username
- [ ] Keys: HF (Write) · OpenRouter (with credit limit) · Nebius · White Circle · OpenAI
- [ ] Keep Claude Code session saving on (never `cleanupPeriodDays: 0`) — trajectories required

### Phase 1 — Repo setup (Dec 3) ⚠️ creates GitHub repos — needs David's OK
- [x] Run official setup script → public fork + private repo + local clone (branch `work`, `base_commit` filled) — done Dec 3, 01:37 WIB
      Public fork: https://github.com/davidwinalda/halo · Private: https://github.com/davidwinalda/halo-private
      Local clone: `tutur/halo-private` · base_commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- [x] Install the Halo Competition GitHub App on **both** repos (only select repositories)
- [x] Commit + push the filled-in `competition/submission.yaml` on `work` (first push, commit `0d95d60`)
- [ ] Never change the private repo's visibility before results
- [ ] `cp .env.example .env`, add keys, confirm `.env` is git-ignored
- [ ] Coding agents read Halo's `AGENTS.md` first

### Phase 2 — Halo smoke test on Modal (Dec 3–4)
- [ ] On a Modal GPU container: `pip install whitehalo==1.3.0` → `whitehalo doctor` → `whitehalo setup`
- [ ] Reference run: `whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 1 -- --report_to=none`
- [ ] Small DPO run on Qwen3-4B (confirm the generic DPO script works for it)
- [ ] Record time, GPU, cost per run → real budget numbers
- [ ] Quick Indonesian test of Qwen3-4B (and fallbacks) on ~20 prompts — see their weaknesses
- [ ] Shut down idle GPUs; set spend limits everywhere

### Phase 3 — TuturBench v0 (Dec 4–5) — build the test before the training
- [ ] Task categories = the 5 capabilities above
- [ ] ~150–300 prompts + an **item generator** (so judges can create fresh items)
- [ ] Automated scoring: pairwise LLM judge (base vs tuned; fixed judge + settings;
      answer order swapped to cancel position bias), rubric from the application:
      naturalness 25 · creativity 20 · cultural relevance 15 · tone & audience 15 ·
      narrative coherence 10 · instruction following 10 · factual consistency 5
      (coherence = our addition; weights are a starting point)
- [ ] One command: `<eval cmd> --model <id> --seed <n>` → JSON
- [ ] Baseline: base model × 3 seeds → numbers + noise level
- [ ] Small general-skills check on base (to detect drops later)
- [ ] Prepare the **blind human A/B form** (native speakers pick A or B without knowing which model)

### Phase 4 — TuturData (Dec 4–6)
- [ ] **Licensed real content** via Firecrawl / open datasets — record source, license, version
- [ ] **Native-speaker gold set**: ~100–200 examples written or edited by David (+ volunteers)
- [ ] **Synthetic** SFT data via Nebius (bulk, open-weight models) / Mistral; quality filter with judge model
- [ ] **Native-speaker preference pairs** for DPO: natural vs stiff answers, picked by people
- [ ] Optional: White Circle offline scoring to flag stiff/translated rows
- [ ] Follow each API provider's terms for generated data
- [ ] Target ~5k–10k high-quality rows; generation code lives in the repo
- [ ] **Dedup vs TuturBench** (exact + near-duplicate); script in the repo
- [ ] Push to HF **private**; dataset card: "for the WhiteCircle Halo competition", license, sources, method
- [ ] ⛔ No employer (MNC) or internal content. Only public, licensed or self-written data
- [ ] No file >10 MB in git; changed files <100 MB total; link data, don't commit it

### Phase 5 — Train TuturLM (Dec 6–8)
- [ ] SFT (LoRA) on Qwen3-4B: small debug run → full run (Modal, 1×H100)
- [ ] DPO on native-speaker preference pairs
- [ ] GRPO with White Circle naturalness policies as reward — light version (small run first, check API usage)
- [ ] Record Halo config, **seed**, exact command, patches
- [ ] Push model/adapter to HF **private**; model card: "trained with Halo for the WhiteCircle Halo competition"

### Phase 6 — Evaluate & iterate (Dec 8–9)
- [ ] TuturBench × 3 seeds: base vs SFT vs SFT+DPO (vs +GRPO) — gain larger than noise?
- [ ] Fresh-item test with our generator
- [ ] General-skills check: no clear drop
- [ ] **Blind human A/B study** with native speakers (report sample size honestly)
- [ ] Optional: compare with a leading general-purpose model (as in our research question)

### Phase 7 — Tutur Studio + technical report (Dec 9–10)
- [ ] Tutur Studio: HF Space (Gradio), base vs TuturLM side by side.
      If GPU Spaces need PRO → Lovable front end or a Modal endpoint serving the model
- [ ] Writeup (HF Space or Lovable, public, no sign-in):
      what & why · base model (and why SLM instead of gpt-oss) · method & settings ·
      before/after + why these benchmarks · human A/B results · real applications tried ·
      how to reproduce · every third-party model/dataset with version ·
      `**Team lead:** @<github>` · **Platforms used** table
- [ ] X post (@davwinx) linking the writeup → `finetune.post` (required)

### Phase 8 — Submit (Dec 10, by 20:00 WIB)
- [ ] `competition/submission.yaml`: track, what we did, result, reproduce command,
      base_commit, writeup, finetune.post, trajectories, builds_on, partner_tracks,
      `final_review: true`
- [ ] `competition/SUBMISSION.md` complete
- [ ] Final code in **public fork** = latest private repo
- [ ] HF model + datasets → **public**
- [ ] Trajectories: only this project → `trufflehog` scan → `tar -czf` → public HF repo → link
- [ ] Reproduce command works from a clean checkout
- [ ] No secrets anywhere, including git history
- [ ] Stop all commits after cutoff (GitHub **and** HF)

---

## 6. Risks

| Risk | Plan |
|---|---|
| DPO not working out of the box on Qwen3-4B | Test in Phase 2; fallback Qwen3.5-9B (has DPO example) |
| Creative writing is subjective → judge noise over 3 seeds | Pairwise judge, fixed settings, enough items; human A/B as second signal |
| General skills drop | LoRA, mix general data, run general check |
| Contamination | Separate eval prompts; dedup script in repo |
| Too few human raters | Small honest study; report n; LLM judge remains main metric |
| Credits run out / arrive late | Debug on 1 GPU; judges via API; NVIDIA Brev as backup; ask #support |
| HF Jobs / GPU Space need Pro plan | Train on Modal; demo via Lovable or Modal endpoint |
| Nebius Token Factory watermarks its outputs (Nebius: no significant benchmark drop in their tests) | Synthetic data is support, not the core; mix generators (Nebius, Mistral, Baseten) |
| Provider terms on generated data | Prefer open-weight models on Nebius for bulk data; record generator per row |
| Employer data by mistake | Only public/licensed/self-written data; log every source |
| Late submission | Target Dec 10 20:00 WIB |

---

## 7. Open decisions

- **D1. Base model** — **Qwen3-4B-Instruct-2507 (`ft-hf`)**. Re-check after Phase 2
  (cost per run, DPO works, Indonesian quality). Fallbacks: Qwen3.5-9B, Ministral 3 8B.
- **D2. Writeup host** — HF Space (sure) vs Lovable (codes broken now).
- **D3. GRPO + White Circle size** — light run planned; scale up only if SFT + DPO are done by Dec 8.
- **D4. Human raters** — who and how many (friends, community; no work data).

---

## 8. Sources
- Participant Guide + all sub-pages, read in full on Dec 3:
  https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d
- Credits + all 12 partner pages, re-read Dec 3:
  https://whitecircle.notion.site/Credits-426c3dbe9790812b8c90e68c7f968853
- Terms: https://whitecircle.com/halo/competition/terms.md
- Halo: https://github.com/whitecircle/halo (branch `competition`, `examples/`) · Docs: https://whitecircle.com/halo/docs
- Our application (Nov 29) and project notes: `Halo - Competition Overview.pdf`
