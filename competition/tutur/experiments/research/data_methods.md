# How to build tutur.'s SFT data and held-out benchmark: literature review

Written 2026-12-05 (WIB). Sources: the papers already in `papers.jsonl` / `key_papers.json`, plus 33 Firecrawl Research Index calls (passage reads and searches) and one WebFetch of the Tulu 3 HTML (Firecrawl's copy of Tulu 3 was broken by a LaTeX conversion failure).

**Verification legend.** **[V]** means I read the passage myself and the number comes from it. **[A]** means the claim comes from the abstract only. **[U]** means I did not verify it in this session: it comes from memory or general practice, so check it before you rely on it.

---

## Q1. Building synthetic pairs for rewriting, humanizing and style transfer

### Instruction backtranslation family

**Humpback (2308.06259)** [V]
- Method: a "backward" model writes an instruction for each human web text.
- The seed model then scores each pair on a 5-point scale. Two subsets are kept: A4 (score >= 4, 195k pairs) and A5 (score >= 4.5, 41.8k pairs), both drawn from 502k candidates.
- Key result: **training on uncurated augmented data gives no gain however much you add. The curated, higher-quality subset keeps improving as it grows.**
- The curator's quality matters. On 250 dev pairs labelled by a human, the seed model's curation had precision 0.44 and recall 0.09. The model after one iteration reached 0.52 and 0.44. GPT-4 reached 0.88 and 0.92.
- Synthetic data is marked with a tag ("Answer with knowledge from web search"), and loss is computed on output tokens only.

**LongForm (2304.08460)** [V]
- Method: reverse instructions. An LLM writes the instruction for each human document.
- Corpus selection: 10k C4 documents, one per k-means cluster of BERT embeddings (the centroid-nearest document), plus 5k Wikipedia articles.
- Instruction styles are mixed on purpose: 50% formal, 30% informal chatbot, 20% search query.
- Length hints are added ("Respond in D sentences").
- In plain terms: they sorted documents into topic piles and took one from each pile, so no single topic dominates.

**Back-and-forth translation (2408.04614)** [V]
- Method: backtranslate, filter, then have an aligned LLM *rewrite* the human response.
- Results (Llama-2-70B fine-tunes, win rates):

| Data | Win rate |
|---|---|
| Filtering only | 87.42 |
| Rewriting only | 90.52 |
| Filtering + rewriting | 91.74 |
| Distilled from the LLM directly (25.6k) | 87.58 |
| Rewritten (same 25.6k) | 90.22 |

- MAUVE, a score for how similar two collections of text are (1.0 means the same distribution), was used to compare them: distilled vs distilled 0.960, distilled vs rewritten 0.340, distilled vs original web text 0.034.
- So rewriting *moves human text toward the LLM's distribution*: it keeps some human diversity but loses some.

**Kun (2401.06477)** [V]
- Humpback adapted to Chinese, with an "answer polishment" step on human outputs.
- Filters: perplexity, length (<= 512 tokens), and rules that drop text unsuitable as an answer.
- Its seed data was large: 26k hand-annotated pairs.

### Building pairs that go from AI-sounding to human

**AI-to-Human style transfer (2604.11687)** [V]
- Single author, recent; weak evidence.
- Method: take human passages, have **two** LLaMA generators (70B and 8B) rewrite them into formal "AI-like" style, and train the model to map that version back to the original.
- Why two generators: "reduces the risk that a trained humanizer learns to undo one model's idiosyncratic habits rather than AI-style writing more broadly."
- Data: 25,140 chunk pairs (≤ 200 tokens), with **document-disjoint splits** (every chunk of a source document stays in one split).
- Findings: BART-large beat Mistral-7B-QLoRA on reference metrics (BERTScore 0.924). Mistral **overshot** the human distribution on 5 of 11 style markers.
- Recommendation: report the distance to the human distribution, not only how far the text shifted.
- In plain terms: one model changed the text a lot but went past the target, like braking too late. Measure whether you land on "human", not how far you moved.

**InMyStyle (2607.29238)** [V]
- Single-user case study, small.
- Method: three local helper LLMs each produce an "AI-shadow" of every human paragraph, giving 487 paragraphs → 1,461 pairs. LoRA on Qwen2.5 0.5B–7B.
- **The split is by source paragraph**: all shadows of one paragraph stay in the same split. 219 test pairs.
- Loss on target tokens only, so the model never trains on reproducing the AI style.
- Quality plateaued at 0.69 across model sizes. Five LLM judges rated outputs 22% less AI-like than the inputs, but the judges varied a lot.

**LAMP / "Can AI writing be salvaged" (2409.14509)** [V]
- 18 professional writers edited 1,057 LLM paragraphs, producing 8,035 edits.
- 7-category taxonomy: cliché, unnecessary exposition, purple prose, poor sentence structure, lack of specificity, awkward word choice, tense inconsistency.
- Edit mix: about 65% replace, 25% delete, 10% insert.
- Preference study: 600 judgments, 3 experts per triplet, Kendall's W = 0.505 (moderate agreement). Average rank: writer-edited 1.47–1.53, LLM-edited 1.99, raw LLM 2.47–2.55.
- **Using oracle problem spans did not help.** The rewriting step, not the detection step, is the bottleneck.
- LLMs fail at "lack of specificity" fixes. They also tend to replace clichés with simpler text, which is not what humans do.
- Design: present 3 variants, shuffled and anonymised; raters never judge their own edits.

**LMCor (2305.13514)** [V]
- A 250M-parameter corrector takes several LLM candidates and merges them; this beat fine-tuning on GEC and data-to-text.
- At 1k training examples the gap is 15 F0.5 points over fine-tuning, but both trained models were still *below* few-shot prompting of the big LLM.
- Relevance to tutur: a small editor can add value on top of a big model's output, and showing it several candidate drafts helps.

### Corrupting human text to create (bad → good) pairs, and its pitfalls

**Tagged corruption for GEC (2105.13318)** [V]
- Untagged corruption models produce "simplistic" errors.
- Conditioning on an error-type tag gives more realistic and more diverse errors.
- Matching the tag distribution to the target domain was "crucial" when adapting to native-speaker errors. During pre-training, *diversity* of errors mattered more than matching the distribution.
- **Sampling beat beam search** for generating corruptions.

**Contextual augmentation for GEC (2406.17456)** [A]
- Synthetic GEC data is usually used only in pre-training "due to inconsistent error distribution and noisy labels."

**Llama-based error generation (2403.05493)** [A]
- An LLM fine-tuned to *generate* realistic errors beat rule-based noise by 0.8–6 F0.5.

**"English accent" (2410.15956)** [V]
- Built naturalness preference pairs from human-written text (chosen) and a synthetically degraded version (rejected).
- **Back-translation degraded text more effectively than paraphrasing** because it injects translationese.
- Trained with DPO + LoRA. Naturalness improved with no loss on general benchmarks.

**The pitfall, applied to tutur.** Corruptions such as "make it stiff" or "translate to English and back" create *a* bad-to-good mapping. Real drafts at inference come from assistant models answering a brief, and their defects are different: over-explaining, invented framing, register mismatch.
- If the training drafts don't match real drafts, the model learns to undo the corruption process, not to fix real drafts.
- Mitigations from the papers:
  - (a) generate drafts with several real generators (2604.11687, 2607.29238);
  - (b) tag the drafts by defect type and match the defect mix you see in real drafts (2105.13318);
  - (c) sample, don't use greedy decoding (2105.13318);
  - (d) evaluate only on drafts from generators never used in training.

## Q2. How the major labs build post-training data

**Tulu 3 (2411.15124)** [V via WebFetch]
- Decontamination:
  - 8-gram matching.
  - A test instance counts as contaminated if **>50% of its tokens have 8-gram matches with one training instance**.
  - A training set is flagged if it overlaps **>2% of any eval's instances**.
  - Flagged training sets were removed (e.g., NuminaMath-TIR 11.3%, WildChat 5.4%).
- Persona-driven prompts: ~250k Persona Hub personas, used for precise instruction following (29,980 pairs over 25 IFEval constraint types), math (~220k) and code (35k).
- Filtering: drop empty responses and responses that mention a model or developer (e.g., "OpenAI").
- Mix ablation: removing WildChat (real user prompts) cut AlpacaEval 2 from 12.4 to 7.5. **Real user prompts matter.**

**Llama 3 (2407.21783)** [V]
- "Most of our training data is model-generated, it requires careful cleaning."
- Rule-based removal of overused patterns (emojis, "I'm sorry"), with careful balancing of how often those phrases appear.
- Topic classifier, plus quality scoring by both a reward model and Llama-based judges.
- Rejection sampling: K = 10–30 samples per prompt.
- Multilingual SFT mix: 2.4% human, 44.2% other NLP tasks, 18.8% rejection-sampled, 34.6% translated reasoning.
- They **"try to avoid using machine-translated data … to prevent translationese,"** cultural bias and name bias.
- Temperature: a range of 0.2–1 caused "unnatural code-switching", so they settled on 0.6.
- They check that the response language matches the prompt language.

**LIMA (2305.11206)** [V]
- 1,000 examples: diverse prompts, outputs in one uniform style.
- A 16× increase in quality-filtered Stack Exchange data **plateaued**.
- Filtered vs unfiltered data at 2k examples: quality and diversity both matter. wikiHow (high quality but one prompt type) underperformed.
- Training: 15 epochs, with checkpoints chosen by hand on a 50-example dev set because **perplexity did not track quality**.
- Adding 30 hand-written dialogue chains fixed multi-turn ability.

**Magpie (2406.08464)** [V]
- Instructions are generated by prompting an aligned model with only its chat template.
- Filtered 300k beat raw 300k–1M.
- The stronger generator (70B) beat the weaker one (8B).
- Preference pairs: sample k responses, then reward-model best vs worst.

**Persona Hub (2406.20094)** [V]
- Dedup: MinHash on 1-grams, 128-perm signature, threshold 0.9; then embedding cosine > 0.9 removed.
- Use a stricter threshold (e.g., 0.5) when diversity matters more than count.

**WritingBench (2503.05244)** [V]
- SFT curation: 24k queries; a critic scores each response against criteria specific to its query, and the **top 50% per subdomain** is kept (12k examples).
- The filtered 7–8B models beat 70B models on their benchmarks.

**OLMo 2, Qwen2.5 / Qwen3 reports, SmolLM2 / SmolTalk** [U]
- Not read in this session.
- Common practice reported there (from memory): heavy synthetic data, rule- and LLM-based filtering, n-gram decontamination.
- Treat as unverified.

**Shared practices (summary)**
- Curate, don't scale: Humpback, LIMA, Magpie, WritingBench.
- Spread prompts across clusters, personas or taxonomies: LongForm, Persona Hub, Tulu 3.
- Dedup on surface form (MinHash) and on embeddings.
- Decontaminate with 8-gram overlap.
- Clean overused phrases with rules: Llama 3.
- Avoid machine-translated text in non-English SFT: Llama 3.
- Keep real-user data in the mix: Tulu 3's WildChat ablation.

## Q3. Benchmark construction for creative and style writing

**LitBench (2507.00769)** [V]
- 2,480-pair held-out test set built from Reddit upvotes and debiased, including length control. Without length filtering, the reward model was length-biased.
- Judge accuracy: best zero-shot judge Claude-3.7-Sonnet **73%**; open 7–12B models only **56–60%**; trained Bradley-Terry / GenRM **78%**.
- **Chain-of-thought *lowered* GenRM accuracy to 72%.**
- Zero-shot judging was run in both position orders and averaged.
- Human check: 46 crowd workers, **10–13 annotators per pair**. They chose the reward model's top-ranked story 57% of the time vs 41% for its worst-ranked one.

**WritingBench (2503.05244)** [V]
- 1,000 queries, with criteria generated per query.
- Human check: 300 held-out queries, **5 trained annotators**, pairwise A/B/Tie with no criteria shown to them.
- Query-dependent criteria agreed with humans better than generic or domain-expert criteria.

**IndoPref (2507.22159)** [V]
- 522 prompts written natively in Indonesian; 4,099 pairwise preferences over 5 generator models; 17 annotators in two independent groups.
- Ratings: 5-point relevance and fluency. Responses were anonymised and shuffled.
- Agreement (Krippendorff α): relevance 0.965, **fluency 0.862**.
- Accuracy of LLM judges against these human labels: Gemini 2.5 Pro 74.3; GPT-4.1 69.8 with English prompts but 63.5 with Indonesian prompts; mR3-4B 72.0.
- These are the closest public estimates of how far you can trust an Indonesian LLM judge.

**Position and self bias**
- Judging the Judges (2406.07791) [V]: 15 judges, >150k judgments. Position bias is systematic, not random. It varies by judge and task. It is strongly affected by the **quality gap between candidates**: near-ties flip with position. Longer outputs are preferred.
- 2606.13685 [A]: pairwise verdicts flipped on **13.6%** of identical re-runs.
- 2611.37292 [A]: the longer summary won 74% of decided pairs; swapping order flipped up to 53%.
- Self-preference (2404.13076) [V]: LLM judges recognise their own text and favour it, and the strength of self-preference rises linearly with self-recognition. Every judge distinguished human text from its own most easily.

**Native vs translated test sets (2406.12822)** [V]
- Differences between native and translated *training data* show up only on **natively created or generative** test sets.
- Translated or structured tests hide them.

**Held-out generators** [V, indirect]
- 2604.11687 and 2607.29238 both split by *source document*, so variants of one text never cross splits.
- The papers above do not test cross-generator held-out evaluation directly. Detector-generalisation work (RAID, cited in 2607.29238) shows big drops on unseen generators, which supports keeping draft generators held out. [A]

**EQ-Bench Creative Writing** [U]
- No paper read. Antislop (2510.15061) used it as an out-of-distribution check.

**Typical numbers to copy**
- 3 raters per item (LAMP), up to 5 (WritingBench) or 10–13 crowd raters (LitBench).
- Report agreement: Kendall's W or Krippendorff α.
- Randomise and anonymise order; evaluate both orders for LLM judges.
- Control length.

## Q4. Indonesian and Southeast Asian data creation

**SEA-HELM (2502.14301)** [V]
- "Selected datasets … originally written in the native language as far as possible. Otherwise … carefully translated by native speakers," explicitly because of translationese.
- Native speakers are involved at every stage (participatory design).
- Translated and synthetic SEA benchmarks are criticised for cultural erasure.

**Cendol (2404.06138)** [V]
- Built its Indonesian instruction data from templated NLP tasks and Wikipedia prompts, plus small human-written sets (125 identity, 187 safety, upsampled to 500 each).
- Its own limitation section admits that translated safety corpora are "not natural and less culturally relevant."
- Reports that LoRA is weak for *language* adaptation. Relevant caution, though tutur adapts style, not language. [V]

**SeaLLMs (2312.00738)** [V]
- SFT data from "natural data from local websites," selective translation, self-instruct and few-shot paraphrasing.
- Source side masked during training.

**IndoPref (2507.22159)** [V]
- Native authorship was chosen because translated preference sets "introduce cultural mismatches and translation artifacts."

**Translationese in LLM data (2503.04369, "Lost in Literalism")** [V]
- Over 34% of sampled SFT translation instances contain translationese.
- GPT-4: 43% of its translations show translationese; asking it to *polish* its own output cuts that to 25%.
- Telling it to "be natural" in the prompt did **not** help (0.50 → 0.53).
- **Training on polished references reduced translationese. Distilling fresh GPT-4 translations did not.**
- So, when an LLM writes targets, a *polish an existing text* task works better than *generate from scratch*.

**"English accent" (2410.15956)** [V]
- Corpus-level naturalness metrics compare the vocabulary and syntax distributions of model output against a native human corpus.
- Qwen2 had high CMMLU but *lower* naturalness, "potentially due to the heavy use of synthetic data."

**Sailor, NusaX, NusaCrowd, IndoNLG** [U]
- Not read this session. NusaX (2205.15960) is human-translated sentiment data; NusaCrowd (2212.09648) is a data catalogue; IndoNLG (2104.08200) is a generation benchmark. None addresses naturalness of editing directly.

## Q5. Risks when targets are written by an LLM

**Antislop (2510.15061)** [V]
- Slop is profiled by comparing a model's n-gram frequencies against a **human baseline corpus**.
- DPO on slop pairs cut writing quality by 6–15 points and lexical diversity to **74–92%** of baseline. FTPO kept diversity at 95–102%.
- DPO degraded after about 40% preference accuracy.
- The banning sampler reached 100% suppression but cost 69–96% of throughput.

**Model collapse**
- 2305.17493 [V]: recursive training on generated data loses the tails of the distribution first. Generated text accumulated repeated phrases. Preserving 10% real data softened the effect.
- 2404.01413 [V]: **accumulating** real + synthetic data avoids collapse; *replacing* real data causes it.
- tutur. trains once and does not recycle its own outputs, so classic collapse is a minor risk. Homogenisation is the real risk.

**Homogenisation (2309.05196)** [V]
- Essays co-written with InstructGPT were more similar to each other (7 of 10 topics), with more repeated 3–5-grams.
- The base GPT-3 did not cause this. The effect is attributed to the model's own contributions.

**Rewriting pulls toward the LLM (2408.04614)** [V]
- MAUVE 0.34 between rewritten and distilled text: polishing human text moves it partway into LLM territory.

**Judges as filters**
- LLM judges are biased toward their own family (2404.13076).
- They are only about 63–74% accurate on Indonesian preferences (IndoPref).
- They are at chance-plus for small open models on creative writing (LitBench).
- So the Source B filter "LLM judges can't tell it from human" is a weak gate, and it is weakest when the judge shares a family with the writer.

**Mitigations named in the literature**
- Keep real human data as the anchor and accumulate, don't replace (2404.01413).
- Profile slop against a human Indonesian corpus and ban or down-weight overrepresented n-grams (Antislop, Llama 3 cleaning).
- Use different model families for writing targets and for judging.
- Measure corpus-level diversity and naturalness against human text (2410.15956, Antislop's diversity metric).
- Prefer "polish this human text" over "write from scratch" (2503.04369, 2408.04614).
- Prefer FTPO-style targeted or conservative preference training over plain DPO.

---

## Implications for tutur.

Ranked by expected impact. Each item says keep, change or add, and gives the evidence.

### 1. ADD a fact-containment gate on every Source A pair (highest impact)

- **Why:** In Source A, the human original is the target and the stiff draft is generated from a brief. Any detail in the original that the draft lacks teaches the model to *add* facts. That is exactly the "invented facts" habit you already see.
- **Evidence:** LAMP shows "lack of specificity" edits are where editors add content, and LLMs do them badly (2409.14509). The back-translation literature measures quality, not faithfulness, so this pitfall is not covered for you.
- **Concrete steps:**
  - Make the brief carry *every* fact in the original (names, prices, dates, claims).
  - After generating the draft, run a check that every factual unit in the target is entailed by draft + brief. Use an NLI model or an LLM extraction-and-compare step; spot-check it on the 150 gold pairs.
  - Drop or repair pairs that fail.
  - Apply the same check to Source B and to GRPO rewards.
- **In plain terms:** if the "good" answer contains a detail the "bad" draft never had, the model learns that editing means making things up. Every fact in the answer must already be in the draft or the brief.

### 2. CHANGE draft generation so drafts look like real ones

- **Evidence:** 2604.11687 and 2607.29238 use 2–3 generators to avoid learning one model's habits. 2105.13318: match the defect-type mix, keep corruptions diverse, sample rather than beam. 2410.15956: back-translation injects translationese well.
- **Concrete steps:**
  - Use ≥ 3 draft generators from different families. Include base Qwen3-4B (the model users will actually pair tutur. with or replace).
  - Add one "translated route": write the draft in English, then machine-translate it to Indonesian. This produces the translated-phrasing defect.
  - Sample at temperature 0.7–1.0.
  - Tag each draft with your defect taxonomy (over-explaining, translated phrasing, register mismatch, odd collocation, invented facts, surface AI habits). Compare the tag histogram against drafts from the benchmark's held-out generators, and rebalance.
- **In plain terms:** practise on the same kinds of mistakes you'll face in the real test, not on mistakes you invented.

### 3. KEEP "freeze the benchmark first", and CHANGE its protocol

- **Decontamination:** keep generator separation. Also split by *source text*, so no human original, brief or near-duplicate of one appears in both sets (2604.11687, 2607.29238). Remove training items with **8-gram overlap > 50%** against any benchmark item (Tulu 3), plus **embedding cosine > 0.9** between training and benchmark briefs (the Persona Hub threshold; use ~0.8 for short captions [U, my suggestion]).
- **Human evaluation:** pairwise or 3-way ranking on a stratified subset of about 60–100 items.
  - ≥ 3 native raters per item (LAMP 3, WritingBench 5).
  - Anonymised, randomised order; raters never judge their own edits.
  - Report Krippendorff α / Kendall W. Expect ≈ 0.5 for overall preference (LAMP 0.505) and higher for fluency (IndoPref 0.862).
- **LLM judges:**
  - Always judge both orders and count flips as ties (2406.07791, LitBench).
  - Control length.
  - Never use a judge from the same family as any draft generator or Source B writer (2404.13076).
  - Calibrate each judge's accuracy against the human labels before trusting it. IndoPref suggests 63–74% for Indonesian.
  - Prefer answer-only verdicts to long CoT verdicts (LitBench: CoT 72% vs 78%).
- **"Don't change" items:** raise the 20 items to about 30–40 (≈ 15%) [U, judgement] and score them with an over-edit metric, such as character edit distance or "unchanged" rate. With 20 items, one failure moves the score by 5 points.
- **Naturalness against the human baseline:** add a corpus-level naturalness metric, comparing vocabulary and syntax distributions with a native Indonesian reference set (2410.15956). Report the *distance to the human distribution*, not the size of the shift (2604.11687 overshoot finding).

### 4. CHANGE Source A's quality step: curate hard, and polish rather than discard

- **Evidence:** Humpback (no gain without curation; curator precision matters), Magpie and WritingBench (top-50% filtering wins), 2408.04614 (filter + rewrite 91.74 > filter only 87.42), 2503.04369 (polishing references cut translationese; generating from scratch did not).
- **Concrete steps:**
  - Score candidate pairs with a rubric judge. Calibrate it on about 100 human-labelled pairs and report precision and recall, as Humpback did.
  - Keep roughly the top 40–60%.
  - For careless-but-genuine human targets (your 8/20 finding), apply a **minimal polish** (typos, clarity) instead of throwing them away.
  - Cap how much the polish may change, e.g. character edit ratio < 0.15 [U, suggested value]. Rewriting pulls text toward the LLM's style (MAUVE 0.34).

### 5. CHANGE Source B: cap it, use different families, and add slop profiling

- **Evidence:** Antislop, 2305.17493, 2404.01413, 2309.05196, 2404.13076, LitBench and IndoPref judge accuracy.
- **Concrete steps:**
  - Keep Source B a minority, about ≤ 35% of pairs [U, judgement], always mixed with Source A rather than replacing it.
  - Have Source B targets written as *polish of a real human example adapted to the brief* where possible, not from scratch (2503.04369).
  - Profile n-gram over-representation in Source B against a human Indonesian corpus (your style corpus). Ban or down-weight the top items, Antislop-style. Add Llama-3-style rule cleaning for overused phrases.
  - Replace "LLM judges can't tell it from human" with three checks: (a) cross-family judges, (b) a measured false-positive rate of each judge on real human text (you know they over-flag), (c) a native-speaker spot-check of about 10%.
  - Track lexical diversity (MATTR, distinct-n) of the SFT targets against human text. Antislop gives a ready-made metric.

### 6. ADD diversity controls and dedup

- **Evidence:** LongForm clustering, Persona Hub, Tulu 3, LIMA.
- **Concrete steps:**
  - Stratify by type × industry × register (casual, professional) × length, plus a persona field on the brief (who is writing, to whom).
  - Choose human originals by embedding clustering (one per cluster) instead of at random.
  - MinHash dedup at 0.9, then embedding dedup at 0.9.
  - Vary brief styles (formal, chatty, terse), as LongForm did with 50/30/20.

### 7. KEEP identity pairs (Source D), and widen them

- Include *near-natural* inputs that need only 1–2 small fixes, not just perfect text. This teaches proportional editing (LAMP: real edits are 65% replace, 25% delete, 10% insert, and local).
- Share of training data: about 10–15% [U].
- Measure the over-edit rate on the benchmark items that should stay unchanged.

### 8. KEEP the 150 native-reviewed gold pairs (Source C), and use them three ways

- (a) The SFT core, upsampled. LIMA: small, uniform-style, high-quality sets carry most of the style signal.
- (b) A 50-item dev set for choosing checkpoints. LIMA: perplexity doesn't track quality.
- (c) The labelled set that calibrates the curation judge and the GRPO judge.

### 9. For the later preference / RL stage

- Naturalness DPO with human text as "chosen" and a back-translated version as "rejected" worked with LoRA, without hurting general skills (2410.15956).
- Plain DPO hurts diversity (Antislop: 74–92%), so keep β conservative or use targeted methods.
- For a GRPO reward:
  - A small trained pairwise reward model beat zero-shot judges (LitBench 78% vs 73%), so consider training one on gold plus human-rated pairs.
  - Combine it with hard gates: fact containment (item 1) and an over-edit penalty.
  - Score against the human-distribution target, to avoid overshoot (2604.11687).

### 10. KEEP native-first Indonesian data; never use machine-translated targets

- Llama 3, SEA-HELM, IndoPref and 2406.12822 all agree. Machine translation should appear only on the *draft* side, deliberately, to create translated-phrasing defects.

---

### Could not verify this session

- Qwen2.5 / Qwen3, OLMo 2 and SmolLM2 / SmolTalk data details.
- Sailor, NusaX, NusaCrowd and IndoNLG methods.
- The EQ-Bench creative-writing methodology.
- Any direct study of cross-generator held-out evaluation for rewriting.
- All numbers marked [U] in the implications (identity-pair share, the Source B cap, the polish edit-ratio cap, the 0.8 cosine threshold for short texts) are my judgement, not published values.
- The Firecrawl API returned no per-call credit figures. 33 calls were made.
