# Tutur — Research & Engineering Plan

> White Circle Halo Competition 2026  
> Native Indonesian Creative Intelligence  
> Planning date: December 4, 2026  
> Official submission deadline: December 11, 2026, 05:59 WIB  
> Internal submission target: December 10, 2026

Acceptance into the competition is confirmed. With approximately one week remaining, the priority is a focused, reproducible small-language-model post-training experiment rather than a general Indonesian foundation model.

| Component | Name |
|---|---|
| Research project | Tutur |
| Language model | TuturLM |
| Application | Tutur Studio |
| Benchmark | TuturBench |
| Dataset | TuturData |

## 1. What problem are we solving?

Existing general-purpose LLMs can communicate in Bahasa Indonesia. Our observation is that their creative writing frequently lacks characteristics that make Indonesian content feel genuinely native. This observation needs experimental validation.

| Problem | Description |
|---|---|
| Translationese | Indonesian sentences following English linguistic patterns |
| Generic writing | Clichés, repeated phrases and predictable structures |
| Unnatural tone | Excessively formal or artificially casual language |
| Cultural mismatch | Weak understanding of Indonesian social context |
| Weak storytelling | Unnatural dialogue, emotional expression and narrative rhythm |
| Lack of audience awareness | Similar writing across platforms and audiences |
| Excessive verbosity | Overexplaining when concise writing is appropriate |
| Lack of diversity | Nearly identical creative ideas across generations |

### Illustrative target

**Prompt:** Write a short Threads post about someone building a startup while working full-time. Make it relatable to young Indonesian professionals.

**Illustrative generic response:**

> Membangun startup sambil bekerja penuh waktu memang bukan hal yang mudah. Namun, dengan tekad yang kuat, manajemen waktu yang baik, dan konsistensi, kamu bisa mewujudkan impianmu. Jangan pernah menyerah! 🚀

**Desired Tutur response:**

> Punya side project sambil kerja kantoran itu lucu.
>
> Pas di kantor mikirin kapan bisa lanjut bikin produk.
>
> Pas sampai rumah malah rebahan sambil mikirin kerjaan besok.

The second response has a specific observation, recognizable rhythm and natural conversational register. It is not better merely because it uses informal language. Tutur should also write excellent formal Indonesian when requested. These examples are illustrative, not measured model outputs.

### Central research question

Can a small open-weight language model, post-trained on carefully curated Indonesian creative writing and preference data, outperform its original model in linguistic naturalness, creativity and audience-specific content generation without materially degrading general capabilities?

## 2. Research: Lessons from other post-training projects

Successful specialization projects generally begin with a specific problem, a domain-specific evaluation and a targeted training pipeline rather than a desire to train a model for its own sake.

### 2.1 Industry case studies

| Organization | Model / domain | Reported approach and results | Lesson for Tutur |
|---|---|---|---|
| Coinbase | Qwen3.5-9B; financial fraud detection | SkyRL post-training, Ray Serve and vLLM; previously reported 9.6% F1 improvement over Opus 4.5 and 55% lower end-to-end latency | Domain-specific evaluation matters more than generic leaderboards |
| NVIDIA | Llama 3 8B; code review | Teacher-generated tests, student failure analysis and iterative LoRA fine-tuning; previously reported over 18% improvement in severity-rating accuracy | Generate data targeting actual model failures |
| Harvey | Legal reasoning and document analysis | Expert-generated data and task-specific evaluations; previously reported approximately one-tenth cost per cell in document analysis comparisons | Evaluate against actual professional workflows; its larger models are not directly comparable to our budget |

References:

- [Coinbase engineering — Owning Intelligence series](https://www.coinbase.com/en-gb/blog/landing/engineering)
- [NVIDIA — Fine-Tuning Small Language Models to Optimize Code Review Accuracy](https://developer.nvidia.com/blog/fine-tuning-small-language-models-to-optimize-code-review-accuracy/)
- [Harvey — Training a Legal Agent](https://www.harvey.ai/blog/training-a-legal-agent-with-applied-compute)
- [Harvey Tenet](https://www.harvey.ai/blog/post-training-update-harvey-tenet)
- [Harvey — Applying the Tenet Training Recipe](https://www.harvey.ai/blog/applying-the-harvey-tenet-training-recipe-to-us-open-weight-models)

### 2.2 AI labs and independent research

| Project | Model size | Method | Lesson |
|---|---:|---|---|
| Hugging Face SmolLM3 | 3B | SFT, preference optimization | Systematic small-model data engineering |
| Pluralis Research | 3B | SFT, DPO | Post-training under constrained GPU resources |
| Cendol / IndoNLP | 300M–13B | Instruction tuning | Indonesian and regional language adaptation |
| AI Singapore SEA-LION | 7B | Multilingual instruction tuning | Native Indonesian and multilingual data |
| GhostWriter | 1B | SFT, DPO | Tiny-model writing specialization; model card does not establish strong comparative performance |
| Diverse Creative Writing, COLM 2025 | 8B | Modified DPO, ORPO | Creative diversity and quality |
| LIMA | 65B | SFT on 1,000 examples | Data quality over quantity; not a comparable model size |
| IndoPref | Dataset | Native human preferences | 522 Indonesian prompts and 4,099 annotations across ten categories, including creative writing |

Detailed reading:

1. [Hugging Face — The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
2. [Pluralis — From Base to Reasoning Model](https://pluralis.ai/blog/from-base-to-reasoning-model/)
3. [Cendol — Indonesian instruction tuning](https://github.com/IndoNLP/cendol)
4. [SEA-LION model documentation](https://docs.sea-lion.ai/models/sea-lion-v1)
5. [GhostWriter Llama 3.2 1B DPO](https://huggingface.co/ahmedshahriar/GhostWriterLlama-3.2-1B-DPO)
6. [Modifying Large Language Model Post-Training for Diverse Creative Writing](https://arxiv.org/abs/2503.17126) · [COLM publication](https://proceedings.colm.cc/paper_files/paper/2025/hash/041dad5ed2191b44ba3ed0e00cdc3187-Abstract-Conference.html)
7. [LIMA — Less Is More for Alignment](https://arxiv.org/abs/2305.11206)
8. [IndoPref — published paper](https://aclanthology.org/2025.ijcnlp-short.12/) · [arXiv](https://arxiv.org/abs/2507.22159)

### 2.3 What to adopt

| Approach | Reference | Tutur implementation |
|---|---|---|
| Domain-specific benchmarks | Coinbase, Harvey | TuturBench |
| Failure-driven data generation | NVIDIA | Target observed writing failures |
| Small model specialization | SmolLM3, GhostWriter | Start with a 4B model |
| Native-language data | Cendol, SEA-LION | Indonesian-authored prompts and references |
| Human preference alignment | IndoPref | Native-speaker preferences |
| High-quality small datasets | LIMA | Hundreds to thousands of curated examples |
| Creative diversity evaluation | COLM 2025 | Measure originality and repetition |
| Iterative experiments | Pluralis | SFT first, DPO only if justified |

Dataset and evaluation quality are likely more important than training algorithm complexity. The earlier research did not establish a directly comparable fal.ai small language model post-training result.

## 3. What should we build?

```mermaid
flowchart TD
    A[TuturData + TuturBench: data and evaluation] --> B[TuturLM: Halo post-trained model]
    B --> C[Tutur Studio: comparison playground]
```

| Priority | Component | Deliverable |
|---|---|---|
| 1 | TuturData + TuturBench | Training data, preferences, benchmark |
| 2 | TuturLM | Specialized small language model |
| 3 | Tutur Studio | Simple before/after demonstration |

### 3.1 Capability scope

- **Social media:** Threads posts, Instagram captions, TikTok scripts, hooks and short-form storytelling.
- **Commercial writing:** advertising copy, product descriptions, campaigns and brand storytelling.
- **Media writing:** character dialogue, microdramas, short video scripts and narration.

Out of scope: a general chatbot, video generation model, full AI content automation platform or commercial SaaS infrastructure.

## 4. Base model selection

| Model | Parameters | Track | Engineering risk |
|---|---:|---|---|
| Qwen3-4B-Instruct-2507 | 4B | ft-hf | Low |
| Qwen3-8B | 8B | ft-hf | Low–Medium |
| Gemma 3 4B | 4B | ft-gemma | Medium |
| GPT-OSS-20B | 20B MoE | ft-gpt-oss | Medium–High |
| SmolLM3 | 3B | ft-hf | Compatibility and language quality need verification |

**Recommended starting candidate: Qwen3-4B-Instruct-2507, LoRA, one H100 GPU.**

The official Halo Qwen3 example `qwen3-4b-ultrachat-lora.yaml` provides a reference implementation for this model. Run a brief baseline comparison before finalizing the choice.

- [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Halo Qwen documentation](https://whitecircle.com/halo/docs/agent-docs/models/qwen3)

## 5. Research hypotheses

| ID | Hypothesis | Priority |
|---|---|---|
| H1 | Curated Indonesian creative examples improve native linguistic naturalness | Primary |
| H2 | Failure-driven data generation improves writing quality | Primary |
| H3 | Preference optimization reduces generic writing patterns | Secondary |
| H4 | Post-training improves creative diversity instead of producing one repetitive style | Secondary |
| H5 | A specialized 4B model can compete with larger models on selected tasks | Exploratory |
| H6 | Specialization does not materially degrade general reasoning and instruction following | Required guardrail |

We need reliable evidence and an explanation of the results, not confirmation of every hypothesis.

## 6. Training approach

### 6.1 System architecture

```mermaid
flowchart TD
    A[Baseline analysis and failure taxonomy] --> D[Synthetic data engine]
    B[Human-authored examples] --> D
    C[Licensed resources] --> D
    D --> E[Generate, critique, rewrite, filter]
    E --> F[TuturData: validated and versioned]
    F --> G[Halo SFT + LoRA on Modal or HF]
    G --> H[TuturLM v1]
    H --> I[TuturBench evaluation]
    I --> J{Further training justified?}
    J -->|Yes| K[Optional DPO or RL]
    K --> I
    J -->|No| L[Hugging Face artifacts]
    L --> M[Tutur Studio]
```

### 6.2 Controlled experiments

| Experiment | Method | Objective |
|---|---|---|
| E0 | Original model | Establish baseline |
| E0-P | Original model + optimized prompt | Determine whether prompting alone solves the problem |
| E1 | SFT + LoRA, approximately 500 examples | Pilot targeted training |
| E2 | SFT + LoRA, approximately 2,000 examples | Investigate dataset scaling |
| E3 | SFT + DPO | Improve subjective preferences if feasible |
| E4 | GRPO with White Circle reward | Stretch goal only |

The crucial comparison is E0-P versus E1/E2. If prompting achieves the same results as fine-tuning, acknowledge it.

### 6.3 Initial hyperparameters

| Parameter | Proposed value |
|---|---|
| Method | SFT |
| Adaptation | LoRA |
| Precision | BF16 |
| GPU | 1× H100 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Learning rate | 1e-4 |
| Epochs | 1–2 |
| Maximum sequence length | 2,048 tokens |
| Gradient accumulation | Based on measured memory consumption |
| Seed | 42 |
| Checkpoint selection | Best validation performance |

These are proposed settings, not a verified runnable Halo YAML. Adapt the official example and validate against Halo/whitehalo 1.3.0 before training.

## 7. TuturData — Dataset engineering

Avoid indiscriminate scraping and mass generation of low-quality synthetic data. Use failure-driven, human-guided generation.

### 7.1 Failure taxonomy

| ID | Failure | Example |
|---|---|---|
| F01 | Translationese | Unnatural use of “Mengambil langkah menuju kesuksesan” |
| F02 | Generic motivation | “Jangan pernah menyerah, karena...” |
| F03 | Artificial slang | Overuse of gue, bestie, sih |
| F04 | Tone mismatch | Formal language for a casual Threads brief |
| F05 | Repetitive hooks | Every caption starts with “Tahukah kamu?” |
| F06 | Weak dialogue | Characters explicitly explain every emotion |
| F07 | Cultural overgeneralization | Assuming all Indonesians behave identically |
| F08 | Invented details | Fake product benefits or testimonials |
| F09 | Format failure | Ignoring length limits or required content |
| F10 | Lack of diversity | Repeated creative concepts |

### 7.2 Data pipeline

1. Generate realistic writing briefs spanning platforms, audiences and tones.
2. Collect actual baseline model responses.
3. Generate improved candidates using original human examples and permitted teacher outputs.
4. Critique and compare linguistic, factual, creative and stylistic quality.
5. Calibrate quality with native Indonesian reviewers.
6. Filter, deduplicate and check for evaluation contamination.
7. Export SFT examples, preference pairs, metadata and provenance.

### 7.3 Target dataset size

| Category | SFT examples |
|---|---:|
| Social media writing | 700 |
| Advertising and commercial writing | 500 |
| Media scripts and storytelling | 500 |
| General instruction and safety retention | 300 |
| **Total** | **2,000** |

Additional targets: 500–1,000 optional preference pairs, 50 validation prompts and 150 held-out creative test prompts. Start with 500 excellent training examples before scaling.

### 7.4 Example training record

Illustrative internal schema; convert to Halo's required format.

```json
{
  "id": "tutur-social-0001",
  "category": "social_media",
  "platform": "threads",
  "audience": "young_professionals",
  "language": "id",
  "register": "informal",
  "task": "content_generation",
  "prompt": "Buat post Threads tentang susahnya membangun bisnis sambil kerja kantoran. Maksimal 500 karakter.",
  "response": "Punya side project sambil kerja kantoran itu lucu. Pas di kantor mikirin kapan bisa lanjut bikin produk. Pas sampai rumah malah rebahan sambil mikirin kerjaan besok.",
  "failure_targets": ["translationese", "generic_writing", "tone_mismatch"],
  "provenance": {
    "source": "original_example",
    "generation_method": "human_authored"
  }
}
```

The provenance above is an illustrative schema value, not a claim that this sample was human-authored. Record actual provenance in the real dataset.

Example preference pair:

```json
{
  "prompt": "Buat caption Instagram untuk kedai kopi lokal.",
  "chosen": "Kadang yang dibutuhin cuma kopi enak, tempat duduk di pojokan, dan satu jam tanpa ditanyain kerjaan.",
  "rejected": "Nikmati sensasi kopi berkualitas dengan suasana yang nyaman dan pengalaman yang tak terlupakan!"
}
```

Preferences must be justified by the brief; casual writing is not always preferable to formal writing.

### 7.5 External data sources

| Resource | Purpose |
|---|---|
| [IndoPref](https://huggingface.co/datasets/davidanugraha/IndoPref) | Study native preference annotation |
| [Cendol](https://github.com/IndoNLP/cendol) | Indonesian instruction data |
| [NusaCrowd](https://github.com/IndoNLP/nusa-crowd) | Discover Indonesian resources |
| [SEA-LION](https://docs.sea-lion.ai/) | Multilingual training and evaluation references |
| Original Indonesian content | Human-authored examples with redistribution permission |
| Synthetic examples | Permitted teacher model outputs |

Verify dataset licenses, API output terms and redistribution rights. Public social posts are not automatically licensed for training dataset redistribution. Do not use confidential MNC data.

## 8. TuturBench — Evaluation

### 8.1 Benchmark composition

| Category | Held-out prompts |
|---|---:|
| Social media | 50 |
| Advertising and copywriting | 50 |
| Media scripts and dialogue | 50 |
| **Creative total** | **150** |
| General capability retention | Separate 100-item subset |

Freeze test prompts before training. Keep them out of data generation and training.

### 8.2 Proposed scoring rubric

| Dimension | Weight |
|---|---:|
| Native Indonesian naturalness | 30% |
| Creativity and originality | 20% |
| Tone and audience alignment | 20% |
| Instruction following | 15% |
| Cultural appropriateness | 10% |
| Factual consistency | 5% |
| **Total** | **100%** |

These are proposed TuturBench weights, not official competition scoring weights.

### 8.3 Evaluation methods

| Method | Measures | Advantage |
|---|---|---|
| Deterministic evaluator | Length, format, required facts, instructions | Reproducibility |
| LLM-as-a-judge | Naturalness, tone, coherence, creativity | Scalability |
| Blind human preference | Native Indonesian reader preferences | Stronger evidence on subjective quality |

Randomize answer order, hide model identities and collect independent judgments. Target at least three native evaluators and 100–150 paired comparisons in total if feasible.

Example evaluation prompt: Write dialogue where someone admits to their partner that they lost their job.

**Response A:**

> “Maafkan aku, Sayang. Ada sesuatu yang harus kusampaikan kepadamu. Aku telah kehilangan pekerjaanku dan aku tidak tahu bagaimana cara menghadapi masa depan kita.”
>
> “Mengapa kamu tidak memberitahuku lebih awal?”

**Response B:**

> “Dek, bulan depan uang kontrakan pakai tabungan dulu, ya.”
>
> “Lho, emang gaji Mas belum masuk?”
>
> “Bukan belum masuk.”
>
> “Terus?”
>
> “Mas udah nggak kerja di sana.”

Evaluator choices: A, B, equally good, or neither good enough. This is an illustrative pair, not an actual model evaluation.

### 8.4 Success criteria

| Metric | Target |
|---|---|
| Human preference vs original model | Above 60% win-equivalent score |
| Naturalness | Meaningful improvement |
| Creative diversity | No material decline |
| Format and instruction compliance | Maintain or improve baseline |
| General reasoning | Investigate drops over 3 percentage points |
| Reproducibility | Successful training and evaluation reruns |
| Efficiency | Measure latency and token use; do not assume improvement |

Report wins, losses and ties separately, confidence intervals where practical, and evaluate using three seeds. These are targets, not promised results.

## 9. Competition strategy

### Official judging criteria

| Criterion | Points | Tutur strategy |
|---|---:|---|
| Objective results | 35 | Before/after and fresh-item evaluation |
| Usefulness | 20 | Real Indonesian creative workflows |
| Data and evaluation | 20 | Credible dataset and benchmark |
| Writeup | 25 | Reproducible, clearly documented research |
| **Total** | **100** | |

[Official post-training guide](https://whitecircle.notion.site/426c3dbe9790812fb3bdc4af48a98549)

### Potential tracks

| Track | Qualification strategy | Priority |
|---|---|---|
| Hugging Face Post-training | Train Qwen or another eligible model | Primary |
| Best Use of Modal | Halo training experiments | High |
| Best Use of Nebius | Targeted synthetic datasets | High |
| Best Use of OpenRouter | Benchmarking and evaluation | Medium |
| Best Use of Firecrawl | Permitted data discovery | Medium |
| Best Use of Lovable | Public research showcase | Medium |
| Best Use of White Circle | Policy-based RL rewards | Optional |
| Best Overall Project | Complete research contribution | Overall |

Use partners meaningfully rather than forcing integrations solely for prizes.

## 10. Credit and compute allocation

Actual activated balances still need confirmation.

| Provider | Advertised allocation | Intended use |
|---|---|---|
| Modal | $200 | Primary GPU training |
| Hugging Face | 150 credits | Backup training, demo |
| NVIDIA | $100 | Additional GPU experiments |
| Nebius | $100–125 inference credits | Synthetic data |
| Baseten | $200 | Data generation and evaluation |
| OpenAI | $100 | Codex and evaluation, subject to terms |
| Mistral | $100 | Teacher generation and critique |
| Meta | $100 | Alternative teacher |
| OpenRouter | $15 | Model comparisons |
| White Circle | $500 | Optional RL rewards |
| Firecrawl | 10,000 credits | Dataset discovery |
| Lovable | 100 credits | Writeup and showcase |

### Modal budget example

| Activity | Share | Budget from $200 |
|---|---:|---:|
| Setup and smoke tests | 10% | $20 |
| Baseline and inference | 15% | $30 |
| SFT experiments | 35% | $70 |
| DPO and refinement | 20% | $40 |
| Emergency reserve | 20% | $40 |

At guide rates of $3.95/hour for H100 and $6.25/hour for B200, $200 buys theoretically 50.6 H100-hours or 32 B200-hours. CPU, memory, storage and other charges may reduce actual runtime.

Formula: `GPU hours = available budget / (hourly GPU rate × number of GPUs)`.

Keep a reserve and shut down idle compute. [Official compute guide](https://whitecircle.notion.site/426c3dbe97908164a6e6f1211cb61786).

## 11. Tutur Studio — Application concept

A simple research playground, not a full commercial SaaS.

> **tutur.** — Bahasa yang terasa dekat.
>
> Explore the difference between general-purpose AI writing and native Indonesian creative intelligence.

Suggested layout:

```text
+------------------------------------------------------+
| tutur.                    Research playground / 2026 |
| Bahasa yang terasa dekat.                            |
| [Social media] [Copywriting] [Scriptwriting]         |
| Writing brief / prompt                               |
+---------------------------+--------------------------+
| Original model            | TuturLM                  |
| Actual baseline output    | Actual trained output    |
+---------------------------+--------------------------+
| Preference vote | Benchmark results | Research links |
+------------------------------------------------------+
```

Illustrative comparison examples:

| Task | Generic pattern | Desired Tutur behavior |
|---|---|---|
| Threads post about a side project | Generic motivational advice | Specific relatable observation about work and exhaustion |
| Coffee shop caption | “Nikmati sensasi kopi berkualitas...” | “Kadang yang dibutuhin cuma kopi enak, tempat duduk di pojokan, dan satu jam tanpa ditanyain kerjaan.” |
| Microdrama dialogue | Explicitly explaining emotions | Reveal conflict through natural dialogue and subtext |

Minimum features:

- Generate content from a writing brief.
- Compare baseline and TuturLM outputs.
- Display actual benchmark results.
- Collect optional preferences.
- Link to model, dataset, methodology and reproduction commands.

Do not spend time building login, billing, organizations or a complex editor. The concept is not connected to a trained model yet.

## 12. Seven-day execution plan

| Date | Main objective | Acceptance criteria |
|---|---|---|
| Dec 4 | Setup and baseline | Official repo, smoke test, evaluation prompts |
| Dec 5 | Data and first SFT | 500 reviewed examples, first adapter |
| Dec 6 | Refine data and train | Approximately 2,000 examples, full SFT |
| Dec 7 | Analyze and improve | Best checkpoint, optional DPO |
| Dec 8 | Final evaluation | Three-seed results, human comparisons, retention |
| Dec 9 | Documentation | Model card, dataset card, writeup, reproduction |
| Dec 10 | Publication and submission | Public artifacts, manifest, X post, verification |

```mermaid
gantt
    title Tutur competition sprint
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Engineering
    Setup and smoke test :2026-12-04, 1d
    Baseline evaluation :2026-12-04, 2d
    Dataset engineering :2026-12-04, 3d
    SFT pilot :2026-12-05, 1d
    Full SFT :2026-12-06, 1d
    Optional DPO :2026-12-07, 1d
    section Research and publication
    Final evaluation :2026-12-07, 3d
    Research writeup :2026-12-07, 4d
    Demo and publication :2026-12-09, 2d
    Submission target :milestone, 2026-12-10, 0d
```

### Decision gates

| Situation | Decision |
|---|---|
| Smoke test fails | Fix using official examples and Discord support |
| Baseline already performs well | Narrow task to remaining measurable weakness |
| SFT pilot shows no improvement | Inspect data and training configuration |
| SFT improves performance | Scale carefully |
| DPO takes too long | Skip DPO |
| GRPO reward unreliable | Skip GRPO |
| Human judges disagree | Report disagreement and refine rubric |
| Dec 8 arrives without a good checkpoint | Freeze experiments and prepare best reproducible result |

**Target a submission-ready SFT model by December 7.** Everything afterward is an improvement opportunity.

## 13. Deliverables checklist

- [ ] Official competition repositories and GitHub App installed
- [ ] Frozen baseline evaluation prompts
- [ ] TuturData training dataset
- [ ] TuturLM checkpoint or LoRA adapter
- [ ] TuturBench evaluation code and dataset
- [ ] Before/after results with three seeds
- [ ] General capability retention results
- [ ] Reproducible Halo configuration and commands
- [ ] Model and dataset cards on Hugging Face
- [ ] Agent session trajectories, where applicable
- [ ] Public research writeup on Hugging Face Space or Lovable
- [ ] Tutur Studio demonstration (optional)
- [ ] `competition/submission.yaml` and `competition/SUBMISSION.md`
- [ ] Public X announcement linking to writeup
- [ ] Final code pushed to public Halo fork

## 14. Final research proposal

### Tutur: Post-Training Small Language Models for Native Indonesian Creative Intelligence

**Background.** Modern large language models are increasingly capable of multilingual communication. However, their Indonesian creative writing outputs can exhibit unnatural linguistic patterns, generic expressions, limited cultural nuance, and inadequate adaptation to local audiences. These limitations affect social media content creation, advertising, storytelling and professional media production.

**Research objective.** Tutur investigates whether targeted post-training can improve the native Indonesian creative writing capabilities of small open-weight language models while preserving their general reasoning and instruction-following abilities.

**Research approach.** Establish a domain-specific benchmark covering social media, commercial copywriting and media scriptwriting. Identify recurring baseline weaknesses and construct a curated dataset using original Indonesian examples, appropriately licensed resources and quality-controlled synthetic data. Perform SFT with LoRA using Halo. Investigate preference optimization where computationally feasible and supported by reliable preference data.

**Evaluation.** Evaluate against the original checkpoint and optimized prompting baselines using deterministic instruction checks, rubric-based model evaluation and blind native-speaker preferences. Investigate creative diversity, factual consistency, inference efficiency and general capability retention.

**Expected contributions.**

- TuturLM: an Indonesian creative writing language model.
- TuturData: a documented training dataset.
- TuturBench: a reproducible Indonesian creative writing benchmark.
- Open-source training and evaluation pipelines using Halo.
- A technical report documenting results, limitations and findings.
- Tutur Studio: interactive comparison demonstration, if time permits.

**Scope.** Prioritize a small model, high-quality data, measurable improvements and reproducibility within the available time and compute budget.

## 15. Immediate next steps

| Task | Immediate objective |
|---|---|
| Infrastructure | Run official setup script, verify repositories, activate GPU credits, run Qwen3 smoke test |
| Evaluation | Define realistic Indonesian creative prompts and test candidates |
| Dataset | Build failure taxonomy and curate first 100 excellent examples |

These can progress independently; data and benchmark development can happen on a MacBook without GPU credits.

### Final recommendation

One model. One clear problem. One strong dataset. One credible benchmark. Two or three controlled experiments.

Start with **Qwen3-4B-Instruct-2507 + Halo SFT + LoRA**, then extend only when evidence and time justify it.

Remaining uncertainties: activated GPU balances, dataset quality and rights, evaluator availability, and actual candidate baseline performance. No experimental superiority has yet been established.

## Official competition references

- [Participant guide](https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d)
- [Post-training track](https://whitecircle.notion.site/426c3dbe9790812fb3bdc4af48a98549)
- [How to submit](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8)
- [Credits](https://whitecircle.notion.site/Credits-426c3dbe9790812b8c90e68c7f968853)
- [Compute](https://whitecircle.notion.site/426c3dbe97908164a6e6f1211cb61786)
- [Halo GitHub](https://github.com/whitecircle/halo)
- [Halo documentation](https://whitecircle.com/halo/docs)

---

Conversion note: This Markdown document preserves the substantive research plan from the preceding conversation. Interactive UI controls have been replaced with static Markdown, checklists and Mermaid diagrams. Research claims and reference links are carried forward from that answer and have not been independently reverified during this format conversion. Proposed budgets, scores, dataset sizes and model settings are planning assumptions, not experimental results.
