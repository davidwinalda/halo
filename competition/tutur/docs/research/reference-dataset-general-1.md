# Public Indonesian Language Datasets for LLM and SLM Training

There are many publicly accessible Indonesian-language datasets available for training and post-training large language models (LLMs) and small language models (SLMs).

These datasets can be divided into six categories:

- **Pretraining corpora:** For improving general Indonesian-language capabilities.
- **Instruction datasets:** For supervised fine-tuning (SFT).
- **Preference datasets:** For alignment using DPO and similar techniques.
- **Reasoning datasets:** For mathematical and logical reasoning.
- **Social-media datasets:** For informal Indonesian, slang, and conversational language.
- **Evaluation datasets:** For benchmarking model performance before and after training.

---

## 1. General Indonesian Text Corpus

These datasets are suitable for continued pretraining (CPT), improving vocabulary, grammar, fluency, and knowledge of Indonesia.

| Dataset              | Content                                                            | Size                              | Download                                                                       |
| -------------------- | ------------------------------------------------------------------ | --------------------------------- | ------------------------------------------------------------------------------ |
| IndMix               | Quality-filtered, deduplicated Indonesian corpus from six datasets | Large-scale                       | [Hugging Face](https://huggingface.co/datasets/AdaMLLab/IndMix)                |
| Indo4B               | News, blogs, websites, general Indonesian text                     | Original corpus: 4B words, 20+ GB | [GitHub](https://github.com/IndoNLP/indonlu)                                   |
| FineWeb-2            | Cleaned Common Crawl web text                                      | Large-scale                       | [Hugging Face](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)        |
| CulturaX             | Cleaned multilingual web corpus                                    | Large-scale                       | [Hugging Face](https://huggingface.co/datasets/uonlp/CulturaX)                 |
| Indonesian Wikipedia | Indonesian encyclopedic knowledge                                  | Large-scale                       | [Hugging Face](https://huggingface.co/datasets/sabilmakbar/indo_wiki)          |
| Korpus Indonesia     | Indonesian language corpus from Kemendikbud                        | Varies                            | [Official website](https://korpusindonesia.kemdikbud.go.id/)                   |
| VQFat Indo Corpus    | General knowledge, synthetic educational content and instructions  | Synthetic text subset: 582 MB     | [Hugging Face](https://huggingface.co/datasets/vickyfatrian/vqfat-indo-corpus) |
| Aksara Pretrain ID   | Wikipedia, CulturaX and regional languages                         | Not verified                      | [Hugging Face](https://huggingface.co/datasets/AksaraLLM/aksara-pretrain-id)   |
| Cleanesia            | Cleaned Indonesian web text                                        | Not verified                      | [Hugging Face](https://huggingface.co/datasets/ripkiiiii/cleanesia)            |

### Recommended Starting Point: IndMix

IndMix already combines multiple Indonesian datasets and performs cross-dataset deduplication and Indonesian-specific quality filtering.

---

## 2. Instruction Tuning Datasets (SFT)

These datasets are particularly relevant for post-training an existing open-weight SLM to become a better Indonesian assistant.

| Dataset                         | Content                                          | Size                 | Download                                                                                                   |
| ------------------------------- | ------------------------------------------------ | -------------------- | ---------------------------------------------------------------------------------------------------------- |
| Alpaca GPT-4 Indonesian         | General instruction-response pairs               | Approximately 51,000 | [Hugging Face](https://huggingface.co/datasets/FreedomIntelligence/alpaca-gpt4-indonesian)                 |
| Alpaca GPT-4 Indonesian Cleaned | Cleaned version of Alpaca                        | Not verified         | [Hugging Face](https://huggingface.co/datasets/OpenPathAI/alpaca-gpt4-indonesian-cleaned)                  |
| Cendol Collection V2            | QA, translation, summarization, NLP instructions | Multiple subsets     | [Hugging Face](https://huggingface.co/datasets/indonlp/cendol_collection_v2)                               |
| Aksara Mega SFT                 | General Indonesian instructions                  | 64,797 pairs         | [Hugging Face](https://huggingface.co/datasets/AksaraLLM/aksara-mega-sft)                                  |
| Indonesian Instructions         | Writing, coding, math, creative writing, QA      | Small collection     | [Hugging Face](https://huggingface.co/datasets/LorthGyu/indonesian-instructions)                           |
| LaMini Indonesian               | Translated general instruction data              | Not verified         | [Hugging Face](https://huggingface.co/datasets/hanifabdlh/LaMini-Instruction-Indonesian-Google-Translated) |
| DTP Singleturn AGQ              | Indonesian single-turn conversations             | Approximately 9,000  | [Hugging Face](https://huggingface.co/datasets/dtp-fine-tuning/dtp-singleturn-AGQ-9k)                      |
| VQFat Instruction               | Indonesian SLM instruction training              | Multiple subsets     | [Hugging Face](https://huggingface.co/datasets/vickyfatrian/vqfat-indo-corpus)                             |

---

## 3. Preference and Reasoning Datasets

| Dataset         | Purpose                                              | Size                                    | Download                                                                                                      |
| --------------- | ---------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| IndoPref        | Human preference alignment, DPO                      | 4,099 pairwise annotations, 522 prompts | [Dataset](https://huggingface.co/datasets/davidanugraha/IndoPref) · [Paper](https://arxiv.org/abs/2507.22159) |
| OpenBahasa-CoT  | Indonesian reasoning                                 | Not verified                            | [Hugging Face](https://huggingface.co/datasets/hadadxyz/OpenBahasa-CoT)                                       |
| Songket Data    | Indonesian reasoning instructions                    | Gated access                            | [Hugging Face](https://huggingface.co/datasets/Agtian/Songket_Data)                                           |
| MGSM Indonesian | Mathematical reasoning evaluation                    | Small benchmark                         | [Hugging Face](https://huggingface.co/datasets/irasalsabila/mgsm_50)                                          |
| IndoNLI         | Natural language inference and logical relationships | Multiple splits                         | [Hugging Face](https://huggingface.co/datasets/afaji/indonli)                                                 |

### Recommended Dataset: IndoPref

IndoPref is especially interesting because its prompts and preferences were produced by Indonesian speakers.

This is valuable if the objective is to make a model sound natural rather than like English translated into Bahasa Indonesia.

---

## 4. Natural Indonesian, Slang, and Conversational Datasets

These datasets are particularly useful for building models that communicate like native Indonesians, rather than producing overly formal or translated-sounding responses.

| Dataset                                   | Content                                                         | Download                                                                           |
| ----------------------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| EmoTweetID                                | 3.12 million cleaned Indonesian tweets                          | [Mendeley Data](https://data.mendeley.com/datasets/jzgnjsff9f)                     |
| MDIA                                      | Real Reddit conversation and response pairs                     | [Hugging Face](https://huggingface.co/datasets/SEACrowd/mdia)                      |
| Indonesian Chat                           | Casual, formal and slang conversations                          | [Hugging Face](https://huggingface.co/datasets/LorthGyu/indonesian-chat)           |
| IndoCollex                                | Indonesian colloquial word transformations                      | [GitHub](https://github.com/haryoa/indo-collex)                                    |
| Parallel Corpus for Lexical Normalization | 4,910 informal-formal sentence pairs originating from Instagram | [GitHub](https://github.com/ir-nlp-csui/parallel-corpus-for-lexical-normalization) |
| EmoT                                      | Indonesian tweets with emotional expressions                    | [Hugging Face](https://huggingface.co/datasets/indonlp/indonlu)                    |
| IndoNLG                                   | Chit-chat, summarization, translation and text generation       | [GitHub](https://github.com/IndoNLP/indonlg)                                       |
| NusaX                                     | Indonesian and 10 regional languages                            | [GitHub](https://github.com/IndoNLP/nusax)                                         |

---

## 5. Benchmark and Evaluation Datasets

These datasets should be kept separate from training data to objectively measure model improvements.

| Benchmark | What It Measures                                              | Download                                                               |
| --------- | ------------------------------------------------------------- | ---------------------------------------------------------------------- |
| IndoMMLU  | Indonesian knowledge, education and culture; 14,906 questions | [Hugging Face](https://huggingface.co/datasets/indolem/IndoMMLU)       |
| IndoNLU   | 12 natural language understanding tasks                       | [Hugging Face](https://huggingface.co/datasets/indonlp/indonlu)        |
| IndoNLG   | Natural language generation                                   | [GitHub](https://github.com/IndoNLP/indonlg)                           |
| IndoNLI   | Language understanding and inference                          | [Hugging Face](https://huggingface.co/datasets/afaji/indonli)          |
| IndoPref  | Response quality and naturalness                              | [Hugging Face](https://huggingface.co/datasets/davidanugraha/IndoPref) |
| NusaCrowd | Indonesian and regional-language capabilities                 | [GitHub](https://github.com/IndoNLP/nusa-crowd)                        |
| SEACrowd  | Southeast Asian multilingual capabilities                     | [Official website](https://seacrowd.org/)                              |

---

## 6. Where to Discover More Indonesian Datasets

### 6.1 Hugging Face

The primary place to discover downloadable model-training datasets.

- Website: [Hugging Face](https://huggingface.co/)
- [Browse Indonesian-language datasets](https://huggingface.co/datasets?language=language:id)

### 6.2 SEACrowd

A research-driven dataset hub specializing in Southeast Asian languages.

- Website: [SEACrowd](https://seacrowd.org/)
- [Dataset repository](https://huggingface.co/SEACrowd)

### 6.3 IndoNLP

Indonesian NLP research, datasets, papers, and benchmarks.

- Website: [IndoNLP](https://indonlp.github.io/)
- [Research projects](https://indonlp.github.io/projects)

### 6.4 Awesome Indonesian LLM Dataset

A curated collection of datasets specifically for LLM, VLM, and multimodal model training.

- [GitHub repository](https://github.com/irfanfadhullah/awesome-indonesian-llm-dataset)

### 6.5 Awesome NLP ID

A curated collection of Indonesian NLP datasets, models, libraries, and research resources.

- [GitHub repository](https://github.com/richardy-lobo-sapan/awesome-nlp-id)

### 6.6 Kaggle

Particularly useful for social-media data, customer reviews, and domain-specific datasets.

- Website: [Kaggle](https://www.kaggle.com/)
- [Search Indonesian datasets](https://www.kaggle.com/datasets?search=indonesian)

---

## 7. Building an Indonesian SLM

The following pipeline describes how these datasets could be used to build a specialized Indonesian SLM.

### 7.1 Training Pipeline Overview

```mermaid
flowchart TD
    A["Open-weight Base Model<br/>Qwen, Gemma, or another 1–4B model"]
    B["Stage 1: Continued Pretraining<br/>IndMix + Indo4B + Natural Indonesian Text"]
    C["Stage 2: Supervised Fine-Tuning<br/>Cendol + Alpaca + Custom Instructions"]
    D["Stage 3: Preference Alignment<br/>IndoPref or Custom Preference Pairs"]
    E["Stage 4: Evaluation<br/>IndoMMLU + IndoNLG + Held-out Evaluation"]
    F["Specialized Indonesian SLM"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

### 7.2 Open-Weight Base Model

Start with an existing open-weight language model.

Example model families:

- Qwen
- Gemma
- Other models with approximately 1–4 billion parameters

### 7.3 Stage 1 — Continued Pretraining (CPT)

**Datasets:**

- IndMix
- Indo4B
- Natural Indonesian text

**Objective:**

Improve Indonesian language capabilities and cultural knowledge.

### 7.4 Stage 2 — Supervised Fine-Tuning (SFT)

**Datasets:**

- Cendol Collection V2
- Alpaca GPT-4 Indonesian
- Custom instruction-response datasets

**Objective:**

Improve instruction following and task-specific performance.

### 7.5 Stage 3 — Preference Alignment

**Datasets:**

- IndoPref
- Custom preference pairs

**Objective:**

Improve response naturalness, tone, and overall quality.

### 7.6 Stage 4 — Evaluation

**Datasets:**

- IndoMMLU
- IndoNLG
- Held-out custom evaluation datasets

**Objective:**

Compare the post-trained model against the original base model.

### 7.7 Final Output — Specialized Indonesian SLM

Potential applications:

- Social-media content generation
- Customer service
- Copywriting
- Other domain-specific applications

> **Note:** Continued pretraining is optional. For an existing instruction-tuned multilingual model with good Indonesian capabilities, it is possible to start directly with SFT, which is significantly less expensive.

---

## 8. Example Dataset Composition

Suppose the objective is to build a specialized Indonesian creative-writing and social-media model.

### 8.1 Proposed SFT Dataset Composition

The following is an illustrative starting experiment consisting of 50,000 training examples.

| Category              | Percentage | Number of Examples |
| --------------------- | ---------: | -----------------: |
| General instructions  |        30% |             15,000 |
| Creative writing      |        25% |             12,500 |
| Social-media captions |        20% |             10,000 |
| Natural conversations |        15% |              7,500 |
| Marketing copywriting |        10% |              5,000 |
| **Total**             |   **100%** |         **50,000** |

### 8.2 Dataset Distribution

```text
General instructions  ███████████████  30%  15,000
Creative writing      ████████████▌    25%  12,500
Social-media captions ██████████       20%  10,000
Natural conversations ███████▌         15%   7,500
Marketing copywriting █████            10%   5,000
                                      ───────────
                               Total  100%  50,000
```

> **Note:** This is a proposed experimental composition, not an empirically validated optimum. Some categories would require additional original or synthetic training data.

---

## 9. Loading the Datasets

You can inspect the datasets using Python without downloading the entire corpus.

### 9.1 Install Dependencies

```bash
pip install datasets huggingface_hub
```

### 9.2 General Indonesian Corpus

**Dataset:** IndMix

```python
from datasets import load_dataset

dataset = load_dataset(
    "AdaMLLab/IndMix",
    "minhash_deduped",
    split="train",
    streaming=True
)

for row in dataset.take(3):
    print(row)
```

### 9.3 Instruction Tuning Dataset

**Dataset:** Alpaca GPT-4 Indonesian

```python
from datasets import load_dataset

dataset = load_dataset(
    "FreedomIntelligence/alpaca-gpt4-indonesian",
    split="train"
)

print(dataset)
print(dataset[0])
```

### 9.4 Preference Dataset

**Dataset:** IndoPref

```python
from datasets import load_dataset

dataset = load_dataset(
    "davidanugraha/IndoPref"
)

print(dataset)
```

### 9.5 Dataset Validation Considerations

The dataset downloads and individual training rows have not been independently audited.

Before training, verify the following:

- Dataset licenses and commercial-use permissions
- Duplicate training examples
- Translation quality
- Personal information
- Benchmark contamination

---

## 10. Top Five Recommended Datasets

| Priority | Dataset                     | Reason                                             | Link                                                                                  |
| -------: | --------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------- |
|        1 | **IndMix**                  | Modern, consolidated Indonesian pretraining corpus | [Dataset](https://huggingface.co/datasets/AdaMLLab/IndMix)                            |
|        2 | **Cendol Collection V2**    | Research-backed instruction tuning                 | [Dataset](https://huggingface.co/datasets/indonlp/cendol_collection_v2)               |
|        3 | **Alpaca GPT-4 Indonesian** | Accessible starting point for SFT experiments      | [Dataset](https://huggingface.co/datasets/FreedomIntelligence/alpaca-gpt4-indonesian) |
|        4 | **IndoPref**                | Human-authored Indonesian preference data          | [Dataset](https://huggingface.co/datasets/davidanugraha/IndoPref)                     |
|        5 | **IndoMMLU**                | Measuring Indonesian model capabilities            | [Dataset](https://huggingface.co/datasets/indolem/IndoMMLU)                           |

---

## 11. Potential Opportunities

There is an interesting opportunity beyond building another general-purpose Indonesian chatbot: **building small, inexpensive, specialized models that outperform much larger general-purpose models on specific Indonesian tasks.**

Potential use cases include:

| Use Case                 | Model Specialization                                 |
| ------------------------ | ---------------------------------------------------- |
| Social-media copywriting | Natural Indonesian captions and marketing content    |
| E-commerce               | Product descriptions and promotional content         |
| Customer service         | Natural Indonesian customer support conversations    |
| News summarization       | Indonesian news understanding and summarization      |
| Creative storytelling    | Indonesian creative writing and narrative generation |

These specialized applications represent potential areas for SLM post-training experiments.
