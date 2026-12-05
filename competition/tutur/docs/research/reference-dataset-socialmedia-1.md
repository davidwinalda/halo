# Indonesian Social Media Caption Datasets

Yes. There are **publicly accessible datasets containing Indonesian social-media captions and posts**, including real Instagram captions, X/Twitter posts, and Indonesian social-media marketing text.

One important distinction: **actual social-media captions** (written by users, brands, and creators) are different from **image-captioning datasets** (descriptions of what appears in an image).

If your goal is to train or post-train a small language model (SLM) to generate natural Indonesian social-media captions, I would prioritize the following datasets.

## 1. Best Datasets to Explore

| Dataset                                                                                                                  | Content                                                                       | Size                                         | Suitability for Caption Generation |
| ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- | -------------------------------------------- | ---------------------------------- |
| [Instagram Influencer and Brand](https://huggingface.co/datasets/AzrilFahmiardi/instagram_influencer_and_brand)          | Real Instagram captions, brands, influencers, comments                        | Not verified                                 | High                               |
| [Instagram Influencer and Brand (Kaggle)](https://www.kaggle.com/datasets/azrilfahmiardi/instagram-influencer-and-brand) | Instagram marketing and influencer content                                    | Not verified                                 | High                               |
| [EmoTweetID](https://data.mendeley.com/datasets/jzgnjsff9f)                                                              | Indonesian X/Twitter posts                                                    | 3,126,987 unlabeled tweets                   | Medium                             |
| [BerkahKarya Indonesian Dataset](https://huggingface.co/datasets/oyi77/berkahkarya-id-finance-dataset)                   | Indonesian digital marketing, copywriting, TikTok scripts, Instagram captions | 128 marketing + 80 content creation examples | Medium                             |
| [INCOME Dataset](https://zenodo.org/records/16871600)                                                                    | Indonesian commerce-related Twitter and Instagram posts                       | 500 social-media entries                     | Medium                             |
| [IndoDiscourse](https://huggingface.co/datasets/Exqrch/IndoDiscourse)                                                    | Indonesian posts across X, Facebook, Instagram and news                       | Not verified                                 | Medium                             |
| [EmoT](https://huggingface.co/datasets/SEACrowd/emot)                                                                    | Informal Indonesian tweets with emotion labels                                | 4,403 tweets                                 | Low                                |

> **Note:** Suitability is an assessment based on the published descriptions, not a verified quality benchmark. Public accessibility does not necessarily grant commercial model-training rights.

## 2. Top Recommendation: Instagram Influencer and Brand

**Dataset:** [AzrilFahmiardi/instagram_influencer_and_brand](https://huggingface.co/datasets/AzrilFahmiardi/instagram_influencer_and_brand)

### Dataset Overview

| Attribute       | Description                                    |
| --------------- | ---------------------------------------------- |
| Total rows      | 3,808 across dataset configurations            |
| Download format | CSV                                            |
| Language        | Bahasa Indonesia                               |
| Domain          | Social media, influencer marketing, and brands |
| Platform        | Instagram                                      |

### Dataset Content

This dataset is especially interesting because it includes:

- `captions.csv`: Original influencer captions.
- `labeled_caption.csv`: Captions categorized by content type, including:
  - Product-focused captions
  - Storytelling
  - Call-to-action (CTA)

### Loading the Dataset

Install the Hugging Face Datasets library:

```bash
pip install datasets
```

Load the dataset directly:

```python
from datasets import load_dataset

dataset = load_dataset(
    "AzrilFahmiardi/instagram_influencer_and_brand",
    "captions"
)

print(dataset)
print(dataset["train"][0])
```

### Licensing Considerations

The dataset card identifies MIT licensing but also says research and noncommercial use, which is inconsistent with the usual MIT terms.

Verify rights with the publisher before commercial training.

## 3. Post-Training an Indonesian Caption-Generation SLM

I would start with two complementary data sources:

### Real Captions

**Dataset:** [Instagram Influencer and Brand](https://huggingface.co/datasets/AzrilFahmiardi/instagram_influencer_and_brand)

Use this dataset to learn:

- Natural Indonesian phrasing
- Hashtag usage
- Promotional language
- Indonesian conversational style
- Storytelling patterns
- Social-media writing conventions

### Instruction-Response Data

**Dataset:** [BerkahKarya Indonesian Dataset](https://huggingface.co/datasets/oyi77/berkahkarya-id-finance-dataset)

This dataset contains synthetic examples for marketing and content creation and publishes an Apache 2.0 license.

Potential applications include:

- Instruction following
- Marketing copywriting
- Instagram caption generation
- TikTok script generation
- Creative content generation

### Supervised Fine-Tuning (SFT) Data Format

For supervised fine-tuning (SFT), the desired training format would look like this:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Buat caption Instagram untuk promosi kopi susu gula aren. Tone santai, target Gen Z, sertakan CTA."
    },
    {
      "role": "assistant",
      "content": "Lagi butuh mood booster? ☕ Kopi susu gula aren yang creamy dan pas manisnya siap nemenin harimu! Yuk cobain hari ini ✨ #KopiSusu #NgopiYuk"
    }
  ]
}
```

> **Note:** This is an illustrative synthetic training example, not a row extracted from the datasets.

### Dataset Preparation Limitations

One important limitation is that raw Instagram captions normally contain the **output** but not the original creative brief.

For SFT, you would need to:

1. Reconstruct or annotate the input instructions.
2. Pair each instruction with its corresponding caption.
3. Review the resulting instruction-response pairs for fidelity.
4. Validate the quality and consistency of the training examples.

## 4. Training Objective

There are two potential training objectives:

### Option A: Specialized Caption-Generation SLM

Fine-tune an SLM that generates natural Indonesian captions for:

- Instagram
- TikTok
- Threads
- X (Twitter)

The primary objective is to improve the model's ability to generate relevant, engaging, and natural Indonesian social-media content based on user instructions.

### Option B: Indonesian Language Adaptation

Use a large corpus of real Indonesian social-media text to improve the model's understanding of:

- Informal Bahasa Indonesia
- Indonesian slang
- Conversational expressions
- Cultural context
- Social-media language patterns
- Code-switching between Indonesian and English

The choice matters because the most useful training datasets and preparation pipelines are different.
