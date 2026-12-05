**Yes — there are many public datasets for Bahasa Indonesia**, covering both general NLP and social media text. Here are the most useful places and collections:

### Best curated lists & catalogues

| Resource                           | Description                                                                                         | Link                                                                          |
| ---------------------------------- | --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| **NusaCrowd**                      | Largest collection — 137+ Indonesian datasets (including local languages) with standardized loaders | [GitHub](https://github.com/IndoNLP/nusa-crowd) / paper                       |
| **awesome-nlp-id**                 | Clean, up-to-date curated list of datasets, models, and tools                                       | [GitHub](https://github.com/richardy-lobo-sapan/awesome-nlp-id)               |
| **awesome-indonesian-llm-dataset** | Focused on high-quality datasets for LLMs, VLMs, and multimodal                                     | [GitHub](https://github.com/irfanfadhullah/awesome-indonesian-llm-dataset)    |
| **Nusa Catalogue**                 | Online catalogue of 200+ Indonesian language datasets                                               | [indonlp.github.io/nusa-catalogue](https://indonlp.github.io/nusa-catalogue/) |
| **indonesian_datasets**            | Collection of corpora, Wikipedia dumps, mC4, Twitter, multimodal, etc.                              | [GitHub](https://github.com/Wikidepia/indonesian_datasets)                    |

### Major official benchmarks

- **IndoNLU** — The standard NLU benchmark (12 tasks: sentiment, emotion, NER, POS, aspect-based sentiment, etc.). Includes the large Indo4B pretraining corpus.  
  → [GitHub](https://github.com/IndoNLP/indonlu) | [Hugging Face](https://huggingface.co/datasets/indonlu)

- **IndoNLG** — Natural language generation benchmark (summarization, QA, chit-chat, translation).  
  → [GitHub](https://github.com/IndoNLP/indonlg)

### Large general corpora

- **OSCAR** (Indonesian subset)
- **CC-100** / **mC4** (Indonesian)
- **Indo4B / Indo4B-Plus** (used to train IndoBERT, IndoBART, IndoGPT)
- Indonesian Wikipedia dumps
- Leipzig Corpora

### Social media–related (relevant to your previous question)

- IndoBERTweet corpus
- EmoTweetID (emotion-labeled tweets)
- Various Twitter/X sentiment, sarcasm, and cyberbullying datasets
- Instagram influencer captions (AzrilFahmiardi dataset mentioned earlier)
- TikTok & Instagram comment datasets (e.g., MBG program, cyberbullying)

### Where to find them quickly

- **Hugging Face**: search with filter `language:Indonesian` or `indonesian`
- **Kaggle** and **Mendeley Data** — many student/research datasets
- **GitHub** — search “bahasa indonesia dataset” or “indonesian nlp”

**Recommendation**:  
Start with **NusaCrowd** or the **awesome-nlp-id** list if you want a broad overview. Use **IndoNLU** datasets if you need clean, ready-to-use labeled data for training/evaluation.

Do you have a specific task in mind (e.g., sentiment, caption generation, emotion, sarcasm, toxicity, summarization, or social media style text)? I can recommend the best datasets for that.
