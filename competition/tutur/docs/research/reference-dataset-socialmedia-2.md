**Yes, there are some public datasets**, though large, clean collections of pure social media _captions_ (post captions) in Bahasa Indonesia are still relatively limited compared to English or to Indonesian tweet/comment datasets.

### Most relevant dataset for captions

**Instagram Influencer and Brand Dataset** (Hugging Face)

- Link: [AzrilFahmiardi/instagram_influencer_and_brand](https://huggingface.co/datasets/AzrilFahmiardi/instagram_influencer_and_brand)
- Contains real captions from Indonesian Instagram influencers (`captions.csv` with columns like account, post_id, caption).
- Also includes bios, comments, labeled captions (e.g., product-focused, storytelling, call-to-action), and related files.
- License: MIT
- Size is moderate (thousands of entries, not millions), but the captions are authentic Indonesian social media style (informal, hashtags, emojis, mixed language).

This is currently one of the clearest public matches for Instagram-style captions in Bahasa Indonesia.

### Other useful public Indonesian social media text datasets

These are mostly comments or tweets rather than post captions, but they are very useful for training on Indonesian social media language:

| Dataset                          | Platform                     | Content                               | Link / Notes                                                                                                                             |
| -------------------------------- | ---------------------------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| IndoDiscourse (IndoToxic2024)    | X, Facebook, Instagram, news | Multi-label toxicity & polarization   | [Hugging Face](https://huggingface.co/datasets/Exqrch/IndoDiscourse)                                                                     |
| Dataset Komentar TikTok MBG      | TikTok                       | Raw comments on Makan Bergizi Gratis  | [Kaggle](https://www.kaggle.com/datasets/sinryurifal/dataset-komentar-tiktok-mbg-makan-bergizi-gratis)                                   |
| EmoTweetID                       | X (Twitter)                  | Emotion-labeled tweets (large corpus) | [Mendeley Data](https://data.mendeley.com/datasets/jzgnjsff9f)                                                                           |
| Instagram Cyberbullying          | Instagram                    | Labeled comments                      | [Mendeley](https://data.mendeley.com/datasets/xthb26ntc5)                                                                                |
| Various sentiment tweet datasets | Twitter/X                    | Sentiment, slang, etc.                | [GitHub - rizalespe/Dataset-Sentimen-Analisis-Bahasa-Indonesia](https://github.com/rizalespe/Dataset-Sentimen-Analisis-Bahasa-Indonesia) |
| Twitter Indonesia Sarcastic      | Twitter                      | Sarcasm detection                     | [Hugging Face](https://huggingface.co/datasets/w11wo/twitter_indonesia_sarcastic)                                                        |

### Small / niche ones

- Zenodo has a small Instagram caption dataset from SMP students (topic modeling).
- Some academic papers mention small Instagram caption collections, but they are not always publicly released.

### Summary

- **Best direct match for captions**: the Hugging Face Instagram Influencer dataset above.
- If you need more volume or different styles, Indonesian tweet and comment datasets are much more abundant and well-established for NLP tasks.
- Fully open, large-scale Instagram/TikTok caption datasets in Bahasa Indonesia are still scarce (many are scraped privately or not released).

Would you like me to help you explore a specific one further, or look for datasets focused on a particular domain (food, beauty, lifestyle, etc.)?
