Short answer: yes, but there isn't a big, well-known public dataset made only of **original Indonesian Instagram/TikTok post captions**. What you'll find falls into a few groups. Which one helps depends on what you need it for.

**1. Indonesian tweets (closest to "social media captions")**

- **IndoNLU (EmoT and others):** a benchmark collection that includes a tweet emotion dataset labeled sadness, anger, love, fear and happy. It's well maintained and widely cited.
- **jakartaresearch/poem-tweets:** built for text generation using Indonesian poem-style tweets, in the 10K–100K size range. This is a good fit if you want to generate "aesthetic" caption-style text.
- **w11wo/twitter_indonesia_sarcastic:** Indonesian tweets with a binary label, with usernames, links and hashtags masked.

**2. Instagram comments (not post captions)**

- **Indonesia Instagram cyberbullying (Mendeley, 2025):** a dataset of comments labeled for multiple cyberbullying types such as flaming and racism.
- **Lokananta Instagram comments (Zenodo, 2025):** comments manually collected from public posts about Lokananta, for sentiment analysis.

**3. Indonesian image captions (descriptive, not social media style)**

- **indrad123/image-captioning-id:** has an Indonesian caption column alongside an English caption and the image.
- **indrad123/flickr30k-transformed-captions-indonesia:** Flickr30k translated into Indonesian, e.g. "Dua orang dengan rambut shaggy melihat tangan mereka sementara nongkrong di halaman." Use these for image-to-caption models. They describe the picture and don't sound like real posts.

**4. Small research sets**

- An academic study on teenagers in Surabaya collected 4,664 captions from 494 Instagram accounts, dated January 2014 to June 2017. The paper doesn't seem to release the data, so you'd have to email the authors.
- A Mendeley dataset (Nov 2026) of sixty multimodal content units from Instagram posts, Reels and TikTok. It's very small and meant for qualitative work.

**If none of these fit:** many Indonesian theses build their own caption datasets by scraping. If you go that way, check the platform's terms and anonymise usernames. Another route is to look for Indonesian subsets in large multilingual corpora, or in SEACrowd's catalogue of Southeast Asian datasets on Hugging Face.

What's the task: caption generation, sentiment, or image captioning? If you tell me, I can narrow this down to the best one or two datasets.
