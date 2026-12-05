# Applied Post-Training: Industry Research Directory
Updated December 3, 2026 · Engineering articles, research papers, training recipes, open-source implementations and X accounts

I want this to be a useful technical reading directory, not just a list of companies using AI.

The focus is on organizations and individuals that **modify existing model weights to create better, cheaper, faster or more specialized AI systems**.

I've included these categories:

- Small language models (approximately 10B parameters or fewer).
- Larger specialized language models.
- Generative image, video and audio models.
- Production fine-tuning and continual learning infrastructure.
- Independent researchers with reproducible experiments.

I distinguish between production deployments, research experiments and infrastructure providers. They are not equivalent evidence of commercial success.

## 1. Priority reading list
If you only have time to investigate 15 companies, start here.

| Priority | Company | Application | Main technique |
| --- | --- | --- | --- |
| 1 | Coinbase | Fraud detection | RL |
| 2 | Shopify | Commerce agents | SFT, GRPO, continual learning |
| 3 | Harvey | Legal agents | SFT, RL |
| 4 | Pinterest | Personalization | SFT, distillation |
| 5 | fal.ai | Image and video generation | RL, preference optimization |
| 6 | Cursor | Coding agents | Online RL |
| 7 | Netflix | Personalization and search infrastructure | Scalable post-training |
| 8 | Intercom | Customer service agents | LoRA, specialized post-training |
| 9 | Replit | Code repair | SFT |
| 10 | LinkedIn | Job search and recruitment | Distillation, preference alignment |
| 11 | DoorDash | Search, fraud and product understanding | Distillation, SFT |
| 12 | Uber | Search and recommendation | LoRA, SFT |
| 13 | Salesforce | Enterprise SLMs | SFT, RL |
| 14 | distil labs | Small expert agents | Synthetic data, distillation |
| 15 | Thinking Machines Lab | Specialized-model training | SFT, RL, LoRA |

My priority order is based on relevance to applied engineering and the availability of useful technical material, not an objective ranking of model quality.

## 2. Product companies: detailed technical reading
### 2.1. Coinbase
#### Financial fraud detection
SLM · 9B

| Attribute | Details |
| --- | --- |
| Base model | Qwen3.5-9B |
| Framework | SkyRL |
| Infrastructure | Anyscale |
| Serving | Ray Serve LLM, vLLM |
| Technique | Reinforcement learning |
| Training data | Proprietary fraud examples |
| Reported results | Improved fraud classification and reduced latency |

**Read in this order:**

**Part 1 — How Coinbase built a fraud agent**

Agent architecture, problem formulation and initial model selection.

[Read article](https://www.coinbase.com/fr/blog/part-one-how-coinbase-built-evaluated-and-post-trained-a-fraud-agent)

**Part 2 — Evaluating the fraud agent**

Evaluation methodology and identifying the limitations of general-purpose models.

[Read article](https://www.coinbase.com/blog/part-two-owning-intelligence-series)

**Part 3 — Post-training the fraud agent**

Reinforcement learning, infrastructure and production serving.

[Find the article in Coinbase Engineering](https://www.coinbase.com/blog/landing/engineering)

**Additional resources:** [SkyRL source code](https://github.com/NovaSky-AI/SkyRL) · [Anyscale](https://www.anyscale.com/) · [Brian Armstrong on X](https://x.com/brian_armstrong).

### 2.2. Shopify
#### Sidekick and commerce task experts
Production

Shopify has one of the richest public collections of applied post-training engineering articles.

| Technical article | What you will learn |
| --- | --- |
| [How Shopify turns open models into task experts](https://shopify.engineering/open-model-task-experts) | Model specialization and delegation |
| [Sidekick's continual learning loop](https://shopify.engineering/sidekicks-continual-learning-loop) | Production feedback and retraining |
| [Flow generation through natural language](https://shopify.engineering/fine-tuning-agent-shopify-flow) | Qwen3-32B fine-tuning, tool calling, synthetic data and deployment |
| [Building production-ready agentic systems](https://shopify.engineering/building-production-ready-agentic-systems) | Agent architecture, LLM-based evaluation and GRPO |
| [Teaching Sidekick to say no](https://shopify.engineering/sidekick-curation) | Automated dataset curation and LLM judge consensus |
| [Leveraging multimodal LLMs for Shopify's global catalogue](https://shopify.engineering/leveraging-multimodal-llms) | Fine-tuned vision-language models for product understanding |

The Flow case is especially useful because Shopify discusses dataset construction, mismatches between training and production, tool representation and deployment failures—not just its final benchmark.

**People to follow:** [Tobi Lütke](https://x.com/tobi) · [Mikhail Parakhin](https://x.com/MParakhin) · [Shopify Engineering](https://shopify.engineering/).

### 2.3. Harvey
#### Legal intelligence and specialist agents
Vertical AI

| Technical article | What you will learn |
| --- | --- |
| [Harvey Tenet post-training update](https://www.harvey.ai/blog/post-training-update-harvey-tenet) | Domain-specific reasoning model development |
| [Post-training open legal agents with Baseten](https://www.harvey.ai/blog/post-training-open-legal-agents-with-baseten-research) | Open-model adaptation and legal evaluation |
| [Training a legal agent with Applied Compute](https://www.harvey.ai/blog/training-a-legal-agent-with-applied-compute) | Agent training and reinforcement learning |
| [Applying the Tenet recipe to US open-weight models](https://www.harvey.ai/blog/applying-the-harvey-tenet-training-recipe-to-us-open-weight-models) | Transferability of post-training recipes |

**Study focus:** legal expert feedback, agent environments, domain-specific reward functions and benchmark design.

Harvey is relevant even though many of its models are larger than conventional SLMs.

### 2.4. Pinterest
#### User understanding and personalization
SLM · 0.6B–8B

Pinterest fine-tuned Qwen3 students of different sizes using teacher-generated examples, supervised fine-tuning and LoRA to understand user activity.

This is particularly relevant for recommendation engines and search systems.

| Technical article | What you will learn |
| --- | --- |
| [From Activity to Intent: Generating User Journeys with LLMs](https://medium.com/pinterest-engineering/from-activity-to-intent-generating-user-journeys-with-llms-9652b9417626) | Qwen3 0.6B, 1.7B, 4B and 8B post-training |
| [LLM-powered relevance assessment for search results](https://www.zenml.io/llmops-database/llm-powered-relevance-assessment-for-search-results) | Relevance labeling and model evaluation |
| [Pinterest Engineering](https://medium.com/pinterest-engineering) | Additional search and personalization research |

For V+ Short, this is one of the most directly relevant examples: transforming raw user interactions into meaningful user intent representations.

### 2.5. fal.ai
#### Generative media models
Image / Video

| Technical article | What you will learn |
| --- | --- |
| [Introducing H3 Max by fal](https://blog.fal.ai/introducing-h3-max-by-fal/) | Video model reinforcement learning and human preference data |
| [Introducing FLUX 3 Max by fal](https://fal.ai/blog/introducing-flux-3-max-by-fal) | Generative model collaboration and optimization |
| [fal engineering blog](https://fal.ai/blog) | Model serving, inference and generative media research |
| [fal model playground](https://fal.ai/models) | Test commercially available model variants |

**Study focus:** how an inference infrastructure company can turn post-trained models into differentiated commercial API products.

X: [@fal](https://x.com/fal).

### 2.6. Cursor
#### Coding agents and code completion
Online RL

| Technical article | What you will learn |
| --- | --- |
| [Improving Tab with online reinforcement learning](https://cursor.com/blog/tab-rl) | Learning from real user acceptance and rejection |
| [Cursor research](https://cursor.com/research) | Proprietary coding model research |
| [Cursor blog](https://cursor.com/blog) | Coding agents, model releases and product integration |

**Study focus:** how to convert production user behavior into model-training signals.

X: [@cursor_ai](https://x.com/cursor_ai).

### 2.7. Netflix
#### Post-training infrastructure and recommendation models
Highly relevant to OTT

| Technical article | What you will learn |
| --- | --- |
| [Scaling LLM Post-Training at Netflix](https://netflixtechblog.com/scaling-llm-post-training-at-netflix-0046f8790194) | Distributed training, Ray, reusable training abstractions, SFT and RL infrastructure |
| [GenRec: Towards LLM-Native Recommendation at Netflix](https://netflixtechblog.com/genrec-towards-llm-native-recommendation-at-netflix-f20be6f643e3) | Post-training foundation models using recommendation-specific data and objectives |
| [The Netflix Technology Blog](https://netflixtechblog.com/) | Production ML engineering and personalization architecture |

Netflix is especially worth studying because it documents both **the platform that makes post-training possible and the downstream application of post-trained models to recommendation systems**.

### 2.8. Intercom
**Domain:** Customer support and vertical AI agents.

| Technical article | What you will learn |
| --- | --- |
| [Announcing Fin Apex](https://www.intercom.com/blog/announcing-fin-apex-the-age-of-vertical-models-is-here) | Building a proprietary customer-service model |
| [Introducing the Fin API platform](https://www.intercom.com/blog/introducing-the-fin-api-platform) | Commercializing specialized AI capabilities |
| [Fin](https://fin.ai/) | Product development and customer-service AI research |

Intercom also has a Qwen3-14B fine-tuning case using LoRA to identify unresolved customer issues before retrieval.

**Study focus:** breaking an agent into individual trainable components instead of training a single model to handle everything.

### 2.9. Replit
**Domain:** Software engineering and automated code repair.

| Technical article | What you will learn |
| --- | --- |
| [Replit Code Repair](https://replit.com/blog/code-repair) | Fine-tuning a 7B coding model for automatic code repair |
| [How to train your own large language models](https://frontier.replit.com/llm-training/) | End-to-end data, model training and production deployment |
| [Replit research models](https://huggingface.co/replit) | Public model checkpoints |

**Study focus:** dataset scaling, code-specific training objectives and comparing specialist models with frontier models.

### 2.10. LinkedIn
**Domain:** Recruitment, professional networking and job search.

| Technical article | What you will learn |
| --- | --- |
| [How we built domain-adapted foundation GenAI models](https://www.linkedin.com/blog/engineering/generative-ai/how-we-built-domain-adapted-foundation-genai-models-to-power-our-platform) | EON model family, domain adaptation and alignment |
| [The training infrastructure behind AI-powered job search](https://www.linkedin.com/blog/engineering/infrastructure/the-training-infrastructure-behind-ai-powered-job-search-eight-x-faster-multi-teacher-distillation) | Multi-teacher knowledge distillation |
| [LinkedIn Engineering](https://www.linkedin.com/blog/engineering) | Ranking, retrieval and ML infrastructure |

**Study focus:** developing multiple specialized models on top of shared domain-specific model foundations.

### 2.11. Uber
**Domain:** Transportation, food delivery, search and recommendation.

| Technical article | What you will learn |
| --- | --- |
| [Open Source and In-House: How Uber Optimizes LLM Training](https://www.uber.com/gb/en/blog/open-source-and-in-house-how-uber-optimizes-llm-training/) | LoRA, QLoRA, training infrastructure and domain-specific fine-tuning |
| [Uber Engineering](https://www.uber.com/blog/engineering/) | ML deployment and Michelangelo infrastructure |

Uber reports using fine-tuned models to improve restaurant and item tagging, search understanding and customer preference interpretation.

### 2.12. Salesforce
**Domain:** Enterprise AI, CRM and function-calling models.

| Technical article | What you will learn |
| --- | --- |
| [xGen-small: Enterprise-ready Small Language Models](https://www.salesforce.com/blog/?p=112079) | Small model training, data curation, post-training and RL |
| [Salesforce xLAM models](https://huggingface.co/Salesforce) | Small action models, function calling and model checkpoints |
| [xLAM source code](https://github.com/SalesforceAIResearch/xLAM) | Agent model evaluation and implementation |

**Study focus:** specialized action models that can execute functions reliably rather than just generate fluent text.

### 2.13. Airbnb
#### Content classification and policy enforcement
SLM · Production

This is another particularly strong SLM success story, published on November 3, 2026.

| Metric | Reported result |
| --- | --- |
| Relative serving cost | ~1% of frontier APIs at production volume |
| F1 score after fine-tuning | 0.902 |
| Median latency | 35 ms, single GPU deployment |

Airbnb used hundreds of thousands of domain-specific examples, its internal GLOWC framework, vLLM and an NVIDIA RTX PRO 6000 GPU. It evaluated the classifier on 10,000 held-out weighted examples.

The cost advantage depends on sufficient production traffic.

**Read:** [Frontier quality at 1% of the cost: a production benchmark of LLM classifiers](https://airbnb.tech/ai-ml/frontier-quality-at-1-of-the-cost-a-production-benchmark-of-llm-classifiers/)

This article should be near the top of your reading list.

### 2.14. DoorDash
**Domain:** Food discovery, advertising, product metadata and delivery.

| Technical article | What you will learn |
| --- | --- |
| [Using small language models to serve more relevant DoorDash search ads](https://careersatdoordash.com/blog/small-language-models-to-serve-more-relevant-doordash-search-ads/) | Teacher–student architecture and compact relevance models |
| [Building food metadata with LLM juries, context optimization and multimodal AI](https://careersatdoordash.com/blog/building-food-metadata-with-llm-juries-context-optimization-multimodal-ai/) | Data curation and specialized metadata models |
| [DoorDash Engineering](https://careersatdoordash.com/engineering-blog/) | Search, recommendation and ML systems |

### 2.15. Instacart
**Domain:** E-commerce search and query understanding.

Instacart uses domain-adapted models to interpret complex and less frequent shopping queries.

**Read:** [Building the Intent Engine: How Instacart is Revamping Query Understanding with LLMs](https://company.instacart.com/tech-innovation/building-the-intent-engine-how-instacart-is-revamping-query-understanding-with-llms)

**Study focus:** semantic-role labeling, search intent and the relationship between fine-tuned models and search infrastructure.

### 2.16. eBay
**Domain:** Commerce-specialized language models.

eBay has explored customized Llama 3.1 models in 8B and 70B configurations.

**Read:** [Scaling Large Language Models for e-Commerce: The Development of a Llama-Based Customized LLM](https://innovation.ebayinc.com/stories/scaling-large-language-models-for-e-commerce-the-development-of-a-llama-based-customized-llm-for-e-commerce/)

**Study focus:** creating a shared domain foundation model for multiple downstream business applications.

### 2.17. Vercel
**Domain:** AI-generated software and automatic code repair.

Vercel's v0 composite model approach combines general-purpose generation with specialized correction models.

**Read:** [Introducing the v0 composite model family](https://vercel.com/blog/v0-composite-model-family)

**Study focus:** using a specialist model to repair the output of a generalist model without retraining the entire system.

X: [@v0](https://x.com/v0) · [@vercel](https://x.com/vercel).

### 2.18. Canva
**Domain:** AI-assisted visual design.

Canva Brush adapts vision-language capabilities for manipulating editable design elements.

**Read:** [Introducing Canva Brush, a vision-language model for design](https://www.canva.com/newsroom/news/canva-brush/)

**Study focus:** moving beyond flat image generation toward domain-specific, structured, editable outputs.

### 2.19. Booking.com and Amazon Science
**Domain:** Travel recommendations, descriptions and search filters.

Researchers explored transferring capabilities from a 70B teacher into TinyLlama 1.1B students.

**Read:** [Speeding up language models for travel applications](https://www.amazon.science/blog/speeding-up-language-models-for-travel-applications)

**Study focus:** knowledge distillation, speculative decoding and inference efficiency.

### Additional important articles from companies already mentioned
| Company | Technical article | Why read it |
| --- | --- | --- |
| Shopify | [Shopify's generative discovery model](https://shopify.engineering/generative-discovery) | Small generative models for search and recommendation |
| Intercom | [David vs Goliath: Are small LLMs any good?](https://fin.ai/research/david-vs-goliath-are-small-llms-any-good) | Specialized small models versus large general models |
| Coinbase | [Owning Intelligence, Part 3 — search Coinbase Engineering](https://www.coinbase.com/blog/landing/engineering) (original pasted link appears unrelated) | Actual RL post-training implementation |
| NVIDIA | [Fine-Tuning Small Language Models to Optimize Code Review Accuracy](https://developer.nvidia.com/blog/?p=94078) | Teacher–student training and iterative data improvement |
| Google | [Distilling Step-by-Step](https://research.google/blog/distilling-step-by-step-outperforming-larger-language-models-with-less-training-data-and-smaller-model-sizes/) | Distillation using teacher-generated rationales |

## 3. Extended directory: more industry case studies
These are additional organizations worth investigating. Some publish full engineering articles, while others disclose their process through infrastructure partners.

### Commerce, search and recommendation
| Company | Model / application | Technical reading |
| --- | --- | --- |
| Etsy | Qwen3-VL and BERT student models for relevance | [How Etsy uses LLMs to improve search relevance](https://www.etsy.com/codeascraft/how-etsy-uses-llms-to-improve-search-relevance) |
| Amazon | COSMO shopping-intent knowledge generation | [COSMO research and serving system](https://www.amazon.science/publications/cosmo-a-large-scale-e-commerce-common-sense-knowledge-generation-and-serving-system-at-amazon) |
| Walmart | Product attributes and catalogue understanding | [Walmart Global Tech](https://tech.walmart.com/) |
| Mercari | Dynamic product attribute extraction | [Mercari Engineering](https://engineering.mercari.com/en/) |
| Alibaba / Taobao | Product relevance and semantic search | [TaoSR1 research papers](https://arxiv.org/search/?query=TaoSR1&searchtype=all) |
| Alibaba / Alimama | Search advertisement relevance | [LORE research papers](https://arxiv.org/search/?query=Alimama+LORE&searchtype=all) |
| JD.com | Qwen-based query rewriting | [Query rewriting research](https://arxiv.org/search/?query=JD.com+query+rewriting&searchtype=all) |
| Flipkart | Product relevance and reward models | [Flipkart Engineering](https://blog.flipkart.tech/) |

### Productivity, software and customer service
| Company | Model / application | Technical reading |
| --- | --- | --- |
| Grammarly | CoEdIT, including 770M and 3B models | [State-of-the-art text editing with fewer parameters](https://www.grammarly.com/blog/engineering/coedit-text-editing/) |
| Decagon | Low-latency voice agents | [Engineering sub-second voice AI](https://www.together.ai/customers/decagon) |
| Upwork | Llama-based proposal generation | [AI proposal drafts for freelancers](https://fireworks.ai/customers/upwork-ai-proposal-drafts) |
| Cresta | Customer-service specialist models | [Fireworks customer case studies](https://fireworks.ai/customers) |
| Genspark | Post-trained deep research agents | [Fireworks customer case studies](https://fireworks.ai/customers) |
| ServiceNow | Now Assist, enterprise language models | [ServiceNow Research](https://www.servicenow.com/research/) |
| GitHub | Copilot code-completion models | [GitHub Engineering](https://github.blog/engineering/) |
| Zoom | Fine-tuned models for AI Companion | [Zoom AI](https://www.zoom.com/en/ai-assistant/) |

### Finance, healthcare, cybersecurity and industrial applications
| Company | Model / application | Technical reading |
| --- | --- | --- |
| Ambience Healthcare | Clinical documentation and medical coding | [Medical coding model research](https://www.ambiencehealthcare.com/blog/ambience-healthcare-s-ai-platform-surpasses-clinician-performance-by-27-in-medical-coding-powered-by-new-openai-breakthrough) |
| Abridge | Clinical speech recognition | [Abridge Engineering](https://tech.abridge.com/) |
| Rogo | Financial research and reasoning | [Rogo](https://rogo.com/) |
| Mendel AI | Clinical query interpretation | [Meta AI case studies](https://ai.meta.com/) |
| Heidi Health | Specialized clinical note generation | [Fireworks customer case studies](https://fireworks.ai/customers) |
| EXL | Llama 3.1 8B for medical claims | [AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/) |
| Experian | Small models for email automation | [Databricks customer stories](https://www.databricks.com/customers) |
| Intuit | Accounting agents | [Intuit Engineering](https://www.intuit.com/blog/technology/) |
| AT&T | Customer service, analytics and text-to-SQL | [AT&T models on Hugging Face](https://huggingface.co/ATT) |
| BMW | Incident analysis and root-cause matching | [AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/) |
| Cisco / Splunk | Foundation-Sec 8B security models | [Foundation-Sec-8B](https://huggingface.co/fdtn-ai/Foundation-Sec-8B) |
| SK Telecom | Korean telecom-specialized models | [SK Telecom Newsroom](https://news.sktelecom.com/en/) |
| Fujitsu / Cohere | Takane enterprise language model | [Cohere research](https://cohere.com/research) |
| Infosys | Infrastructure configuration generation | [NVIDIA Technical Blog](https://developer.nvidia.com/blog/) |

These expanded entries are discovery leads rather than independently verified commercial successes. Where a detailed technical article is not established, I have linked the relevant engineering portal or research search instead.

## 4. Companies in Southeast Asia
### Grab — A custom 1B vision-language model
This is a particularly valuable case for engineers working with Indonesian and Southeast Asian data.

Grab started with Qwen2-VL 2B, experimented with LoRA and full fine-tuning, and eventually developed its own lightweight vision-language model of approximately 1B parameters.

| Training phase | Approach |
| --- | --- |
| Experiment 1 | LoRA fine-tuning |
| Experiment 2 | Continued pretraining and full-parameter fine-tuning |
| Experiment 3 | Custom lightweight architecture |
| Data preparation | Synthetic OCR and human-reviewed document labels |
| Languages | Indonesian, Thai, Vietnamese and English |
| Reported outcome | Approximately comparable accuracy to the 2B model, with improved latency |

**Read:** [How we built a custom vision LLM to improve document processing at Grab](https://engineering.grab.com/custom-vision-llm-at-grab)

This article is exceptionally detailed about unsuccessful experiments, model selection, synthetic datasets, architectural modifications and the final training pipeline.

## 5. Specialist AI companies and startups
These companies are particularly interesting if you want to build your own AI company around post-training.

| Company | Application | Technical reading |
| --- | --- | --- |
| distil labs | Small expert agents | [Small expert agents from 10 examples](https://www.distillabs.ai/blog/small-expert-agents-from-10-examples/) |
| Knowunity | Educational AI classification | [Knowunity case studies](https://www.distillabs.ai/case-studies/) |
| Rocketgraph | Text-to-OpenCypher | [Specialized model case study](https://www.distillabs.ai/case-studies/) |
| Octodet | Cybersecurity log analysis | [Local cybersecurity agent case study](https://www.distillabs.ai/case-studies/) |
| Mantic | Forecasting agents | [Training a scalable forecasting agent](https://thinkingmachines.ai/news/training-a-scalable-forecasting-agent/) |
| Mantic | World-event prediction | [Training LLMs to predict world events](https://thinkingmachines.ai/news/training-llms-to-predict-world-events/) |
| Bridgewater | Financial intelligence and text-to-SQL | [One year of Tinker](https://thinkingmachines.ai/news/one-year-of-tinker/) |
| Method Financial | Banking data extraction | [Scaling 500M AI agents in production](https://ai.engineer/talks/zM9RYqCcioM-we-scaled-500m-ai-agents-in-production) |
| Arcee AI | Specialized open-weight models | [Arcee AI research blog](https://www.arcee.ai/blog) |
| Liquid AI | Efficient, adaptable small models | [Liquid AI research](https://www.liquid.ai/blog) |
| Redwood Research | AI control and RL | [Tinker research applications](https://thinkingmachines.ai/news/announcing-tinker/) |
| Cisco | Security-specialized 8B models | [Accelerating security operations with security-tuned models](https://blogs.cisco.com/security/accelerate-security-operations-with-ciscos-new-security-tuned-model) |
| AT&T | Telecom-specific models | [AT&T predictive and generative AI](https://h2oai.com/case-studies/att-h2o) |

The distil labs [case-study directory](https://www.distillabs.ai/case-studies/) contains several strong examples of small models outperforming substantially larger teachers on specific workloads. Its results are vendor-reported, so they should be treated as case-study evidence rather than independent evaluations.

## 6. AI research labs with open post-training recipes
Unlike most commercial companies, these organizations frequently publish weights, datasets, training configurations or research code.

| Organization | Project | Technical reading |
| --- | --- | --- |
| Hugging Face | SmolLM3 3B | [SmolLM3 technical release](https://huggingface.co/blog/smollm3) |
| Hugging Face | SmolLM2 | [SmolLM2 technical release](https://huggingface.co/blog/smollm2) |
| Hugging Face | Zephyr | [Zephyr 7B paper](https://arxiv.org/abs/2310.16944) |
| Ai2 | OLMo | [OLMo documentation](https://docs.allenai.org/models/olmo/index.html) |
| Ai2 | Olmicro | [Olmicro research](https://allenai.org/blog/olmicro) |
| Ai2 | Tülu 3 | [Tülu 3 training recipe](https://allenai.org/blog/tulu-3) |
| DeepSeek | R1 and distilled models | [DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948) · [Code and weights](https://github.com/deepseek-ai/DeepSeek-R1) |
| Alibaba | Qwen3 | [Qwen3 technical report](https://arxiv.org/abs/2505.09388) |
| Google DeepMind | Gemma | [Gemma technical documentation](https://ai.google.dev/gemma) |
| Google Research | Distilling Step-by-Step | [Technical article](https://research.google/blog/distilling-step-by-step-outperforming-larger-language-models-with-less-training-data-and-smaller-model-sizes/) |
| Microsoft | Phi-3 Mini | [Phi-3 technical report](https://arxiv.org/abs/2404.14219) |
| Microsoft | Phi-4 Mini | [Model card and technical details](https://huggingface.co/microsoft/Phi-4-mini-instruct) |
| NVIDIA | Nemotron | [NVIDIA model collection](https://huggingface.co/nvidia) |
| NVIDIA | ChipNeMo | [Domain-adapted chip-design models](https://arxiv.org/abs/2311.00176) |
| Stanford | Alpaca | [Instruction fine-tuning recipe](https://crfm.stanford.edu/2023/03/13/alpaca.html) |
| Stanford and collaborators | s1 | [Simple test-time scaling paper](https://arxiv.org/abs/2501.19393) · [Code](https://github.com/simplescaling/s1) |
| UC Berkeley | Sky-T1 | [Training reasoning models on a small budget](https://novasky-ai.github.io/posts/sky-t1/) |
| Shanghai AI Lab | OpenRLHF | [Training framework](https://github.com/OpenRLHF/OpenRLHF) |

Some of these models are larger than SLMs, but their training methods are transferable to smaller models.

## 7. People and independent developers to follow
These are people whose work can help you understand the technical process, rather than just follow model-release announcements.

**Maxime Labonne**

Specialization: fine-tuning, distillation, model merging and post-training.

[X](https://x.com/maximelabonne) · [LLM course](https://github.com/mlabonne/llm-course) · [Hugging Face](https://huggingface.co/mlabonne)

**Nathan Lambert**

Specialization: reinforcement learning, preference optimization and open post-training research.

[X](https://x.com/natolambert) · [Interconnects](https://www.interconnects.ai/) · [RLHF Book](https://rlhfbook.com/)

**Sebastian Raschka**

Specialization: language-model internals, training, instruction fine-tuning and practical experiments.

[X](https://x.com/rasbt) · [Research newsletter](https://magazine.sebastianraschka.com/) · [LLMs from scratch](https://github.com/rasbt/LLMs-from-scratch)

**Daniel Han**

Specialization: efficient fine-tuning, LoRA and reinforcement learning.

[Unsloth X](https://x.com/unslothai) · [GitHub](https://github.com/unslothai/unsloth) · [Training documentation](https://docs.unsloth.ai/)

**Andrej Karpathy**

Specialization: model-training fundamentals and small-scale experimentation.

[X](https://x.com/karpathy) · [nanochat](https://github.com/karpathy/nanochat) · [nanoGPT](https://github.com/karpathy/nanoGPT)

**Eric Hartford**

Specialization: open models, instruction tuning, datasets and Dolphin models.

[X](https://x.com/cognitivecompai) · [Hugging Face](https://huggingface.co/cognitivecomputations)

**Hamel Husain**

Specialization: evaluation-driven AI development, data quality and practical fine-tuning.

[X](https://x.com/HamelHusain) · [Technical articles](https://hamel.dev/)

**Jeffrey Wang**

Specialization: applied model training and proprietary AI infrastructure at Coinbase.

[X](https://x.com/jeffreyycwang) · [Coinbase Engineering](https://www.coinbase.com/blog/landing/engineering)

**Vuk Rosić**

Independent small-model reasoning experiments, including Qwen GRPO training.

[GitHub](https://github.com/vukrosic) · [Reasoning model training experiment](https://github.com/vukrosic/train-reasoning-llm)

### Company leaders and research accounts on X
| Account | Focus |
| --- | --- |
| [@brian_armstrong](https://x.com/brian_armstrong) | Coinbase's strategy for owning intelligence |
| [@tobi](https://x.com/tobi) | Shopify's AI engineering direction |
| [@MParakhin](https://x.com/MParakhin) | Shopify AI and technology |
| [@fal](https://x.com/fal) | Generative media post-training |
| [@cursor_ai](https://x.com/cursor_ai) | Coding models and online RL |
| [@thinkymachines](https://x.com/thinkymachines) | Tinker and post-training research |
| [@QwenLM](https://x.com/QwenLM) | Open base and instruction-tuned models |
| [@huggingface](https://x.com/huggingface) | Open models, datasets and tooling |
| [@Ai2_Institute](https://x.com/Ai2_Institute) | Reproducible model research |
| [@AirbnbEng](https://x.com/AirbnbEng) | Production AI engineering |
| [@amasad](https://x.com/amasad) | Replit's AI strategy |

### Live X research searches
- [SLM post-training experiments](https://x.com/search?q=%22small%20language%20model%22%20%22fine-tuning%22&f=live)
- [Small models outperforming frontier models](https://x.com/search?q=%22fine-tuned%22%20%22outperform%22%20model&f=live)
- [Qwen reinforcement learning](https://x.com/search?q=%22Qwen%22%20%22GRPO%22&f=live)
- [Coinbase owning intelligence](https://x.com/search?q=%22Coinbase%22%20%22post-training%22&f=live)
- [Shopify specialist models](https://x.com/search?q=%22Shopify%22%20%22task%20experts%22&f=live)
- [Harvey legal model research](https://x.com/search?q=%22Harvey%22%20%22post-training%22&f=live)
- [Production model distillation](https://x.com/search?q=%22distillation%22%20%22production%22%20LLM&f=live)
- [Fine-tuning cost experiments](https://x.com/search?q=%22fine-tuning%22%20%22training%20cost%22%20model&f=live)

I checked X-indexed search results, including discussion of the Coinbase experiment. Direct access to X posts remains limited, so these live searches are also provided for you to explore newer discussions yourself.

## 8. Platforms and frameworks to reproduce the experiments
### Managed training platforms
| Platform | Main capability | Documentation |
| --- | --- | --- |
| Thinking Machines Tinker | SFT, RL, programmable training | [Docs](https://tinker-docs.thinkingmachines.ai/) · [Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) |
| distil labs | Automated specialist SLM training | [Technical blog](https://www.distillabs.ai/blog/) |
| Fireworks AI | Fine-tuning and inference | [Documentation](https://docs.fireworks.ai/) |
| Together AI | Fine-tuning and dedicated inference | [Documentation](https://docs.together.ai/) |
| Anyscale | Distributed training and serving | [Documentation](https://docs.anyscale.com/) |
| Baseten | Model training and inference | [Documentation](https://docs.baseten.co/) |
| Predibase | LoRA training and deployment | [Documentation](https://docs.predibase.com/) |
| Applied Compute | Agent reinforcement learning | [Website](https://www.appliedcompute.com/) |

### Open-source frameworks
| Framework | Best for | Repository |
| --- | --- | --- |
| Unsloth | Memory-efficient SFT and RL | [GitHub](https://github.com/unslothai/unsloth) |
| Hugging Face TRL | SFT, DPO, GRPO | [GitHub](https://github.com/huggingface/trl) |
| PEFT | LoRA and parameter-efficient training | [GitHub](https://github.com/huggingface/peft) |
| Axolotl | Configurable model training | [GitHub](https://github.com/axolotl-ai-cloud/axolotl) |
| LLaMA-Factory | Multi-model fine-tuning | [GitHub](https://github.com/hiyouga/LLaMA-Factory) |
| SkyRL | Agent reinforcement learning | [GitHub](https://github.com/NovaSky-AI/SkyRL) |
| veRL | Distributed reinforcement learning | [GitHub](https://github.com/volcengine/verl) |
| OpenRLHF | Distributed RLHF | [GitHub](https://github.com/OpenRLHF/OpenRLHF) |
| Torchtune | PyTorch model post-training | [GitHub](https://github.com/pytorch/torchtune) |
| MergeKit | Model merging | [GitHub](https://github.com/arcee-ai/mergekit) |
| NeMo | Enterprise model training | [GitHub](https://github.com/NVIDIA/NeMo) |
| MLX-LM | Local training on Apple Silicon | [GitHub](https://github.com/ml-explore/mlx-lm) |

Tinker's [step-by-step tutorials](https://tinker-docs.thinkingmachines.ai/tutorials/) are an especially good starting point for understanding SFT and GRPO at the algorithm level without having to manage GPU clusters.

## 9. Large directories to discover even more companies
Bookmark these resources. They are useful for continuing this research beyond the examples above.

#### Recohut — Fine-Tuning Business Cases
76 documented fine-tuning programs

Filter by company, industry, model, technique and production status. Includes links to original engineering articles.

[Explore the casebook](https://docs.recohut.com/concepts/llm-fine-tuning/business-cases)

#### LLMs in Production
A curated GitHub collection of engineering articles covering real-world language-model applications.

[Explore GitHub repository](https://github.com/primaprashant/llms-in-production)

#### ZenML — LLMOps Database
Hundreds of production AI case studies, including fine-tuning, evaluation, distillation and model serving.

[Explore case-study database](https://www.zenml.io/llmops-database)

#### Hugging Face Papers
Discover recent publications about SLMs, reinforcement learning and post-training.

[Explore research papers](https://huggingface.co/papers)

#### AI Engineer
Technical conference talks from engineers building real-world AI systems.

[Explore engineering talks](https://www.ai.engineer/)

#### Awesome Small Language Models
Community-maintained collection of small models, research and supporting tools.

[Explore GitHub repository](https://github.com/agi-templar/Awesome-Small-Language-Model)

## 10. Your technical reading roadmap
I would not try to read everything at once. Instead, study the entire post-training lifecycle through selected company cases.

#### Post-Training Reading Tracker

#### Phase 1 — Understanding the business problem

- [ ] Airbnb — Frontier quality at 1% of the cost

- [ ] Coinbase — Owning Intelligence series

- [ ] Intercom — David vs Goliath

#### Phase 2 — Data preparation and evaluation

- [ ] Shopify — Teaching Sidekick to say no

- [ ] Grab — Custom vision LLM

- [ ] distil labs — Small expert agents

#### Phase 3 — SFT, LoRA and distillation

- [ ] Hugging Face — SmolLM3

- [ ] Pinterest — From Activity to Intent

- [ ] Replit — Code Repair

- [ ] Google — Distilling Step-by-Step

#### Phase 4 — Reinforcement learning

- [ ] Cursor — Tab online RL

- [ ] Harvey — Training a legal agent

- [ ] Shopify — Production-ready agentic systems

- [ ] Tinker — First RL tutorial

#### Phase 5 — Production infrastructure

- [ ] Netflix — Scaling LLM post-training

- [ ] Uber — Optimizing LLM training

- [ ] Shopify — Continual learning loop
## 11. What to document when reading each case study
To develop expertise in applied post-training, I would extract the same information from every article.

| Category | Questions to answer |
| --- | --- |
| Business problem | Why did they need a custom model? |
| Baseline | Which model or system were they replacing? |
| Base model | Why did they select that particular architecture and size? |
| Dataset | Where did their data come from? |
| Data quality | How did they filter, annotate and validate examples? |
| Synthetic data | Which teacher model generated the examples? |
| Training | SFT, LoRA, full fine-tuning, DPO or RL? |
| Reward | How did they define correct behavior? |
| Infrastructure | Which GPUs, libraries and training platforms? |
| Evaluation | What benchmarks and held-out datasets did they use? |
| Economics | Training cost and inference cost per successful task? |
| Deployment | How did they serve the model? |
| Experimentation | Did they conduct A/B testing? |
| Continual learning | How do they collect new examples and retrain? |
| Failures | What approaches did not work? |

## 12. The most relevant case studies for your work at MNC
Given your work on V+ Short, recommendation engines, search and generative media, these are the cases I would prioritize for practical implementation.

| Company | What you could reproduce |
| --- | --- |
| Netflix | Post-trained recommendation ranker |
| Pinterest | User-intent model based on viewing behavior |
| Shopify | Specialized models for multiple internal tasks |
| Grab | Indonesian multimodal content understanding |
| DoorDash | Automated microdrama metadata extraction |
| Airbnb | Low-latency content classification |
| Coinbase | Domain-specific decision models |
| Instacart | Indonesian natural-language search understanding |
| fal.ai | Specialized generative video models |
| Intercom | Customer-service models |

**My suggestion is to start with Airbnb, Pinterest, Coinbase, Shopify and Grab.** Together, they offer a particularly useful combination of business justification, dataset engineering, training techniques, evaluation and production deployment.

This directory is broad but not an exhaustive global census. Some companies do not disclose their training methods, weights or business outcomes, and some entries link to engineering portals rather than full reproducible recipes. The detailed primary-source articles should be your first priority.

There are also enough new developments in applied post-training that maintaining a weekly research digest would be worthwhile, focusing specifically on companies publishing technical processes and measurable results rather than general AI news.
