# TuturBench v0 results

Sounds human = share of judge votes (DeepSeek-V4.1-Flash, Kimi-K3, both orders) picking the system over base-strong as human-written; 0.50 = tie with it. Hard facts = names, numbers, prices, dates, places, links and conditions (DeepSeek-V4.1-Flash, build.HARD_FACT_PROMPT). Fair score = human votes counted only on answers that keep every hard fact. Hard facts are checked on Baseten for every row. Human votes on the Qwen3.5 rows come from Baseten; older rows were judged on the HF router (until 2026-12-07) or OpenRouter, which matched within noise (sft-v1-2364-orcheck re-scores sft-v1-2364).

| System | Fair score (human AND all hard facts) | Sounds human (familiar) | Sounds human (unseen) | Hard facts all kept | Hard facts added/changed | Hard facts dropped | AI phrases | Length out/in | Good text left alone |
|---|---|---|---|---|---|---|---|---|---|
| base-simple | 12% | 15% | 14% | 85% | 9% | 8% | 24% | 0.60 | 0% |
| base-strong | 21% | - | - | 41% | 38% | 46% | 12% | 0.36 | 0% |
| best1v4-280 | 23% | 32% | 26% | 73% | 7% | 23% | 6% | 0.37 | 67% |
| best2v4-102 | 22% | 32% | 27% | 72% | 6% | 25% | 9% | 0.35 | 67% |
| q35-v1-e2 | 31% | 44% | 36% | 74% | 3% | 25% | 5% | 0.40 | 94% |
| q35-v1-e3 | 30% | 43% | 32% | 72% | 5% | 25% | 6% | 0.37 | 92% |
| q35-v1-e4 | 28% | 40% | 36% | 72% | 8% | 24% | 6% | 0.40 | 94% |
| q35-v4s7-e2 | 30% | 42% | 38% | 72% | 6% | 25% | 8% | 0.36 | 94% |
| q35-v5-e2 | 35% | 46% | 44% | 74% | 6% | 23% | 6% | 0.39 | 100% |
| sft-1000 | 16% | 21% | 11% | 91% | 4% | 6% | 21% | 0.79 | 28% |
| sft-2152 | 14% | 19% | 12% | 88% | 4% | 9% | 23% | 0.81 | 61% |
| sft-2152-strong | 18% | 23% | 15% | 85% | 5% | 10% | 14% | 0.65 | 53% |
| sft-500 | 14% | 18% | 10% | 93% | 2% | 5% | 26% | 0.82 | 50% |
| sft-v1-2364 | 19% | 31% | 24% | 67% | 8% | 31% | 10% | 0.41 | 58% |
| sft-v1-2364-e3 | 24% | 33% | 27% | 71% | 5% | 27% | 8% | 0.41 | 61% |
| sft-v1-2364-e4 | 27% | 40% | 31% | 70% | 6% | 28% | 8% | 0.39 | 75% |
| sft-v1-2364-e4-bo4 | 27% | 36% | 30% | 79% | 5% | 19% | 7% | 0.39 | 75% |
| sft-v1-2364-orcheck | 21% | 32% | 24% | 75% | 8% | 22% | 10% | 0.41 | 58% |
| sft-v2-2538-e4 | 25% | 41% | 30% | 67% | 6% | 29% | 7% | 0.39 | 86% |
| teacher-bold | 42% | 58% | 56% | 74% | 9% | 20% | 7% | 0.37 | 22% |
| teacher-glm | 30% | 32% | 37% | 92% | 7% | 2% | 20% | 0.78 | 6% |
