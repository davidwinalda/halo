# TuturBench v0 results

Sounds human = share of judge votes (DeepSeek-V4.1-Flash, Kimi-K3, both orders) picking the system over base-strong as human-written; 0.50 = tie with it. Hard facts = names, numbers, prices, dates, places, links and conditions (DeepSeek-V4.1-Flash, build.HARD_FACT_PROMPT). Fair score = human votes counted only on answers that keep every hard fact. Judges ran on the HF router until 2026-12-07, then on OpenRouter (sft-v1-2364-orcheck re-scores sft-v1-2364 there: same numbers within noise).

| System | Fair score (human AND all hard facts) | Sounds human (familiar) | Sounds human (unseen) | Hard facts all kept | Hard facts added/changed | Hard facts dropped | AI phrases | Length out/in | Good text left alone |
|---|---|---|---|---|---|---|---|---|---|
| base-simple | 12% | 15% | 14% | 85% | 9% | 8% | 24% | 0.60 | 0% |
| base-strong | 25% | - | - | 50% | 35% | 34% | 12% | 0.36 | 0% |
| best1v4-280 | 23% | 32% | 26% | 73% | 7% | 23% | 6% | 0.37 | 67% |
| best2v4-102 | 22% | 32% | 27% | 72% | 6% | 25% | 9% | 0.35 | 67% |
| sft-1000 | 16% | 21% | 11% | 91% | 4% | 6% | 21% | 0.79 | 28% |
| sft-2152 | 15% | 19% | 12% | 92% | 4% | 5% | 23% | 0.81 | 61% |
| sft-2152-strong | 18% | 23% | 15% | 85% | 5% | 10% | 14% | 0.65 | 53% |
| sft-500 | 14% | 18% | 10% | 93% | 2% | 5% | 26% | 0.82 | 50% |
| sft-v1-2364 | 21% | 31% | 24% | 77% | 8% | 19% | 10% | 0.41 | 58% |
| sft-v1-2364-e3 | 26% | 33% | 27% | 76% | 5% | 22% | 8% | 0.41 | 61% |
| sft-v1-2364-orcheck | 21% | 32% | 24% | 75% | 8% | 22% | 10% | 0.41 | 58% |
| teacher-bold | 48% | 58% | 56% | 84% | 6% | 11% | 7% | 0.37 | 22% |
| teacher-glm | 30% | 32% | 37% | 92% | 7% | 2% | 20% | 0.78 | 6% |
