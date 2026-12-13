# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: modal, baseten, nebius, openrouter, lovable, white-circle
- Team lead: @davidwinalda
- Branch of the public fork that holds the final code: work

## Links

- Write-up: https://huggingface.co/spaces/davidwinalda/TuturLM-writeup
- Model: https://huggingface.co/davidwinalda/TuturLM-Qwen3.5-4B-LoRA
- Data: https://huggingface.co/datasets/davidwinalda/TuturData
- Benchmark: https://huggingface.co/datasets/davidwinalda/TuturBench
- Demo (Tutur Studio): https://tutur-studio.lovable.app
- Demo front-end source (Lovable project, synced to GitHub): https://github.com/davidwinalda/tutur-studio
- Post on X: https://x.com/davwinx/status/2132211464169787416

## What changed and why

TuturLM is Qwen3.5-4B with a LoRA adapter (r64, alpha 128), trained with Halo SFT (`competition/tutur/training/tuturlm-v5.yaml`). It is an editor: it takes an Indonesian draft from any AI assistant and rewrites it so it reads like a person wrote it, while keeping every hard fact (prices, dates, names, conditions). It is trained on TuturData, 2,364 pairs of a stiff AI draft and the text a person would write for the same request, built by `competition/tutur/data/build.py`. Base Qwen3.5-4B, given the same instruction, rarely reads human and invents or changes a hard fact in about a quarter of its answers.

## Result

TuturBench v0 fair score (%): the share of 276 exam items where both LLM judges pick the answer as written by a person and no hard fact is added, changed or missing.

- Base Qwen3.5-4B: 4.4. TuturLM: 32.0 (mean of exam seeds 7, 8, 9; training seed 42).
- Conditions: temperature 0.7, top_p 0.95, thinking off, max 1536 new tokens, same instruction for both; judges DeepSeek-V4.1-Flash and Kimi-K3, fact checker DeepSeek-V4.1-Flash, on Baseten Model APIs; one H100.
- Per seed: 4.5 → 35.0, 4.0 → 31.6, 4.6 → 29.4.
- Sounds human 4.7 → 43.7. Hard facts all kept 70.4 → 71.7. Hard fact invented or changed 26.5 → 4.7. Hard fact dropped 7.8 → 26.0 (worse). AI phrases left 84.0 → 6.0. Good text left alone 0.0 → 97.0.
- TuturLM at temperature 0.3: 30.2.

## How to reproduce

```bash
python competition/tutur/bench/eval_tutur.py --adapter davidwinalda/TuturLM-Qwen3.5-4B-LoRA --seed 7
```

One GPU (measured on H100), about 90 minutes per seed: answering takes a few minutes, judging about 75 because Baseten allows 12 requests per minute per model. Judging needs BASETEN_API_KEY. Drop `--adapter` to score the base model.

## What it builds on

Nothing beyond the base model, Halo and the third-party data listed in the writeup (r/indonesia comments, CC BY 4.0; Tokopedia reviews, Apache-2.0).

## Limits

TuturLM drops a hard fact in 26% of answers (base Qwen invents one in 26.5%). It still picks an odd word sometimes, most in dialog and narration. It edits drafts and was not trained to write from scratch. The judges are LLMs and missed most grammar slips and forced slang that a native speaker found, so the score is relative, not a guarantee of publish-ready text. v5's genres were chosen after an exam run. It follows some instructions hidden in a draft (3 of 6), so the demo checks drafts with White Circle first.

## Acknowledgment

- Rules read and accepted by: @davidwinalda, 2026-12-05
