---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Софія Мандрик
course: Artificial Intelligence · UCU
date: 2026-12-11
---

**Final model:** [sophiamandryk/mamaylm-4b-ukr-math-pot-synth](https://huggingface.co/sophiamandryk/mamaylm-4b-ukr-math-pot-synth) (LoRA adapter: [`…-synth-lora`](https://huggingface.co/sophiamandryk/mamaylm-4b-ukr-math-pot-synth-lora)) ·
**Selected submission:** `submission.csv` from `code/notebooks/04_eval_and_submit.ipynb` — public LB **1.00000** ·
**Code:** [`code/`](code/)

## 1. Setup

All comparisons use one fixed split of `train.csv` (25 % stratified by skill, seed 42): **val = 382** rows for
measuring, **trn = 1,144** rows as the only source of few-shot examples and training data. Test is used once.

*Answer format.* Every prediction is converted to an exact `Fraction` and printed canonically. On train, a
non-integer answer is a decimal **iff the statement contains a decimal number** (160/160 rows:
`926 : 1000 → 463/500`, `26,38 − 23,3 → 3.08`), so the printer follows this rule. It only decides how the
model's number is written; all 1,526 train answers are fixed points of the normalizer (unit test).

*Tool use (PoT).* The model writes a short plan and a Python block that stores the result in `answer`; we run it in
a subprocess (5 s timeout) with `Fraction`, `math`, `gcd`, `lcm`. The prompt forbids floats and `round()`
(Python rounds half to even, school rounding does not).

## 2. Inference and prompting (notebook 02)

Both base models, greedy decoding, val accuracy (%):

| strategy | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| zero-shot (answer only) | 69.1 | 70.9 |
| chain-of-thought | 79.6 | 85.6 |
| plan-and-solve | 90.8 | 93.7 |
| few-shot CoT (3 same-skill trn rows, `steps` → answer) | 83.0 | 72.5 |
| PoT (tool use) | 89.3 | 64.1 |
| few-shot PoT (3 same-skill verified teacher solutions) | **97.6** | **97.1** |
| self-consistency, 5 PoT samples (T = 0.7) | 92.4 | 86.1 |
| hybrid vote: PoT + 5 samples + CoT | 92.4 | 92.1 |

Our CoT numbers are close to the organizers' reference (81.1 / 84.3 on test). Per-skill accuracy is in Appendix A.

**Error analysis.** Only 6 of MamayLM's 55 CoT errors match a human misconception from `typical_errors`
(e.g. `cut_off`, `fraction_digits_as_integers`); the rest are model slips. Typical slips: carries
(`468 × 64 → 30952`), sign (`641 − 638 → −3`), rounding (`37669 → 37000` to thousands), answering the wrong
quantity (asked for the denominator of `45/120` reduced → `5/8`; asked for the fractional part of `32/3` → `10`),
inverse percentages (`25 % = 190 грн` → `475/2`). Decimals are worst: Gemma CoT gets D-ADD 36 %, D-SUB 53 %.
PoT removes calculation errors (D-ADD, N-ADD/SUB/MUL-MULTI → 100 %) but adds *format* failures: 25 % of
MamayLM's PoT answers were missing (no code block, or the code crashed: 24 `ImportError`, 10 `ValueError`).
Three same-skill teacher solutions in the prompt fix the format and give the best prompting result. The hardest
skills without teacher examples are N-ROUND, U-MASS, F-REDUCE and F-MIXED — mostly misreading *what* is asked.

## 3. Fine-tuning: distillation from Qwen3-4B (notebooks 01, 03)

**Teacher data.** Qwen3-4B (thinking off; 96.1 % PoT on val, reference only) got the *student's* PoT prompt for
every trn row, 4 samples at T = 0.7. The code was executed and only programs that reproduce the gold answer were
kept (≤ 2 per problem): 1,143/1,144 rows solved, **2,218 solutions**; the last row was solved with the answer as a
hint (hard-coded answers rejected, hint not kept in the prompt).

**Synthetic problems (bonus).** Qwen3 wrote 3 new problems per trn row (same skill, new numbers/story): 3,044.
A problem was kept only if ≥ 3 of 4 Qwen3 programs agreed **and** an independent CoT answer matched: **2,781
kept (91 %), 5,562 solutions**. Problems identical to a val/test statement were removed. *Caveat found afterwards:*
the filter normalized only whitespace, so 3 test (0.08 %) and 1 val statement survived that differ from a
synthetic one only by `’`/`'` or `–`/`-` (e.g. "Знайди об’єм куба з ребром 8 дм."). Their answers were Qwen's,
not test labels; the filter in the repository is now fixed, the submitted model was not retrained.

**SFT.** Unsloth QLoRA on MamayLM-4B (4-bit base, r = 16, α = 16, all attention + MLP projections of the
language model, vision tower frozen), 2 epochs, lr 2e-4, cosine, effective batch 16, loss on assistant tokens
only. Gemma 3 cannot train in float16 and T4 has no bfloat16, so Unsloth trains in float32: the 7,781-example run
took 974 steps / 5.7 h (loss 0.60 → 0.10, Appendix B).

| model (val, PoT) | greedy | 5 samples, vote | greedy + 5 samples |
|---|---|---|---|
| best prompting (Gemma-3, few-shot PoT) | 97.6 | – | – |
| LoRA, teacher data (2,219 examples) | 98.95 | 99.48 | 99.48 |
| LoRA, teacher + synthetic (7,781) | 99.48 | **100.0** | **100.0** |

Fine-tuning beats the best prompt by 1.4–2.4 points, and the student beats its teacher (96.1 %) because it only
saw verified solutions. Synthetic data adds +0.5 points greedy and fixes the last P-PCT/U-MASS errors.
**Final configuration** (chosen on val): synthetic model, 5 sampled programs, majority vote → public LB 1.00000.

## 4. What did not work

* **Few-shot CoT from `steps`** hurt MamayLM (85.6 → 72.5): the exemplars contain intermediate numbers but no
  reasoning, so the model copied the terse format and skipped the reasoning. Plan-and-solve helped much more.
* **Plain PoT for MamayLM** (64.1 %): it often wrote prose or broken imports instead of runnable code.
  Self-consistency recovers part of it (86.1 %), teacher examples or fine-tuning fix it.
* **Self-consistency** gives only +3 points for Gemma at ≈ 4.5× the generation time; adding the CoT answer to
  the vote (hybrid) helps only MamayLM, whose PoT samples often fail.
* **Inference on T4.** vLLM 0.35 refuses float16 for Gemma 3 (overflow) and T4 has no bfloat16, so models run in
  float32 over both T4s (tensor parallel). Two more failures followed: Triton attention needed 80 KB of
  shared memory for head size 256 in float32 (T4: 64 KB) — fixed by 16-row KV tiles; and the KV cache got
  0.1–0.36 GiB — fixed by smaller prefill chunks and a fixed 3.2 GiB cache. Five failed runs in total.

## 5. How to run

Kaggle, notebooks in `code/notebooks/` (each clones this repository): `01_teacher_data` (T4 x2, ≈ 2 h) →
`02_prompting` (T4 x2, ≈ 1.7 h) → `03_finetune_lora` (T4, `USE_SYNTH=False` ≈ 1.7 h, `True` ≈ 6 h) →
`04_eval_and_submit` (T4 x2, ≈ 5 h) → `submission.csv`. CPU checks: `cd code && pytest tests`
(normalizer, sandbox, voting, submission alignment).

---

## Appendix A. Prompting: validation accuracy per skill (%)

![Validation accuracy per skill](images/per_skill_heatmap.png)

Full table (16 runs × 29 skills): `per_skill_prompting.csv` in the output of notebook 02.
With fine-tuning, every skill is at 100 % except P-PCT (80–93 %) and U-MASS (92.9 %) for the teacher-only model;
the synthetic model is at 100 % everywhere with 5 samples.

## Appendix B. Training loss (teacher + synthetic)

![Training loss](images/loss_synth.png)

## Appendix C. A solution of the fine-tuned model (val)

> Нам потрібно знайти остачу від ділення числа 121 на 7. Для цього виконаємо ділення з остачею […]
> ```python
> answer = 121 % 7
> ```
