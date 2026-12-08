---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: TODO Your Name
course: Artificial Intelligence · UCU
date: 2026-12-13
---
**Kaggle:** <team name> · **Final submissions:** `submission_<A>.csv` (fine-tuned MamayLM, PoT + self-consistency), `submission_<B>.csv` (<second choice>)
**Model:** [hf.co/sophiamandryk/mamaylm-4b-ukr-math-pot-synth](https://huggingface.co/sophiamandryk/mamaylm-4b-ukr-math-pot-synth) · **Code:** [`code/`](code/) in this repository

> Numbers marked TODO are filled from the notebooks' outputs (`outputs/*.csv` of the notebooks).

## 1. Setup

All comparisons use one fixed split of `train.csv`: 25 % stratified by skill (seed 42) → **val = 382 rows**,
**trn = 1,144 rows**. trn is the only source of few-shot examples and training data; val is used only for
measuring; test is used once, for the final predictions.

**Answer normalization.** Predictions are converted to an exact `Fraction` and printed in the canonical format.
On train, the choice between decimal and fraction is fully determined by the statement: a non-integer answer
is a decimal iff the statement contains a decimal number (160/160 rows; e.g. `926 : 1000 → 463/500`,
`26,38 − 23,3 → 3.08`). This rule only decides how the model's number is printed.

## 2. Inference and prompting (notebook 02)

Both models were run with vLLM (float16 passed / failed the overflow check → TODO) with greedy decoding and 7 strategies.
In **PoT (tool use)** the model writes a short plan and a Python block that stores the result in `answer`;
we execute it in a sandboxed subprocess (5 s timeout) with `Fraction`, `math`, `gcd`, `lcm` available.
The prompt tells the model to avoid floats and `round()` (Python rounds half to even, unlike school rules).

| strategy | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| zero-shot | TODO | TODO |
| CoT | TODO | TODO |
| plan-and-solve | TODO | TODO |
| few-shot CoT (3 same-skill trn examples) | TODO | TODO |
| PoT (tool use) | TODO | TODO |
| few-shot PoT (3 verified teacher solutions) | TODO | TODO |
| self-consistency, 5 PoT samples | TODO | TODO |
| hybrid vote: PoT + 5 samples + CoT | TODO | TODO |

**Error analysis** (per-skill table and heat map in Appendix A). With CoT, most errors are arithmetic:
TODO (e.g. multi-digit subtraction with borrowing, decimal alignment, reducing fractions, rounding up
over 9s). Matching wrong answers with the `typical_errors` field shows which misconceptions the model shares
with students: TODO (top 3 ids with counts). PoT removes almost all calculation errors; its remaining errors are
*reading* errors (wrong number copied, `:` taken as ratio, asked quantity confused — e.g. numerator vs.
denominator, quotient vs. remainder), unit conversion direction, and TODO % code crashes.

## 3. Fine-tuning (notebooks 01, 03)

**Teacher data (distillation from Qwen3-4B).** Qwen3-4B (thinking off) receives the *student's* PoT
prompt for each trn problem; 4 samples at T = 0.7; code is executed and only programs that reproduce the
gold answer are kept (≤ 2 per problem). Unsolved problems get a second pass with the gold answer as a hint
(hard-coded answers rejected; hint not stored). Coverage: TODO / 1,144 problems, TODO solutions.
For reference, Qwen3-4B PoT greedy reaches TODO % on val (it is never used on val/test predictions).

**Synthetic problems (bonus).** Qwen3-4B wrote 3 new problems per trn row (same skill, new numbers/story).
A problem is kept only if ≥ 3 of 4 teacher programs agree and an independent CoT answer matches;
statements equal to any val/test statement are dropped. Kept: TODO of TODO (TODO %).

**SFT.** Unsloth QLoRA on MamayLM-4B (4-bit base, r = 16 on all attention/MLP projections of the
language model, 2 epochs, lr 2e-4, effective batch 16, loss on assistant tokens only), one T4, ≈ TODO min.

| model (val, PoT) | greedy | SC@5 | greedy + SC@8 |
|---|---|---|---|
| MamayLM base, best prompting | TODO | TODO | – |
| LoRA, teacher data only | TODO | TODO | TODO |
| LoRA, teacher + synthetic | TODO | TODO | TODO |

## 4. What did not work

* TODO — e.g. plan-and-solve was not better than plain CoT for these short problems;
  few-shot CoT built from `steps` mostly helped the answer format, not arithmetic.
* TODO — e.g. Gemma 3 in float16 on T4 / vLLM issue and the fix.
* TODO — e.g. self-consistency on CoT gave a smaller gain than on PoT, because CoT errors are
  correlated (the same carry mistake is repeated across samples).
* TODO — anything else you tried (DPO with `typical_errors`, larger r, 3 epochs, ...).

## 5. Final model and how to run

Final: **TODO** (val TODO %, public LB TODO %). Selected by val accuracy only.

1. `code/notebooks/01_teacher_data.ipynb` (T4, vLLM) → `teacher_trn.parquet`, `synthetic.parquet`
2. `code/notebooks/02_prompting.ipynb` (T4 x2, vLLM) → prompting tables
3. `code/notebooks/03_finetune_lora.ipynb` (T4, Unsloth) → LoRA + merged model on Hugging Face
4. `code/notebooks/04_eval_and_submit.ipynb` (T4 x2, vLLM) → `submission.csv`

`cd code && pytest tests` checks answer normalization (all train answers are fixed points), the sandbox, voting and
submission alignment.

---

## Appendix A. Per-skill validation accuracy

TODO: paste the table from `per_skill_final.csv`.

![Validation accuracy per skill](images/per_skill_heatmap.png)

## Appendix B. Example PoT solution of the fine-tuned model

TODO: one val example.
