---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
language: [uk]
license: gemma
library_name: transformers
tags: [math, ukrainian, lora, unsloth, distillation, program-of-thought]
---

# mamaylm-4b-ukr-math-pot-synth

MamayLM-Gemma-3-4B-IT fine-tuned with QLoRA to solve Ukrainian grade-5 math problems by writing a short
plan and a Python program that stores the result in `answer`; the program is executed outside the model
(tool use). Homework 4 of the UCU AI 2026 course ("Ukrainian School Math with Small LLMs").
This is the **final model** of the homework (teacher solutions + verified synthetic problems).

## Base model
[INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)

## Training data (7,781 conversations)
* **Teacher solutions (2,218 + 1).** For the 1,144 training rows of the competition `train.csv` that are not in my
  validation split, **Qwen3-4B** (thinking off) received the same prompt as the student, 4 samples at T = 0.7.
  The Python code was executed and only solutions whose result equals the gold answer were kept (≤ 2 per problem);
  1,143 rows were solved this way. The remaining row was solved with the gold answer shown as a hint (code that
  hard-codes the answer was rejected; the hint is not part of the training prompt).
* **Synthetic problems (5,562 solutions of 2,781 problems).** Qwen3-4B wrote 3 new problems per training row
  (same skill, new numbers/story; 3,044 in total). A problem was kept only if at least 3 of 4 Qwen3 programs agreed
  and an independent chain-of-thought answer matched (91 % kept). Problems identical to a validation or test
  statement were removed (whitespace-normalized match; 3 test statements that differ only in apostrophe/dash
  characters were not caught — see the report).
No proprietary models were used to create or label data. Test answers were never used.

## Training setup
Unsloth, 4-bit base, LoRA r = 16, alpha = 16, dropout 0, all attention and MLP projections of the language model
(vision tower frozen); 2 epochs (974 steps), learning rate 2e-4, cosine schedule, effective batch 16,
max length 1536, loss on assistant tokens only. One NVIDIA T4 on Kaggle; Gemma 3 cannot train in float16 and the
T4 has no bfloat16, so training ran in float32 (5.7 h).

## Validation accuracy
Fixed validation split: 382 rows of `train.csv`, 25 % stratified by skill (seed 42), never used for training.

| setup | accuracy |
|---|---|
| base MamayLM-4B, chain-of-thought prompt | 85.6 % |
| best prompting (Gemma-3-4B, few-shot program-of-thought) | 97.6 % |
| **this model, greedy** | **99.48 %** |
| **this model, 5 samples (T = 0.7) + majority vote** | **100.0 %** |

On the competition test set this model with 5-sample voting scored **1.00000** on the public leaderboard.

## Usage
Prompt: `hw4.prompts.POT` from the repository (Ukrainian instructions + `Задача: <statement>`); extract the last
```` ```python ```` block, run it, read `answer`. On a T4 run it in float32 (vLLM refuses float16 for Gemma 3).

## Code and report
https://github.com/Sophiamandryk/hw4-ukr-math
