---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
language: [uk]
license: gemma
library_name: transformers
tags: [math, ukrainian, lora, unsloth, distillation, program-of-thought]
---

# mamaylm-4b-ukr-math-pot

MamayLM-Gemma-3-4B-IT fine-tuned with QLoRA to solve Ukrainian grade-5 math problems by writing a short
plan and a Python program that stores the result in `answer`; the program is executed outside the model
(tool use). Homework 4 of the UCU AI 2026 course ("Ukrainian School Math with Small LLMs").
Ablation: trained on teacher solutions only (no synthetic problems); the final model is `mamaylm-4b-ukr-math-pot-synth`.

## Base model
[INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)

## Training data (2,219 conversations)
* **Teacher solutions (2,218 + 1).** For the 1,144 training rows of the competition `train.csv` that are not in my
  validation split, **Qwen3-4B** (thinking off) received the same prompt as the student, 4 samples at T = 0.7.
  The Python code was executed and only solutions whose result equals the gold answer were kept (≤ 2 per problem);
  1,143 rows were solved this way. The remaining row was solved with the gold answer shown as a hint (code that
  hard-codes the answer was rejected; the hint is not part of the training prompt).

No proprietary models were used to create or label data. Test answers were never used.

## Training setup
Unsloth, 4-bit base, LoRA r = 16, alpha = 16, dropout 0, all attention and MLP projections of the language model
(vision tower frozen); 2 epochs (278 steps), learning rate 2e-4, cosine schedule, effective batch 16,
max length 1536, loss on assistant tokens only. One NVIDIA T4 on Kaggle; Gemma 3 cannot train in float16 and the
T4 has no bfloat16, so training ran in float32 (≈ 1.5 h).

## Validation accuracy
Fixed validation split: 382 rows of `train.csv`, 25 % stratified by skill (seed 42), never used for training.

| setup | accuracy |
|---|---|
| base MamayLM-4B, chain-of-thought prompt | 85.6 % |
| best prompting (Gemma-3-4B, few-shot program-of-thought) | 97.6 % |
| **this model, greedy** | **98.95 %** |
| **this model, 5 samples (T = 0.7) + majority vote** | **99.48 %** |

## Usage
Prompt: `hw4.prompts.POT` from the repository (Ukrainian instructions + `Задача: <statement>`); extract the last
```` ```python ```` block, run it, read `answer`. On a T4 run it in float32 (vLLM refuses float16 for Gemma 3).

## Code and report
https://github.com/Sophiamandryk/hw4-ukr-math
