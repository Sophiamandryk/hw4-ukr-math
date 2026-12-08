---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
language: [uk]
license: gemma
library_name: transformers
tags: [math, ukrainian, lora, unsloth, distillation, program-of-thought]
---

# {{RUN_NAME}}

MamayLM-Gemma-3-4B-IT fine-tuned (QLoRA) to solve Ukrainian grade-5 math word problems by
writing a short plan and a Python program that stores the result in `answer`.
The program is executed outside the model (tool use). Homework 4, UCU AI 2026.

## Base model
[INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)

## Training data ({{N_TRAIN}} conversations; sources: {{SOURCES}})
* **teacher** – solutions by **Qwen3-4B** (thinking off) for 1,144 problems of the competition
  `train.csv` (the 382-row validation split is excluded). 4 samples at T=0.7 per problem; the
  Python code was executed and only solutions whose result equals the gold answer were kept (≤2 per problem).
* **teacher_hint** – for problems with no correct sample, Qwen3-4B was shown the gold answer and had
  to write code that computes it; hard-coded answers were rejected; the hint is not in the training prompt.
* **synthetic** – new problems written by Qwen3-4B from train examples (same skill, new numbers/story).
  Kept only if ≥3 of 4 Qwen3 programs agree and an independent Qwen3 chain-of-thought answer matches.
  Statements identical to any validation/test statement were removed.

No proprietary models were used to create or label data. Test data was not used.

## Training setup
Unsloth, 4-bit base, LoRA r={{R}}, alpha={{R}}, dropout 0, all attention+MLP projections of the
language model (vision tower frozen), {{EPOCHS}} epochs, lr {{LR}}, cosine schedule, warmup 5%,
effective batch 16, max length 1536, loss on assistant tokens only. 1× NVIDIA T4 (Kaggle).

## Prompt format
The user prompt is `hw4.prompts.POT` (Ukrainian instructions + `Задача: <statement>`), see the repository.

## Validation accuracy (382 rows of train.csv, stratified by skill)
| setup | accuracy |
|---|---|
| base MamayLM, best prompting | TODO |
| this model, greedy | TODO |
| this model, self-consistency | TODO |

## Code
https://github.com/Sophiamandryk/hw4-ukr-math
