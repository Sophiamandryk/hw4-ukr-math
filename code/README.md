# HW4 · Ukrainian School Math with Small LLMs (UCU AI 2026)

Make Gemma-3-4B / MamayLM-4B solve Ukrainian grade-5 math. Approach: **tool use (program-of-thought)** —
the model writes a short plan + Python that sets `answer`, we execute it — plus **LoRA distillation
from Qwen3-4B** (verified teacher solutions + verified synthetic problems) and **self-consistency** voting.

Report: [`../report.md`](../report.md), published by the template's GitHub Pages workflow.
All code lives in this `code/` folder; the template's own files (`index.html`, `assets/`, `.github/`) are untouched, as the template rules require.

```
src/hw4/
  data.py       load CSVs, fixed val split (25 %, stratified, seed 42)
  answers.py    answer extraction + canonical format (int / 17.7 / 9/10)
  executor.py   sandboxed execution of model-written code
  prompts.py    zero-shot, CoT, plan-solve, few-shot CoT, PoT, few-shot PoT
  llm.py        vLLM / Unsloth generation wrapper, float16 sanity check
  pipeline.py   run a strategy, majority vote, hybrid, submission
  evaluate.py   accuracy, per-skill tables, error labels from typical_errors
  teacher.py    Qwen3 rejection sampling, rationalization, synthetic problems
notebooks/                  executed Kaggle versions (vLLM/pip log lines trimmed)
  01_teacher_data.ipynb     Qwen3-4B teacher data + synthetic problems   (T4 x2, vLLM, ≈ 2 h)
  02_prompting.ipynb        both models × 8 strategies on val            (T4 x2, vLLM, ≈ 1.7 h)
  03_finetune_lora.ipynb    QLoRA SFT + push to HF; shown: USE_SYNTH=True (T4, Unsloth, ≈ 6 h)
  04_eval_and_submit.ipynb  fine-tuned models on val, test → submission.csv (T4 x2, vLLM)
model_cards/                Hugging Face model cards of the two published models
tests/          pytest (CPU)
scripts/        build_notebooks.py (source the notebooks were generated from — re-running it overwrites the
                executed notebooks), smoke_test.py (CPU run with a fake model)
```

## Run

1. Push this repo (public) and set `REPO_URL` in the setup cell of each notebook, `HF_USER` in 03/04.
2. Kaggle: import each notebook, attach the competition data, Internet on, accelerator as noted above.
   Add an `HF_TOKEN` secret (write) for notebook 03.
3. Order: 01 → 02 → 03 (run twice: `USE_SYNTH=False`, `True`) → 04. Attach outputs of earlier notebooks
   as inputs of later ones (Add Input → Notebook output).

Local checks (no GPU): `pip install -r requirements.txt && pytest -q tests && python scripts/smoke_test.py`.

## Rules compliance
* Test answers come only from Gemma-3-4B / MamayLM-4B (base or my LoRA). Qwen3-4B is used only as a teacher
  on train rows and self-generated problems.
* The model solves; code only executes the model's program and formats the number.
* No proprietary LLMs label/generate/solve data. No external copies of the dataset. Test rows are never used for tuning.
