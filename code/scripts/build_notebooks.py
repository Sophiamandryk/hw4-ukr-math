"""Generates notebooks/*.ipynb (keeps notebook code in one reviewable place).
Run: python scripts/build_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''# --- setup: works on Kaggle (clones this repo) and locally (../src) ---
import os, sys, subprocess
from pathlib import Path
REPO_URL = "https://github.com/Sophiamandryk/hw4-ukr-math.git"
ON_KAGGLE = Path("/kaggle/working").exists()
if ON_KAGGLE and not Path("repo").exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "repo"], check=True)
sys.path.insert(0, "repo/code/src" if ON_KAGGLE else "../src")
OUT = Path("/kaggle/working") if ON_KAGGLE else Path("../outputs")
OUT.mkdir(exist_ok=True, parents=True)

import pandas as pd
pd.set_option("display.max_colwidth", 120)
from hw4.data import load, split
train, test, sample = load()
trn, val = split(train)   # fixed split (seed 42, 25% stratified by skill) for ALL comparisons
print(f"trn={len(trn)}  val={len(val)}  test={len(test)}")'''

HF_LOGIN = '''# HF token: Kaggle → Add-ons → Secrets → HF_TOKEN (write access)
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:   # needed: google/gemma-3-4b-it is gated (accept the license on its HF page first)
    from huggingface_hub import login
    login(HF_TOKEN)
else:
    print("WARNING: no HF_TOKEN - gated models will fail to download")'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def save(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / name)
    print("wrote", name)


# ---------------------------------------------------------------- 01 prompting
save("02_prompting.ipynb", [
    md("""
# 02 · Inference & prompting: Gemma-3-4B vs MamayLM-4B

Both models, the same validation split (382 rows of train.csv, stratified by skill), 7 strategies:

| strategy | idea |
|---|---|
| `zero_shot` | answer only |
| `cot` | step-by-step reasoning, then `Відповідь: <число>` |
| `plan_solve` | plan → solve → check |
| `fewshot_cot` | 3 same-skill examples from *trn* (statement → steps → answer) |
| `pot` | **tool use**: the model writes Python, we execute it |
| `fewshot_pot` | `pot` + 3 same-skill verified teacher solutions from *trn* (needs notebook 01 output) |
| `sc_pot` | self-consistency: 5 sampled PoT programs (T=0.7) + majority vote |
| `hybrid` | vote over greedy PoT + 5 PoT samples + greedy CoT |

Kaggle: accelerator **GPU T4 x2**, Internet **on**, competition data attached.
"""),
    code("!pip install -q vllm"),
    code(SETUP),
    code(HF_LOGIN),
    code('''from hw4.llm import Generator, GenConfig, sanity_check, GEMMA, MAMAY
from hw4.pipeline import solve, combine
from hw4.evaluate import score, summary, per_skill, error_table, error_examples
import pickle

BACKEND = "vllm"
GREEDY = GenConfig(max_new_tokens=768)
SAMPLE = GenConfig(max_new_tokens=768, temperature=0.7, n=5, seed=0)

# optional: verified teacher solutions from notebook 01 (only trn rows) for fewshot_pot
TEACHER = next(iter(Path("/kaggle/input").rglob("teacher_trn.parquet")), None) if ON_KAGGLE \\
          else Path("../outputs/teacher_trn.parquet")
pot_pool = None
if TEACHER and Path(TEACHER).exists():
    pot_pool = pd.read_parquet(TEACHER).query("source == 'teacher'").drop_duplicates("id")
    assert set(pot_pool.id).isdisjoint(val.id)   # no leakage
print("teacher pool:", None if pot_pool is None else len(pot_pool))'''),
    md("""
### Precision
T4 has no bfloat16 and vLLM refuses float16 for Gemma 3 (activations overflow), so the models run in
float32 with tensor parallelism over the two T4s. A quick sanity check confirms the outputs are sane.
"""),
    code('''def load_model(name):
    # vLLM refuses float16 for Gemma 3 (numerical instability) and T4 has no bfloat16
    # -> float32, weights split over the two T4s
    gen = Generator(name, backend=BACKEND, dtype="float32", tensor_parallel_size=2,
                    max_model_len=4096)
    assert sanity_check(gen), "model output looks broken"
    return gen'''),
    code('''# results are saved after every strategy; a re-run skips what is already done
RUNS_PATH = OUT / "prompting_runs.pkl"
runs = pickle.load(open(RUNS_PATH, "rb")) if RUNS_PATH.exists() else {}
def save_runs():
    pickle.dump(runs, open(RUNS_PATH, "wb"))

for model in [GEMMA, MAMAY]:
    gen = load_model(model)
    plan = [("zero_shot", dict(cfg=GenConfig(max_new_tokens=64))),
            ("cot", dict(cfg=GREEDY)),
            ("plan_solve", dict(cfg=GREEDY)),
            ("fewshot_cot", dict(cfg=GREEDY, pool=trn, k=3)),
            ("pot", dict(cfg=GREEDY))]
    if pot_pool is not None:
        plan.append(("fewshot_pot", dict(cfg=GREEDY, pool=pot_pool, k=3, solution_col="solution")))
    for strat, kw in plan:
        if (model, strat) in runs:
            continue
        runs[(model, strat)] = solve(gen, val, strat, **kw)
        acc = (runs[(model, strat)].pred.values == val.answer.values).mean()   # solve() keeps row order
        print(f"{model.split('/')[-1]:40s} {strat:12s} {acc:.3f}", flush=True)
        save_runs()
    if (model, "sc_pot") not in runs:
        runs[(model, "sc_pot")] = solve(gen, val, "pot", cfg=SAMPLE, tag="sc_pot@5")
        save_runs()
    runs[(model, "hybrid")] = combine([runs[(model, "pot")], runs[(model, "sc_pot")], runs[(model, "cot")]],
                                      tag="hybrid(pot+sc5+cot)")
    save_runs()
    gen.close()'''),
    md("## Results on the validation split"),
    code('''scored = {k: score(v, val) for k, v in runs.items()}
for k, v in runs.items():
    scored[k].attrs = v.attrs
summary(list(scored.values()))'''),
    code('''tab = per_skill(list(scored.values()))
tab.to_csv(OUT / "per_skill_prompting.csv")
tab'''),
    code('''import matplotlib.pyplot as plt
best_cols = [c for c in tab.columns if c.endswith(("| cot", "| pot", "| hybrid(pot+sc5+cot)"))]
fig, ax = plt.subplots(figsize=(9, 9))
im = ax.imshow(tab[best_cols].values, cmap="RdYlGn", vmin=40, vmax=100, aspect="auto")
ax.set_xticks(range(len(best_cols)), best_cols, rotation=30, ha="right")
ax.set_yticks(range(len(tab)), tab.index)
for i in range(len(tab)):
    for j, c in enumerate(best_cols):
        ax.text(j, i, f"{tab[c].iloc[i]:.0f}", ha="center", va="center", fontsize=7)
plt.colorbar(im); plt.title("Validation accuracy per skill, %"); plt.tight_layout()
plt.savefig(OUT / "per_skill_heatmap.png", dpi=150)'''),
    md("""
## Error analysis
Wrong answers are matched against the `typical_errors` of each problem (known misconceptions),
plus coarse buckets: no answer, decimal shift ×10ᵏ, near miss (<2%), other.
"""),
    code('''for k in [(MAMAY, "cot"), (MAMAY, "pot"), (MAMAY, "hybrid")]:
    print("=" * 20, k[0].split("/")[-1], k[1])
    display(error_table(scored[k]))'''),
    code('''error_examples(scored[(MAMAY, "cot")], n=8)'''),
    code('''# code-execution failures for PoT (what breaks in the model's programs?)
from collections import Counter
errs = Counter(str(e).split(":")[0] for row in runs[(MAMAY, "pot")]["errors"] for e in row if e)
errs.most_common(10)'''),
])

# ---------------------------------------------------------------- 02 teacher
save("01_teacher_data.ipynb", [
    md("""
# 01 · Teacher data from Qwen3-4B (distillation + synthetic problems)

Qwen3-4B is used **only as a teacher on trn rows and on self-generated problems** — never on val or test.

1. **Rejection sampling.** Qwen3 (thinking off) gets the *same PoT prompt the student will see*,
   4 samples at T=0.7; the code is executed and only programs that reproduce the gold answer are kept
   (≤2 distinct per problem).
2. **Rationalization.** Unsolved trn rows get a second pass with the gold answer as a hint; the
   solution must compute it (hard-coded answers are rejected); the hint is not stored in the training prompt.
3. **Synthetic problems (bonus).** Qwen3 writes 3 new problems per trn row (same skill, new numbers/story).
   Answer accepted only if ≥3/4 PoT samples agree *and* an independent CoT answer matches.
   Problems that coincide with a val/test statement are dropped.
"""),
    code("!pip install -q vllm"),
    code(SETUP),
    code(HF_LOGIN),
    code('''from hw4.llm import Generator, GenConfig, QWEN
from hw4.teacher import rejection_sample, generate_synthetic, label_synthetic
from hw4.pipeline import solve
from hw4.evaluate import score, accuracy
teacher = Generator(QWEN, backend="vllm", dtype="float16", max_model_len=4096, enable_thinking=False)'''),
    md("### Teacher accuracy on val (reference only — val is not used for training)"),
    code('''tv = score(solve(teacher, val, "pot"), val)
print(f"Qwen3-4B PoT greedy on val: {accuracy(tv):.3f}")
tv.groupby("skill").correct.mean().sort_values().head(8)'''),
    md("### 1–2. Verified solutions for trn rows"),
    code('''sols = rejection_sample(teacher, trn, n=4, temperature=0.7, keep_per_problem=2)
missing = trn[~trn.id.isin(sols.id)]
print(f"solved {sols.id.nunique()}/{len(trn)} problems, {len(sols)} solutions; unsolved: {len(missing)}")
if len(missing):
    hinted = rejection_sample(teacher, missing, n=4, temperature=0.7, keep_per_problem=1, hint=True)
    print(f"rationalized {hinted.id.nunique()}/{len(missing)}")
    sols = pd.concat([sols, hinted], ignore_index=True)
assert set(sols.id).isdisjoint(val.id)
sols.to_parquet(OUT / "teacher_trn.parquet")
print(sols.solution.iloc[0])'''),
    code('''cov = (sols.groupby("skill").id.nunique() / trn.groupby("skill").size()).sort_values()
cov.head(10)'''),
    md("### 3. Synthetic problems"),
    code('''forbidden = list(val.statement) + list(test.statement)   # exact duplicates of eval rows are dropped
syn = generate_synthetic(teacher, trn, per_seed=3, forbidden=forbidden)
print("generated", len(syn))
syn_lab = label_synthetic(teacher, syn, n=4, min_agree=3)
print(f"kept {syn_lab.id.nunique()} problems ({syn_lab.id.nunique()/len(syn):.0%}), {len(syn_lab)} solutions")
syn_lab.to_parquet(OUT / "synthetic.parquet")
syn_lab.groupby("skill").id.nunique().sort_values().head(10)'''),
    code('''syn_lab.sample(5, random_state=0)[["skill", "statement", "answer"]]'''),
    code('''teacher.close()'''),
    md("Save a version of this notebook; its output (`teacher_trn.parquet`, `synthetic.parquet`) is the input of notebooks 02 (`fewshot_pot`) and 03."),
])

# ---------------------------------------------------------------- 03 finetune
save("03_finetune_lora.ipynb", [
    md("""
# 03 · LoRA SFT (distillation from Qwen3-4B) with Unsloth

* Base: **MamayLM-Gemma-3-4B-IT** (better Ukrainian baseline); 4-bit QLoRA, r=16, all linear layers of the language model.
* Target format = tool use: short Ukrainian plan + ```python``` block that sets `answer` (executed at inference).
* Loss only on the assistant part (`train_on_responses_only`).
* Ablation: `USE_SYNTH=False` (teacher solutions of trn only) vs `True` (+ verified synthetic problems).

Kaggle: GPU T4 (one is enough), Internet on, attach the output of notebook 01. Unsloth handles Gemma 3 float16 on T4.
"""),
    code("!pip install -q unsloth"),
    code('''# Kaggle gives 2 x T4; Unsloth trains on one GPU -> hide the second (must run before torch is imported)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"'''),
    code(SETUP),
    code(HF_LOGIN),
    code('''# ---- config ----
BASE = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
USE_SYNTH = True
HF_USER = "sophiamandryk"   # your Hugging Face username
RUN_NAME = "mamaylm-4b-ukr-math-pot" + ("-synth" if USE_SYNTH else "")
EPOCHS, LR, R = 2, 2e-4, 16

def find(name):
    p = next(iter(Path("/kaggle/input").rglob(name)), None) if ON_KAGGLE else Path("../outputs") / name
    return pd.read_parquet(p)

from hw4.teacher import to_chat
data = find("teacher_trn.parquet")
if USE_SYNTH:
    data = pd.concat([data, find("synthetic.parquet")], ignore_index=True)
assert not set(data.id) & set(val.id)
data = data.sample(frac=1, random_state=0).reset_index(drop=True)
print(len(data), data.source.value_counts().to_dict())'''),
    code('''from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
model, tokenizer = FastModel.from_pretrained(BASE, max_seq_length=1536, load_in_4bit=True,
                                             full_finetuning=False)
model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                 finetune_attention_modules=True, finetune_mlp_modules=True,
                                 r=R, lora_alpha=R, lora_dropout=0, bias="none", random_state=3407)
tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")'''),
    code('''from datasets import Dataset
texts = [tokenizer.apply_chat_template(c, tokenize=False).removeprefix("<bos>") for c in to_chat(data)]
ds = Dataset.from_dict({"text": texts})
tok_ = getattr(tokenizer, "tokenizer", tokenizer)
lens = [len(tok_(t, add_special_tokens=False)["input_ids"]) for t in texts[:500]]
print(texts[0][:600]); print("max tokens (first 500):", max(lens))'''),
    code('''from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model=model, processing_class=tokenizer, train_dataset=ds,
    args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=8,
                   gradient_accumulation_steps=2, num_train_epochs=EPOCHS, learning_rate=LR,
                   warmup_steps=20, lr_scheduler_type="cosine", optim="adamw_8bit",
                   weight_decay=0.01, logging_steps=10, seed=3407, report_to="none",
                   output_dir=str(OUT / "ckpt"), save_strategy="no"))
trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\\n",
                                  response_part="<start_of_turn>model\\n")
stats = trainer.train()
stats'''),
    code('''import matplotlib.pyplot as plt
log = pd.DataFrame(trainer.state.log_history).dropna(subset=["loss"])
plt.plot(log.step, log.loss); plt.xlabel("step"); plt.ylabel("train loss"); plt.title(RUN_NAME)
plt.savefig(OUT / f"loss_{RUN_NAME}.png", dpi=120)'''),
    md("### Quick check on val (Unsloth generate; the full eval with vLLM is in notebook 04)"),
    code('''from hw4.prompts import POT
from hw4.pipeline import parse_outputs, vote
FastModel.for_inference(model)
tok = getattr(tokenizer, "tokenizer", tokenizer); tok.padding_side = "left"
sub = val.sample(96, random_state=0)
outs = []
for i in range(0, len(sub), 16):
    batch = [tokenizer.apply_chat_template([{"role": "user", "content": POT.format(statement=s)}],
                                           tokenize=False, add_generation_prompt=True)
             for s in sub.statement.iloc[i:i+16]]
    enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    gen = model.generate(**enc, max_new_tokens=512, do_sample=False)
    outs += [[t] for t in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
ans, _ = parse_outputs(outs, sub.statement.tolist(), code=True)
print("val subset acc:", (pd.Series([a[0] for a in ans]).values == sub.answer.values).mean())
print(outs[0][0])'''),
    md("### Save & publish (adapter + merged 16-bit weights for vLLM)"),
    code('''model.save_pretrained(OUT / RUN_NAME); tokenizer.save_pretrained(OUT / RUN_NAME)
model.push_to_hub(f"{HF_USER}/{RUN_NAME}-lora", token=HF_TOKEN)
tokenizer.push_to_hub(f"{HF_USER}/{RUN_NAME}-lora", token=HF_TOKEN)
model.push_to_hub_merged(f"{HF_USER}/{RUN_NAME}", tokenizer, save_method="merged_16bit", token=HF_TOKEN)'''),
    code('''# model card (fill VAL_ACC after notebook 04)
card = open("repo/code/MODEL_CARD.md" if ON_KAGGLE else "../MODEL_CARD.md").read()
card = card.replace("{{RUN_NAME}}", RUN_NAME).replace("{{N_TRAIN}}", str(len(data))) \\
           .replace("{{SOURCES}}", str(data.source.value_counts().to_dict())) \\
           .replace("{{EPOCHS}}", str(EPOCHS)).replace("{{LR}}", str(LR)).replace("{{R}}", str(R))
from huggingface_hub import HfApi
for repo in (f"{HF_USER}/{RUN_NAME}", f"{HF_USER}/{RUN_NAME}-lora"):
    HfApi().upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, token=HF_TOKEN)'''),
])

# ---------------------------------------------------------------- 04 final
save("04_eval_and_submit.ipynb", [
    md("""
# 04 · Fine-tuned model vs best prompting on val → test submission

1. Evaluate the fine-tuned model(s) on the same val split: greedy PoT and self-consistency (n=5).
2. Pick the final configuration **by val accuracy only**.
3. Run it once on test.csv and write `submission.csv` (all 3,561 ids, sample order, canonical format).

Kaggle: GPU T4 x2, Internet on.
"""),
    code("!pip install -q vllm"),
    code(SETUP),
    code(HF_LOGIN),
    code('''from hw4.llm import Generator, GenConfig, sanity_check, MAMAY
from hw4.pipeline import solve, combine, to_submission
from hw4.evaluate import score, summary, per_skill, error_table
HF_USER = "sophiamandryk"   # your Hugging Face username
CANDIDATES = [f"{HF_USER}/mamaylm-4b-ukr-math-pot", f"{HF_USER}/mamaylm-4b-ukr-math-pot-synth"]
GREEDY = GenConfig(max_new_tokens=640)

def load_model(name):
    # vLLM refuses float16 for Gemma 3 and T4 has no bfloat16 -> float32 over both T4s
    gen = Generator(name, backend="vllm", dtype="float32", tensor_parallel_size=2, max_model_len=2048)
    assert sanity_check(gen), "model output looks broken"
    return gen'''),
    code('''runs = {}
for name in CANDIDATES:
    gen = load_model(name)
    runs[(name, "pot")] = solve(gen, val, "pot", cfg=GREEDY)
    for n in (5,):   # float32 on T4 is slow: one self-consistency size
        s = solve(gen, val, "pot", cfg=GenConfig(max_new_tokens=640, temperature=0.7, n=n, seed=0),
                  tag=f"sc_pot@{n}")
        runs[(name, f"sc{n}")] = s
        runs[(name, f"greedy+sc{n}")] = combine([runs[(name, "pot")], s], tag=f"greedy+sc_pot@{n}")
    gen.close()
scored = {k: score(v, val) for k, v in runs.items()}
summary(list(scored.values()))'''),
    code('''# compare with the best prompting result from notebook 02 (same val split)
import pickle
p = next(iter(Path("/kaggle/input").rglob("prompting_runs.pkl")), None) if ON_KAGGLE else Path("../outputs/prompting_runs.pkl")
if p and Path(p).exists():
    prompting = {k: score(v, val) for k, v in pickle.load(open(p, "rb")).items()}
    best_prompt = max(prompting.values(), key=lambda s: s.correct.mean())
    allruns = list(scored.values()) + [best_prompt]
else:
    allruns = list(scored.values())
display(summary(allruns))
per_skill(allruns).to_csv(OUT / "per_skill_final.csv")
per_skill(allruns)'''),
    code('''best_key = max(scored, key=lambda k: scored[k].correct.mean())
print("best on val:", best_key, f"{scored[best_key].correct.mean():.4f}")
error_table(scored[best_key])'''),
    md("## Test predictions with the configuration chosen on val"),
    code('''FINAL_MODEL, FINAL_STRAT = best_key            # chosen by val accuracy only
gen = load_model(FINAL_MODEL)
greedy = solve(gen, test, "pot", cfg=GREEDY)
if FINAL_STRAT == "pot":
    final = greedy
else:
    n = int(FINAL_STRAT.split("sc")[-1])
    sc = solve(gen, test, "pot", cfg=GenConfig(max_new_tokens=640, temperature=0.7, n=n, seed=0))
    final = combine([greedy, sc], tag=FINAL_STRAT) if FINAL_STRAT.startswith("greedy") else sc
gen.close()
print("no answer:", final.pred.isna().sum())'''),
    code('''import re
sub = to_submission(final, sample)
pat = re.compile(r"^-?\\d+(\\.\\d*[1-9])?$|^-?\\d+/\\d+$")
assert len(sub) == 3561 and sub.id.is_unique and list(sub.id) == list(sample.id)
assert sub.answer.map(lambda a: bool(pat.match(a))).all()
sub.to_csv(OUT / "submission.csv", index=False)
final.drop(columns=["raw"], errors="ignore").to_parquet(OUT / "test_predictions.parquet")
sub.head()'''),
])
