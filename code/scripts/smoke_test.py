"""CPU smoke test: executes the notebooks' code cells with a fake LLM.

The fake model looks up the gold answer for train statements (so the plumbing —
prompting, code execution, voting, scoring, teacher filtering, submission — can be
checked end to end without a GPU). It is NOT used for any real prediction.
Run from repo root: python scripts/smoke_test.py
"""
import json
import os
import random
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT / "notebooks")

import pandas as pd  # noqa: E402

import hw4.llm as llm  # noqa: E402

gold = {r.statement: r.answer for r in pd.read_csv(ROOT / "data/train.csv", dtype=str).itertuples()}
rng = random.Random(0)


class FakeGen:
    def __init__(self, model, **kw):
        self.model_name = model

    def generate(self, convs, cfg=llm.GenConfig(), batch_size=16):
        out = []
        for c in convs:
            u = c[-1]["content"]
            if "нових задач" in u:  # synthetic-problem prompt
                out.append(["\n".join(f"Задача: Обчисли: {rng.randint(10, 99)} + {rng.randint(10, 99)}"
                                      for _ in range(3))] * cfg.n)
                continue
            st = u.split("Задача: ")[-1].split("\n\nПідказка")[0].strip()
            ans = gold.get(st)
            if ans is None and st.startswith("Обчисли: ") and " + " in st:  # synthetic a+b
                a, b = st.replace("Обчисли: ", "").split(" + ")
                ans = str(int(a) + int(b)) if (a + b).isascii() and a.isdigit() and b.isdigit() else "0"
            ans = ans or "0"  # test rows: unknown
            samples = []
            for _ in range(cfg.n):
                a = ans if rng.random() < 0.9 else "12345"
                if "```python" in u or "Python" in u:
                    samples.append(f"Пояснення.\n```python\nanswer = Fraction('{a}')\n```")
                else:
                    samples.append(f"Міркування...\nВідповідь: {a.replace('.', ',')}")
            out.append(samples)
        return out

    def close(self):
        pass


llm.Generator = FakeGen
llm.sanity_check = lambda g: True


def run(nb_name, skip=()):
    nb = json.load(open(nb_name))
    ns = {"display": lambda x: print(x if not isinstance(x, pd.DataFrame) else x.head(8).to_string()),
          "__name__": "__main__"}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.startswith("!pip") or any(s in src for s in skip):
            continue
        exec(compile(src, nb_name, "exec"), ns)
        last = src.strip().splitlines()[-1]
        if not last.startswith((" ", "#")) and "=" not in last and "(" not in last[:3]:
            try:
                v = eval(last, ns)
                if isinstance(v, pd.DataFrame):
                    print(v.head(6).to_string())
            except Exception:
                pass
    print(f"OK {nb_name}\n")
    return ns


sys.modules["matplotlib"] = types.SimpleNamespace(use=lambda *a: None)
import matplotlib  # noqa: E402,F401
import importlib  # noqa: E402
del sys.modules["matplotlib"]
importlib.import_module("matplotlib").use("Agg")

import sys as _s
if "--only04" not in _s.argv:
    run("01_teacher_data.ipynb")
    run("02_prompting.ipynb")
ns = run("04_eval_and_submit.ipynb")
print(open(ROOT / "outputs/submission.csv").read()[:120])
