"""Run a prompting strategy over a DataFrame and turn model outputs into answers."""
from __future__ import annotations

import time
from collections import Counter

import pandas as pd

from .answers import extract_and_normalize
from .executor import run_many
from .llm import GenConfig, Generator
from .prompts import build_messages, is_code_strategy


def vote(answers: list[str | None]) -> str | None:
    """Majority vote over non-empty answers; ties go to the earliest (greedy sample first)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    return next(a for a in valid if counts[a] == best)


def parse_outputs(outputs: list[list[str]], statements: list[str], code: bool):
    """outputs[i] = list of completions for problem i -> list of answer lists (+ code errors)."""
    flat = [(i, t) for i, outs in enumerate(outputs) for t in outs]
    answers: list[list] = [[] for _ in outputs]
    errors: list[list] = [[] for _ in outputs]
    if code:
        res = run_many([t for _, t in flat], [statements[i] for i, _ in flat])
        for (i, t), r in zip(flat, res):
            a = r.value
            if a is None:  # code failed -> fall back to a "Відповідь: X" line if the model wrote one
                a = extract_and_normalize(t, statements[i]) if "Відповідь" in t else None
            answers[i].append(a)
            errors[i].append(r.error)
    else:
        for i, t in flat:
            answers[i].append(extract_and_normalize(t, statements[i]))
            errors[i].append(None)
    return answers, errors


def solve(gen: Generator, df: pd.DataFrame, strategy: str, *, pool: pd.DataFrame | None = None,
          k: int = 3, solution_col: str | None = None, cfg: GenConfig = GenConfig(),
          tag: str | None = None) -> pd.DataFrame:
    convs = [build_messages(strategy, r.statement, skill=r.skill, pool=pool, k=k,
                            solution_col=solution_col) for r in df.itertuples()]
    t0 = time.time()
    outputs = gen.generate(convs, cfg)
    gen_time = time.time() - t0
    answers, errors = parse_outputs(outputs, df["statement"].tolist(), is_code_strategy(strategy))
    out = df[["id", "skill", "statement"]].copy()
    out["strategy"] = tag or strategy
    out["model"] = gen.model_name
    out["raw"] = outputs
    out["samples"] = answers
    out["errors"] = errors
    out["pred"] = [vote(a) for a in answers]
    out.attrs["gen_time_s"] = gen_time
    return out


def combine(frames: list[pd.DataFrame], tag: str) -> pd.DataFrame:
    """Hybrid: pool the samples of several runs on the same rows and vote again.
    Order matters for tie-breaking: put the most trusted run first."""
    base = frames[0][["id", "skill", "statement", "model"]].copy()
    samples = [sum((f.set_index("id").loc[i, "samples"] for f in frames), []) for i in base["id"]]
    base["strategy"] = tag
    base["samples"] = samples
    base["pred"] = [vote(s) for s in samples]
    return base


def to_submission(pred: pd.DataFrame, sample: pd.DataFrame, fallback: str = "0") -> pd.DataFrame:
    """Align to sample_submission order; every row gets a value."""
    m = pred.set_index("id")["pred"]
    sub = sample[["id"]].copy()
    sub["answer"] = sub["id"].map(m).fillna(fallback).astype(str)
    sub.loc[sub["answer"].isin(["None", ""]), "answer"] = fallback
    return sub
