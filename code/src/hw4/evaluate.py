"""Accuracy, per-skill tables and error analysis (uses `typical_errors` from train.csv)."""
from __future__ import annotations

import pandas as pd


def score(pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Adds `answer`, `correct` columns (joined on id)."""
    g = gold[["id", "answer", "typical_errors"]]
    out = pred.merge(g, on="id", how="left", validate="many_to_one")
    out["correct"] = out["pred"].astype(str) == out["answer"].astype(str)
    return out


def accuracy(scored: pd.DataFrame) -> float:
    return float(scored["correct"].mean())


def per_skill(scored_runs: list[pd.DataFrame]) -> pd.DataFrame:
    """skill x run accuracy table (+ overall row)."""
    cols = {}
    for s in scored_runs:
        name = f"{short(s['model'].iloc[0])} | {s['strategy'].iloc[0]}"
        cols[name] = s.groupby("skill")["correct"].mean()
        cols[name].loc["ALL"] = s["correct"].mean()
    return (pd.DataFrame(cols) * 100).round(1)


def summary(scored_runs: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for s in scored_runs:
        rows.append({"model": short(s["model"].iloc[0]), "strategy": s["strategy"].iloc[0],
                     "accuracy": round(100 * s["correct"].mean(), 2),
                     "no_answer_%": round(100 * s["pred"].isna().mean(), 2),
                     "gen_time_s": round(s.attrs.get("gen_time_s", float("nan")), 1)})
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)


def label_error(row) -> str:
    """Classify one wrong prediction."""
    if row["correct"]:
        return "correct"
    if row["pred"] is None or pd.isna(row["pred"]):
        return "no_answer"
    for te in row["typical_errors"] or []:
        if str(te.get("value")) == str(row["pred"]):
            return "typical:" + te.get("id", "?")
    try:
        p, g = float(eval_frac(row["pred"])), float(eval_frac(row["answer"]))
        if g != 0 and abs(p - g) / abs(g) < 0.02:
            return "near_miss(<2%)"
        if g != 0 and (p / g in (10, 100, 1000, 0.1, 0.01, 0.001)):
            return "decimal_shift(x10^k)"
    except Exception:
        pass
    return "other"


def eval_frac(s: str) -> float:
    if "/" in str(s):
        a, b = str(s).split("/")
        return float(a) / float(b)
    return float(s)


def error_table(scored: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    labels = scored.apply(label_error, axis=1)
    wrong = scored[labels != "correct"].assign(error=labels[labels != "correct"])
    return (wrong.groupby(["error"]).size().sort_values(ascending=False)
            .head(top).rename("count").to_frame())


def error_examples(scored: pd.DataFrame, n: int = 10, seed: int = 0) -> pd.DataFrame:
    wrong = scored[~scored["correct"]]
    cols = ["skill", "statement", "answer", "pred"]
    return wrong.sample(min(n, len(wrong)), random_state=seed)[cols]


def short(model: str) -> str:
    m = str(model)
    if m.startswith("INSAIT-Institute/"):
        return "MamayLM"
    if m.startswith("google/gemma"):
        return "Gemma-3"
    return m.rstrip("/").split("/")[-1]   # own fine-tuned repos keep their name
