"""Data loading and the fixed validation split used for *all* comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRACTION = 0.25  # ~382 rows, stratified by skill


def find_data_dir() -> Path:
    """Works locally (./data) and on Kaggle (/kaggle/input/<competition>)."""
    candidates = [Path("data"), Path("../data")]
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        candidates += sorted(p for p in kaggle.rglob("train.csv"))
        candidates = [c.parent if c.name == "train.csv" else c for c in candidates]
    for c in candidates:
        if (c / "train.csv").exists():
            return c
    raise FileNotFoundError("train.csv not found; put the competition files into ./data")


def load(data_dir: str | Path | None = None):
    d = Path(data_dir) if data_dir else find_data_dir()
    # dtype=str keeps answers exactly as written ("0.001012", "463/500")
    train = pd.read_csv(d / "train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(d / "test.csv", dtype=str, keep_default_na=False)
    sample = pd.read_csv(d / "sample_submission.csv", dtype=str)
    for col in ("steps", "hints", "typical_errors"):
        train[col] = train[col].map(lambda s: json.loads(s) if s else [])
    return train, test, sample


def split(train: pd.DataFrame):
    """Fixed stratified split. trn = few-shot pool + teacher data, val = evaluation only."""
    trn, val = train_test_split(train, test_size=VAL_FRACTION, random_state=SEED,
                                stratify=train["skill"])
    return trn.reset_index(drop=True), val.reset_index(drop=True)
