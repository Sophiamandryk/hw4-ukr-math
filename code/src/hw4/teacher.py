"""Teacher (Qwen3-4B) data for distillation / SFT.

1. Rejection sampling on trn rows: the teacher answers with the *student's* PoT prompt,
   the code is executed, and only solutions whose result equals the gold answer are kept.
2. Rationalization for rows that stay unsolved: the teacher sees the gold answer as a hint,
   must write code that computes it; the hint is NOT part of the stored training prompt.
3. Synthetic problems (bonus): the teacher writes new problems in the style of a trn row;
   an answer is accepted only if independent teacher solutions agree (PoT majority + CoT).
Val rows are never used here; synthetic problems that coincide with any val/test statement
are dropped.
"""
from __future__ import annotations

import re

import pandas as pd

from .answers import extract_and_normalize
from .executor import extract_code, run_many
from .llm import GenConfig, Generator
from .pipeline import vote
from .prompts import COT, POT, TEACHER_HINT

SYNTH_PROMPT = (
    "Ти — вчитель математики 5 класу. Ось приклад задачі з теми «{title}»:\n\n{statement}\n\n"
    "Склади {m} нових задач того самого типу й рівня складності, але з іншими числами"
    "{story}. Відповідь кожної задачі має бути цілим числом, десятковим дробом або звичайним дробом. "
    "Пиши українською. Кожну задачу пиши в окремому рядку, що починається з «Задача:». "
    "Розв'язків і відповідей не пиши."
)


def _clean_solution(text: str) -> str:
    """Strip Qwen's empty <think></think> block and trailing whitespace."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def _literal_answer(code: str, gold: str) -> bool:
    """True if the code just hard-codes the hinted answer."""
    g = re.escape(gold)
    return bool(re.search(rf"answer\s*=\s*(Fraction\()?['\"]?{g}['\"]?\)?\s*$", code.strip(), re.M))


def rejection_sample(gen: Generator, trn: pd.DataFrame, n: int = 4, temperature: float = 0.7,
                     keep_per_problem: int = 2, hint: bool = False,
                     max_new_tokens: int = 768) -> pd.DataFrame:
    """Returns rows: id, skill, statement, answer, solution, source."""
    prompts = []
    for r in trn.itertuples():
        content = POT.format(statement=r.statement)
        if hint:
            content += TEACHER_HINT.format(answer=r.answer)
        prompts.append([{"role": "user", "content": content}])
    outs = gen.generate(prompts, GenConfig(n=n, temperature=temperature,
                                           max_new_tokens=max_new_tokens, seed=1 + hint))
    flat = [(i, _clean_solution(t)) for i, o in enumerate(outs) for t in o]
    st = trn["statement"].tolist()
    res = run_many([t for _, t in flat], [st[i] for i, _ in flat])
    rows, seen = [], {}
    for (i, text), r in zip(flat, res):
        gold = trn["answer"].iloc[i]
        if r.value != gold or not r.code:
            continue
        if hint and (_literal_answer(r.code, gold) or "підказ" in text.lower() or "hint" in text.lower()):
            continue
        key = (i, r.code)
        if key in seen or sum(1 for k in seen if k[0] == i) >= keep_per_problem:
            continue
        seen[key] = True
        row = trn.iloc[i]
        rows.append({"id": row["id"], "skill": row["skill"], "statement": row["statement"],
                     "answer": gold, "solution": text,
                     "source": "teacher_hint" if hint else "teacher"})
    return pd.DataFrame(rows)


_CHAR_MAP = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "–": "-", "—": "-", "−": "-"})


def _norm_statement(s: str) -> str:
    """Compare statements ignoring case, whitespace, a final period and apostrophe/dash variants.
    The submitted run used whitespace-only normalization, which let 3 test and 1 val statements
    through that differ only in ’ vs ' or – vs - (see report, section 3)."""
    return re.sub(r"\s+", "", s.lower().translate(_CHAR_MAP)).rstrip(".")


def generate_synthetic(gen: Generator, trn: pd.DataFrame, per_seed: int = 3,
                       forbidden: list[str] = (), seed: int = 7) -> pd.DataFrame:
    """New problem statements written by the teacher (no answers yet)."""
    prompts = []
    for r in trn.itertuples():
        story = (" і новим сюжетом" if r.skill.startswith(("WORD", "MOTION", "AVG", "P-", "G-"))
                 else "")
        prompts.append([{"role": "user", "content": SYNTH_PROMPT.format(
            title=r.skill_title, statement=r.statement, m=per_seed, story=story)}])
    outs = gen.generate(prompts, GenConfig(temperature=0.9, max_new_tokens=600, seed=seed))
    bad = {_norm_statement(s) for s in forbidden}
    rows = []
    for r, (text,) in zip(trn.itertuples(), outs):
        for line in _clean_solution(text).splitlines():
            m = re.match(r"\s*(?:\d+[.)]\s*)?\**Задача\s*\d*\**[:.]\s*(.+)", line)
            if not m:
                continue
            s = m.group(1).strip().strip("*")
            if 10 <= len(s) <= 300 and _norm_statement(s) not in bad:
                rows.append({"seed_id": r.id, "skill": r.skill, "skill_title": r.skill_title,
                             "statement": s})
    df = pd.DataFrame(rows).drop_duplicates("statement").reset_index(drop=True)
    df["id"] = [f"syn{i:05d}" for i in range(len(df))]
    return df


def label_synthetic(gen: Generator, syn: pd.DataFrame, n: int = 4,
                    min_agree: int = 3) -> pd.DataFrame:
    """Teacher answers each synthetic problem n times with code + once with CoT.
    Keep a problem if >= min_agree code samples agree AND the CoT answer matches."""
    st = syn["statement"].tolist()
    pot = gen.generate([[{"role": "user", "content": POT.format(statement=s)}] for s in st],
                       GenConfig(n=n, temperature=0.7, seed=3))
    cot = gen.generate([[{"role": "user", "content": COT.format(statement=s)}] for s in st],
                       GenConfig(n=1, temperature=0.0, max_new_tokens=1024))
    flat = [(i, _clean_solution(t)) for i, o in enumerate(pot) for t in o]
    res = run_many([t for _, t in flat], [st[i] for i, _ in flat])
    per = [[] for _ in st]
    for (i, text), r in zip(flat, res):
        per[i].append((r.value, text))
    rows = []
    for i, samples in enumerate(per):
        maj = vote([v for v, _ in samples])
        agree = sum(v == maj for v, _ in samples)
        cot_ans = extract_and_normalize(_clean_solution(cot[i][0]), st[i])
        if maj is None or agree < min_agree or cot_ans != maj:
            continue
        sols = list(dict.fromkeys(t for v, t in samples if v == maj))[:2]
        for sol in sols:
            rows.append({"id": syn["id"].iloc[i], "skill": syn["skill"].iloc[i], "statement": st[i],
                         "answer": maj, "solution": sol, "source": "synthetic"})
    return pd.DataFrame(rows)


def to_chat(df: pd.DataFrame) -> list[list[dict]]:
    """SFT conversations in exactly the format the student is prompted with at test time."""
    return [[{"role": "user", "content": POT.format(statement=r.statement)},
             {"role": "assistant", "content": r.solution}] for r in df.itertuples()]


def extract_code_ok(text: str) -> bool:
    return extract_code(text) is not None
