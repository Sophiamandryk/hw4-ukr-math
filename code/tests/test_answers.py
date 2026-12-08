import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hw4.answers import extract_and_normalize, normalize  # noqa: E402
from hw4.data import load, split  # noqa: E402
from hw4.executor import extract_code, run_code  # noqa: E402
from hw4.pipeline import combine, parse_outputs, to_submission, vote  # noqa: E402

DEC = "Обчисли: 26,38 - 23,3"
INT = "Обчисли: 926 : 1000"


@pytest.mark.parametrize("value,statement,expected", [
    (1220, INT, "1220"), ("1 220", INT, "1220"), ("1 220", INT, "1220"),
    ("17,7", DEC, "17.7"), ("3.50", DEC, "3.5"), (Fraction(463, 500), INT, "463/500"),
    (0.926, INT, "463/500"), (Fraction(308, 100), DEC, "3.08"), (0.1 + 0.2, DEC, "0.3"),
    ("4/8", INT, "1/2"), ("2 1/2", INT, "5/2"), ("\\frac{3}{4}", INT, "3/4"),
    (9.0, DEC, "9"), ("−5", INT, "-5"), (Fraction(1012, 1000000), DEC, "0.001012"),
    ("abc", INT, None), (None, INT, None),
])
def test_normalize(value, statement, expected):
    assert normalize(value, statement) == expected


@pytest.mark.parametrize("text,expected", [
    ("15 + 2 = 17\nВідповідь: 17", "17"),
    ("Отже...\n**Відповідь:** 3,08 м", "3.08"),
    ("Відповідь: 1 111.", "1111"),
    ("Відповідь: $\\frac{463}{500}$", "463/500"),
    ("... тому маємо 42", "42"),
    ("Відповідь: 17 і 18 не підходять", "17"),
])
def test_extract(text, expected):
    st = DEC if "3,08" in text else INT
    assert extract_and_normalize(text, st) == expected


def test_train_answers_roundtrip():
    """Every gold answer is a fixed point of normalize() -> format rule matches the data."""
    train, _, _ = load(Path(__file__).resolve().parents[1] / "data")
    bad = [(r.statement, r.answer) for r in train.itertuples()
           if normalize(r.answer, r.statement) != r.answer]
    assert not bad, bad[:5]
    # the decimal/fraction rule: same value printed per statement convention
    for r in train.itertuples():
        if "/" in r.answer or "." in r.answer:
            assert normalize(float(Fraction(r.answer)), r.statement) == r.answer


def test_split_is_fixed_and_stratified():
    train, _, _ = load(Path(__file__).resolve().parents[1] / "data")
    trn, val = split(train)
    trn2, val2 = split(train)
    assert list(val.id) == list(val2.id)
    assert set(trn.id).isdisjoint(val.id) and len(trn) + len(val) == len(train)
    assert set(val.skill) == set(train.skill)


def test_executor():
    text = "Треба помножити.\n```python\nanswer = 204 * 87\n```"
    assert run_code(extract_code(text), INT).value == "17748"
    assert run_code("answer = Fraction('26.38') - Fraction('23.3')", DEC).value == "3.08"
    assert run_code("answer = 926 / 1000", INT).value == "463/500"
    assert run_code("print(gcd(128, 144))", INT).value == "16"
    assert run_code("answer = 1/0", INT).value is None
    assert run_code("while True: pass", INT, timeout=1).error == "timeout"
    assert run_code("n=2500; r=1000\nanswer=(n + r//2)//r*r", INT).value == "3000"
    assert run_code('answer = "17 см"', INT).value == "17"


def test_vote_and_parse():
    assert vote(["5", None, "6", "6"]) == "6"
    assert vote(["5", "6"]) == "5"
    assert vote([None]) is None
    outs = [["```python\nanswer = 2+2\n```", "```python\nanswer = 1/0\n```\nВідповідь: 4"]]
    ans, err = parse_outputs(outs, [INT], code=True)
    assert ans == [["4", "4"]] and err[0][1].startswith("ZeroDivisionError")


def test_submission_alignment():
    import pandas as pd
    _, test, sample = load(Path(__file__).resolve().parents[1] / "data")
    pred = pd.DataFrame({"id": test.id[::-1], "pred": ["1"] * (len(test) - 1) + [None]})
    sub = to_submission(pred, sample)
    assert list(sub.id) == list(sample.id) and len(sub) == 3561
    assert sub.answer.isin(["0", "1"]).all() and (sub.answer == "0").sum() == 1
    a = pd.DataFrame({"id": ["x"], "skill": ["s"], "statement": ["q"], "model": ["m"], "samples": [["1", "2"]]})
    b = a.assign(samples=[["2", None]])
    assert combine([a, b], "h")["pred"].iloc[0] == "2"
