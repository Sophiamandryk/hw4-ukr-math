"""Answer extraction and normalization to the competition's canonical format.

Canonical format (same as train.csv / Kaggle):
  * integer:  1220
  * decimal:  17.7   (dot, no trailing zeros)
  * fraction: 9/10   (lowest terms)

Which of decimal / fraction is expected is a *formatting* convention of the
dataset, found on train.csv (100% consistent, 160/160 non-integer answers):
a non-integer answer is written as a decimal iff the statement itself contains
a decimal number (e.g. "26,38"); otherwise it is written as a fraction
("926 : 1000" -> 463/500, "25/2 ... дробова частина" -> 1/2).
This only chooses how to *print* the number the model produced.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_DECIMAL_IN_TEXT = re.compile(r"\d[.,]\d")
_SPACES = "\u00a0\u202f\u2009 "

# one number: optional sign, digits with optional thousand-groups, optional
# decimal part, optional "/denominator"
_NUM = (
    r"[-−–]?\s*(?:\d{1,3}(?:[\u00a0\u202f\u2009 ]\d{3})+|\d+)"  # 1 220 or 1220
    r"(?:[.,]\d+)?"                                            # ,5 / .5
    r"(?:\s*/\s*\d+(?:[.,]\d+)?)?"                             # /7
)
_NUM_RE = re.compile(_NUM)
_ANSWER_RE = re.compile(r"(?:Відповідь|Answer|ВІДПОВІДЬ)\s*[:：]?\s*\**\s*", re.IGNORECASE)
_FRAC_LATEX = re.compile(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(\d+)\s*\}")


def statement_wants_decimal(statement: str) -> bool:
    return bool(_DECIMAL_IN_TEXT.search(statement or ""))


def to_fraction(value) -> Fraction | None:
    """Convert int/float/Fraction/Decimal/str/bool-free value into an exact Fraction."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        return Fraction(value) if value.is_finite() else None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        # floats come from model code: 5/6 -> 0.8333.. should become 5/6,
        # 0.1 + 0.2 -> 0.30000000000000004 should become 3/10
        simple = Fraction(value).limit_denominator(10_000)
        if abs(float(simple) - value) < 1e-9 * max(1.0, abs(value)):
            return simple
        return Fraction(repr(round(value, 9)))
    if hasattr(value, "item"):  # numpy scalars
        return to_fraction(value.item())
    if isinstance(value, str):
        return parse_number(value)
    try:  # sympy Rational / Integer etc.
        return Fraction(str(value))
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def parse_number(text: str) -> Fraction | None:
    """Parse a single number written by a model: '1 220', '17,7', '3/4', '2 1/3', '\\frac{3}{4}'."""
    if text is None:
        return None
    s = str(text).strip().strip("*`$ .;")
    s = _FRAC_LATEX.sub(r"\1/\2", s)
    s = s.replace("−", "-").replace("–", "-")
    # mixed number "2 1/3"
    m = re.fullmatch(r"(-?)(\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m and int(m.group(4)) != 0:
        sign = -1 if m.group(1) else 1
        return sign * (int(m.group(2)) + Fraction(int(m.group(3)), int(m.group(4))))
    for ch in _SPACES:
        s = s.replace(ch, "")
    s = s.replace(",", ".")
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            den_f = Fraction(Decimal(den))
            return None if den_f == 0 else Fraction(Decimal(num)) / den_f
        return Fraction(Decimal(s))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def _terminating(fr: Fraction) -> bool:
    d = fr.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def format_canonical(fr: Fraction, statement: str = "") -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    if statement_wants_decimal(statement):
        if _terminating(fr):
            s = format(Decimal(fr.numerator) / Decimal(fr.denominator), "f")
        else:  # should not happen in this dataset; best effort
            s = f"{float(fr):.6f}"
        s = s.rstrip("0").rstrip(".")
        return s if s not in ("-0", "") else "0"
    return f"{fr.numerator}/{fr.denominator}"


def normalize(value, statement: str = "") -> str | None:
    """Any model-produced value -> canonical string (or None if not a number)."""
    fr = to_fraction(value)
    if fr is None:
        return None
    return format_canonical(fr, statement)


def extract_answer_text(text: str) -> str | None:
    """Pull the final number out of free-form model text (CoT / zero-shot)."""
    if not text:
        return None
    text = _FRAC_LATEX.sub(r"\1/\2", text)
    text = text.replace("\\,", " ").replace("\\ ", " ")
    matches = list(_ANSWER_RE.finditer(text))
    if matches:
        tail = text[matches[-1].end():]
        m = _NUM_RE.search(tail[:200])
        if m:
            return m.group(0)
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def extract_and_normalize(text: str, statement: str = "") -> str | None:
    raw = extract_answer_text(text)
    return normalize(raw, statement) if raw is not None else None


def same_answer(pred: str | None, gold: str) -> bool:
    return pred is not None and str(pred).strip() == str(gold).strip()
