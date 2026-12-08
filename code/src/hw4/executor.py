"""Execute Python code written by the model (tool use / program-of-thought).

The model's program is run in a separate Python process with a timeout.
The program is expected to store the result in a variable called `answer`;
if it doesn't, the last printed number is used.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .answers import extract_answer_text, normalize

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Runs inside the child process. Pre-imports what grade-5 code typically needs.
_RUNNER = r'''
import sys, json, io, contextlib, math
from fractions import Fraction
from decimal import Decimal
code = sys.stdin.read()
ns = {"Fraction": Fraction, "Decimal": Decimal, "math": math, "gcd": math.gcd, "lcm": math.lcm}
buf = io.StringIO()
res = {"ok": True, "stdout": "", "error": None, "type": None, "value": None}
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<model>", "exec"), ns)
except BaseException as e:
    res["ok"] = False
    res["error"] = f"{type(e).__name__}: {e}"[:300]
res["stdout"] = buf.getvalue()[-2000:]
if "answer" in ns:
    v = ns["answer"]
    if hasattr(v, "item") and not isinstance(v, (int, float)):
        try: v = v.item()
        except Exception: pass
    if isinstance(v, bool):
        res["type"], res["value"] = "bool", str(v)
    elif isinstance(v, float):
        res["type"], res["value"] = "float", repr(v)
    elif isinstance(v, (int, Fraction, Decimal)):
        res["type"], res["value"] = "exact", str(v)
    else:
        res["type"], res["value"] = "other", str(v)[:200]
print("\n__RESULT__" + json.dumps(res))
'''


@dataclass
class ExecResult:
    ok: bool
    value: str | None      # canonical answer or None
    error: str | None
    code: str | None


def extract_code(text: str) -> str | None:
    """Last fenced python block; if there is no fence but the text looks like code, the whole text."""
    if not text:
        return None
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return blocks[-1].strip()
    # unterminated fence (generation hit max_tokens or model forgot to close)
    m = re.search(r"```(?:python|py)?\s*\n(.*)$", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    if "answer =" in text or "answer=" in text:
        return text.strip()
    return None


def run_code(code: str, statement: str = "", timeout: float = 5.0) -> ExecResult:
    if not code:
        return ExecResult(False, None, "no code", code)
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=code, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return ExecResult(False, None, "timeout", code)
    out = p.stdout
    if "__RESULT__" not in out:
        return ExecResult(False, None, (p.stderr or "crash")[-300:], code)
    res = json.loads(out.rsplit("__RESULT__", 1)[1])
    value = None
    if res["type"] == "float":
        value = normalize(float(res["value"]), statement)
    elif res["type"] in ("exact", "other"):
        value = normalize(res["value"], statement)
        if value is None and res["type"] == "other":  # e.g. answer = "17 см"
            raw = extract_answer_text(res["value"])
            value = normalize(raw, statement) if raw else None
    if value is None and res["stdout"].strip():  # fall back to the last printed number
        raw = extract_answer_text(res["stdout"].strip().splitlines()[-1])
        value = normalize(raw, statement) if raw else None
    return ExecResult(res["ok"] and value is not None, value, res["error"], code)


def run_many(texts: list[str], statements: list[str], timeout: float = 5.0,
             workers: int = 8) -> list[ExecResult]:
    """Extract code from each model output and execute in parallel."""
    def one(args):
        text, st = args
        return run_code(extract_code(text), st, timeout)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, zip(texts, statements)))
