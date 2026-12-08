"""Prompting strategies. Every strategy returns a list of chat messages.

Few-shot examples always come from the *trn* part of the split (never val/test).
"""
from __future__ import annotations

import pandas as pd

FORMAT_RULES = (
    "Формат відповіді: ціле число (1220), десятковий дріб через крапку (17.7) "
    "або звичайний дріб a/b (9/10). Без одиниць виміру."
)

ZERO_SHOT = (
    "Розв'яжи задачу з математики для 5 класу.\n"
    "Напиши лише кінцеву відповідь у вигляді: Відповідь: <число>\n"
    f"{FORMAT_RULES}\n\nЗадача: {{statement}}"
)

COT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком: "
    "запиши кожну дію окремо й обчислюй уважно (багатоцифрові числа — стовпчиком, "
    "десяткові дроби — вирівнюючи коми). Наприкінці напиши рядок:\n"
    "Відповідь: <число>\n"
    f"{FORMAT_RULES}\n\nЗадача: {{statement}}"
)

PLAN_SOLVE = (
    "Розв'яжи задачу з математики для 5 класу.\n"
    "1) Спочатку визнач, що відомо і що треба знайти.\n"
    "2) Склади план розв'язування (які дії і в якому порядку).\n"
    "3) Виконай план, ретельно перевіряючи кожне обчислення.\n"
    "4) Перевір, чи відповідь має сенс.\n"
    "Наприкінці напиши рядок: Відповідь: <число>\n"
    f"{FORMAT_RULES}\n\nЗадача: {{statement}}"
)

POT = (
    "Розв'яжи задачу з математики для 5 класу за допомогою Python.\n"
    "Спочатку коротко (1–3 речення) поясни, що треба знайти і які дії виконати. "
    "Потім напиши один блок ```python```, який обчислює результат і записує його у змінну `answer`.\n"
    "Правила для коду:\n"
    "- Уважно переписуй числа з умови. У задачі десяткова кома: 5,4 означає 5.4. "
    "Знак «:» означає ділення, «×» — множення, ² і ³ — степені.\n"
    "- Для точності використовуй Fraction (вже імпортований): Fraction('26.38'), Fraction(3, 4). "
    "Не використовуй float.\n"
    "- Не використовуй round(): він округлює 2.5 до 2. Округлення числа n до розряду r "
    "(10, 100, 1000, ...) за шкільним правилом: (n + r // 2) // r * r.\n"
    "- Доступні також math, gcd, lcm.\n"
    "- `answer` має бути одним числом (int або Fraction) — саме тим, про яке питають "
    "(остача, чисельник, кількість, швидкість у потрібних одиницях тощо).\n\n"
    "Задача: {statement}"
)

TEACHER_HINT = (
    "\n\nПідказка для перевірки: правильна відповідь {answer}. "
    "Напиши звичайний розв'язок, у якому код сам обчислює цю відповідь з даних задачі "
    "(не записуй відповідь у код напряму і не згадуй підказку)."
)

TEMPLATES = {"zero_shot": ZERO_SHOT, "cot": COT, "plan_solve": PLAN_SOLVE, "pot": POT}
CODE_STRATEGIES = {"pot", "fewshot_pot"}


def steps_solution(row) -> str:
    """Short exemplar solution made only from the dataset's own `steps` and `answer` fields."""
    steps = list(row["steps"]) if len(row["steps"]) else []
    ans = row["answer"]
    if steps:
        return "Проміжні результати: " + ", ".join(steps) + ".\nВідповідь: " + ans
    return "Відповідь: " + ans


def pick_shots(pool: pd.DataFrame, skill: str, k: int, seed: int = 0,
               exclude_id: str | None = None) -> pd.DataFrame:
    """k examples of the same skill from the few-shot pool (deterministic)."""
    cand = pool[(pool["skill"] == skill) & (pool["id"] != exclude_id)]
    if len(cand) == 0:
        cand = pool
    return cand.sample(min(k, len(cand)), random_state=seed)


def build_messages(strategy: str, statement: str, *, skill: str | None = None,
                   pool: pd.DataFrame | None = None, k: int = 3,
                   solution_col: str | None = None) -> list[dict]:
    """
    strategy: zero_shot | cot | plan_solve | pot | fewshot_cot | fewshot_pot
    fewshot_cot uses `steps`-based exemplars from `pool`;
    fewshot_pot needs a pool with a column of verified teacher solutions (`solution_col`).
    """
    if strategy in TEMPLATES:
        return [{"role": "user", "content": TEMPLATES[strategy].format(statement=statement)}]

    base = {"fewshot_cot": COT, "fewshot_pot": POT}[strategy]
    shots = pick_shots(pool, skill, k)
    msgs = []
    for _, r in shots.iterrows():
        msgs.append({"role": "user", "content": base.format(statement=r["statement"])})
        sol = r[solution_col] if solution_col else steps_solution(r)
        msgs.append({"role": "assistant", "content": sol})
    msgs.append({"role": "user", "content": base.format(statement=statement)})
    return msgs


def is_code_strategy(strategy: str) -> bool:
    return strategy in CODE_STRATEGIES
