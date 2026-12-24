"""Checks that eligibility.py decides like the proved rules in lean/Eligibility.lean.

  python tests/lean_agreement.py generate cases.txt
  lake exe check < cases.txt > results.txt        (from lean/)
  python tests/lean_agreement.py compare cases.txt results.txt
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api_contracts import SupportedLocale  # noqa: E402
from eligibility import (  # noqa: E402
    EligibilityCriterionResult,
    _assessment_level,
    _evaluate,
    _merge_conflicting_limits,
)
from eligibility_text import ASSESSMENT_TEXT  # noqa: E402
from profile_facts import ProfileFact  # noqa: E402

CASES = 20_000
STATES = ("bihar", "goa", "kerala")
# Position is the key number in Lean, where 0 is the state.
KEYS = ("state", "age_years", "annual_household_income", "disability_percentage", "is_student", "is_farmer", "is_woman")
NUMBERS, FLAGS = range(1, 4), range(4, 7)


def random_case(pick: random.Random) -> str:
    facts = []
    if pick.random() < 0.6:
        facts.append(f"0:t:{pick.choice(STATES)}")
    facts += [f"{key}:n:{pick.randint(0, 6)}" for key in NUMBERS if pick.random() < 0.6]
    facts += [f"{key}:b:{pick.randint(0, 1)}" for key in FLAGS if pick.random() < 0.6]
    rules = []
    for _ in range(pick.choice((0, 1, 2, 3, 4, 6))):
        kind = pick.choice(("limit", "limit", "limit", "flag", "manual"))
        if kind == "limit":
            # A small range makes equal, conflicting and impossible limits common.
            rules.append(f"{pick.choice(NUMBERS)}:{pick.choice(('ge', 'le'))}:{pick.randint(0, 6)}")
        elif kind == "flag":
            rules.append(f"{pick.choice(FLAGS)}:eq:{pick.randint(0, 1)}")
        else:
            rules.append("9:manual")
    if pick.random() < 0.4:
        rules.append("0:in:" + ":".join(pick.sample(STATES, pick.randint(1, 2))))
    return ";".join(facts) + "|" + ";".join(rules)


def python_decision(case: str) -> str:
    fact_text, rule_text = case.split("|")
    facts = {}
    for entry in filter(None, fact_text.split(";")):
        number, kind, value = entry.split(":")
        key = KEYS[int(number)]
        facts[key] = ProfileFact(key, {"n": int, "b": lambda v: v == "1", "t": str}[kind](value), "case", 0)
    criteria = []
    for index, entry in enumerate(filter(None, rule_text.split(";"))):
        number, operator, *values = entry.split(":")
        key = None if operator == "manual" else KEYS[int(number)]
        operator = {"ge": "gte", "le": "lte", "manual": "manual_review"}.get(operator, operator)
        expected = {
            "gte": lambda: int(values[0]), "lte": lambda: int(values[0]),
            "eq": lambda: values[0] == "1", "in": lambda: tuple(values), "manual_review": lambda: None,
        }[operator]()
        criteria.append(EligibilityCriterionResult(
            criterion_id=str(index), fact_key=key, operator=operator, expected=expected,
            status=_evaluate(facts.get(key), operator, expected) if key else "unknown",
            explanation="", evidence="", scheme_id="s", scheme_name="S", source_url=None, priority=0,
        ))
    kept = _merge_conflicting_limits(criteria, ASSESSMENT_TEXT[SupportedLocale.ENGLISH])
    return f"{_assessment_level(kept)}|{' '.join(item.status for item in kept)}"


def compare(cases: list[str], results: list[str]) -> int:
    if len(cases) != len(results):
        print(f"{len(cases)} cases but {len(results)} results")
        return 1
    decisions = [python_decision(case) for case in cases]
    different = [item for item in zip(cases, decisions, results) if item[1] != item[2]]
    for case, ours, proved in different[:5]:
        print(f"case   {case}\npython {ours}\nlean   {proved}")
    levels = Counter(decision.split("|")[0] for decision in decisions)
    print(f"{len(cases) - len(different)} of {len(cases)} cases agree; levels seen: {dict(levels)}")
    # A run that never reaches some level would prove little about it.
    return 1 if different or len(levels) < 4 else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("generate", "compare"))
    parser.add_argument("cases", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--count", type=int, default=CASES)
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.action == "generate":
        pick = random.Random(arguments.seed)
        arguments.cases.write_text(
            "\n".join(random_case(pick) for _ in range(arguments.count)) + "\n", encoding="utf-8", newline="\n",
        )
        return 0
    if arguments.results is None:
        parser.error("compare needs the results file")
    return compare(
        arguments.cases.read_text(encoding="utf-8").splitlines(),
        arguments.results.read_text(encoding="utf-8").splitlines(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
