from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, replace
from typing import Callable, Literal, Mapping, Sequence

from amounts import _AMOUNT_UNITS, figures_in_text, marked_rupee_amount
from api_contracts import SupportedLocale
from eligibility_text import ASSESSMENT_TEXT, profile_question
# assert_profile_fact, extract_profile_facts and normalized_fact_value are re-exported for callers.
from profile_facts import (
    FactKey,
    ProfileFact,
    assert_profile_fact,
    extract_profile_facts,
    normalized_fact_value,
)


CriterionStatus = Literal["met", "not_met", "unknown"]
AssessmentLevel = Literal["likely", "possible", "unknown", "unlikely"]


@dataclass(frozen=True)
class EligibilityCriterionResult:
    criterion_id: str
    fact_key: FactKey | None
    operator: str
    expected: bool | int | str | tuple[str, ...] | None
    status: CriterionStatus
    explanation: str
    evidence: str
    scheme_id: str
    scheme_name: str
    source_url: str | None
    priority: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        if isinstance(self.expected, tuple):
            data["expected"] = list(self.expected)
        return data


@dataclass(frozen=True)
class EligibilityAssessment:
    scheme_id: str | None
    scheme_name: str | None
    level: AssessmentLevel
    disclaimer: str
    criteria: tuple[EligibilityCriterionResult, ...]
    missing_fact: FactKey | None
    missing_expected: bool | int | str | tuple[str, ...] | None
    next_question: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "scheme_id": self.scheme_id,
            "scheme_name": self.scheme_name,
            "level": self.level,
            "disclaimer": self.disclaimer,
            "criteria": [criterion.to_dict() for criterion in self.criteria],
            "missing_fact": self.missing_fact,
            "missing_expected": (
                list(self.missing_expected)
                if isinstance(self.missing_expected, tuple)
                else self.missing_expected
            ),
            "next_question": self.next_question,
        }


_AGE_UNIT = r"(?:years?|yrs?)"
_LOWER_AGE_WORDS = (
    r"at\s+least|minimum(?:\s+of)?|above|over|more\s+than|not\s+(?:be\s+)?less\s+than|"
    r"greater\s+than"
)
_UPPER_AGE_WORDS = (
    r"not\s+(?:be\s+)?(?:exceed(?:ing)?|more\s+than|greater\s+than|above|older\s+than)|"
    r"maximum(?:\s+of)?|up\s?to|below|under|less\s+than|at\s+most"
)
_AGE_WORD_PATTERN = re.compile(r"\b(?:age|aged|ages)\b", re.I)
_AGE_RANGE_PATTERN = re.compile(
    rf"(\d{{1,3}})\s*(?:-|–|—|to|and)\s*(\d{{1,3}})\s*{_AGE_UNIT}",
    re.I,
)
_MINIMUM_AGE_PATTERNS = (
    re.compile(rf"\b(?:age|aged)\b.{{0,40}}?(?:{_LOWER_AGE_WORDS})\s*(\d{{1,3}})", re.I),
    re.compile(rf"(?:{_LOWER_AGE_WORDS})\s*(\d{{1,3}})\s*{_AGE_UNIT}\s*(?:of\s+age|old|in\s+age)", re.I),
    re.compile(rf"(\d{{1,3}})\s*{_AGE_UNIT}\s*(?:of\s+age\s*)?(?:or|and)\s*(?:above|more|older|over)", re.I),
    re.compile(r"(?:completed|attained)\s+(?:the\s+)?age\s+of\s+(\d{1,3})", re.I),
    re.compile(r"(?:completed|attained)\s+(\d{1,3})\s*years?\s+of\s+age", re.I),
)
_MAXIMUM_AGE_PATTERNS = (
    re.compile(rf"\b(?:age|aged)\b.{{0,40}}?(?:{_UPPER_AGE_WORDS})\s*(\d{{1,3}})", re.I),
    re.compile(rf"(?:{_UPPER_AGE_WORDS})\s*(\d{{1,3}})\s*{_AGE_UNIT}\s*(?:of\s+age|old|in\s+age)", re.I),
    re.compile(rf"(\d{{1,3}})\s*{_AGE_UNIT}\s*(?:of\s+age\s*)?or\s*(?:less|lesser|below|younger|under)", re.I),
)
# These clauses state someone else's age, or a duration instead of an age. Reading
# them as the applicant's age wrongly rules out, say, a parent applying for a child.
_NON_APPLICANT_AGE_PATTERN = re.compile(
    r"\b(?:child(?:ren)?|son|daughter|ward|kids?|infants?|babies|baby|boys?|girls?|"
    r"dependents?|spouse|wife|husband|father|mother|parents?|guardians?|siblings?|"
    r"brothers?|sisters?|deceased|relax\w*)\b",
    re.I,
)
_DURATION_PATTERN = re.compile(
    r"\b(?:resid\w*|domicile\w*|experience|service|served|working|employ\w*|member\w*|"
    r"regist\w*|contribut\w*|completion|period|married|marriage|business|operation\w*|"
    r"tenure|living|stay\w*|last|past|lease)\b",
    re.I,
)
_ASSESSMENT_ORDER: Mapping[str, int] = {
    "likely": 0,
    "possible": 1,
    "unknown": 2,
    "unlikely": 3,
}


def _plausible_age(value: str) -> int | None:
    age = int(value)
    return age if 1 <= age <= 120 else None


_NEGATED_COMPLETION = re.compile(
    r"(?:\bnot|n't)\s+(?:(?:have|has|yet|been)\s+){0,3}(completed|attained|reached|crossed)\s+"
    r"(?:(?:the\s+)?age\s+of\s+(\d{1,3})(?:\s*(?:\([^)]*\)\s*)?years?)?|"
    r"(\d{1,3})\s*(?:\([^)]*\)\s*)?years?\s+of\s+age)",
    re.I,
)
_NEGATED_BOUNDS = (
    # "not less than 18 or more than 50" negates both halves.
    (re.compile(
        r"\b(?:not|no)\s+(?:be\s+)?less\s+than\s+(\d{1,3}(?:\s*years?(?:\s+old|\s+of\s+age)?)?)\s+(?:or|and|nor)\s+"
        r"(?:more|greater|older)\s+than\b",
        re.I,
    ), r"at least \1 and at most"),
    (re.compile(r"\b(?:not|no)\s+(?:(?:be|been)\s+)?(?:less\s+than|lower\s+than|younger\s+than|below|under)\b", re.I), "at least"),
    (re.compile(
        r"\b(?:not|no)\s+(?:(?:be|been|have)\s+)?(?:(?:more|greater|older|higher)\s+than|above|over|beyond|exceed(?:ing|ed|s)?)\b",
        re.I,
    ), "at most"),
)
_LEFTOVER_NEGATION = re.compile(r"(?:\bnot\b|n't\b|\bnever\b)[^.,;]{0,30}?\d", re.I)
_INELIGIBLE = re.compile(r"\b(?:not\s+(?:be\s+)?(?:eligible|allowed)|ineligible|excluded|can\s*not\s+apply)\b", re.I)
_SUBJECT = r"(?:(?:the|all|any)\s+)?(?:applicants?|persons?|individuals?|candidates?|those)"
_OUTCOME = (
    r"\s*,?\s*(?:(?:is|are|shall|will|would)\s+)?(?:be\s+)?(?:not\s+(?:be\s+)?eligible|ineligible|excluded)"
    r"(?:\s+(?:to\s+apply|for\s+(?:the|this)\s+scheme|from\s+(?:the|this)\s+scheme))?\s*\.?"
)
_OVER = r"above|over|more\s+than|older\s+than|greater\s+than"
_UNDER = r"below|under|less\s+than|younger\s+than"
_EXCLUDED_AGE = (
    rf"(?:(?P<{{d}}>{_OVER}|{_UNDER})\s+(?:the\s+age\s+of\s+)?(?P<{{n}}>\d{{{{1,3}}}})(?:\s+years?(?:\s+of\s+age|\s+old|\s+in\s+age)?)?"
    rf"|(?P<{{m}}>\d{{{{1,3}}}})\s+years?(?:\s+of\s+age)?\s+(?:and|or)\s+(?P<{{e}}>above|more|older|below|less|younger))"
)
_EXCLUDED_AGE_PATTERN = re.compile(
    rf"{_SUBJECT}\s+(?:(?:who\s+(?:is|are)|whose\s+age\s+is|aged)\s+)?(?:aged\s+)?"
    + _EXCLUDED_AGE.format(d="d1", n="n1", m="m1", e="e1")
    + rf"(?:\s+or\s+{_EXCLUDED_AGE.format(d='d2', n='n2', m='m2', e='e2')})?"
    + _OUTCOME,
    re.I,
)
_EXCLUDED_INCOME_PATTERN = re.compile(
    rf"{_SUBJECT}\s+(?:whose|with|having)\s+(?:an?\s+)?(?:(?:annual|yearly)\s+)?(?:(?:family|household)\s+)?"
    rf"(?:(?:annual|yearly)\s+)?income\s+(?:(?:is\s+)?(?:above|over|more\s+than|greater\s+than)|exceeds|exceeding)\s+"
    rf"(?P<amount>(?:₹|rs\.?|inr)\s*\d[\d,.]*(?:\s*(?:{_AMOUNT_UNITS}))?(?:\s*/-)?)"
    rf"(?:\s+(?:per\s+annum|per\s+year|annually|a\s+year))?" + _OUTCOME,
    re.I,
)
# Words that limit a rule to one group, unless the clause demands it of every applicant.
_GROUP_WORDS = re.compile(
    r"\b(?:(?i:bride|bridegroom|groom|male|female|men|man|women|woman|widows?|widowers?|"
    r"ex-?service\s?(?:man|men|woman|women)|veteran|young|category|categories|pwd|pwbd|divyang\w*|"
    r"disabilit(?:y|ies)|disabled|general)|SC|ST|OBC|EBC)\b"
)
# These limit the clause even when it opens with "The applicant must be".
_STRONG_GROUP = re.compile(
    r"\bin\s+(?:the\s+)?case\s+of\b|\bclass(?:es)?\s*[-:]?\s*(?:\d|[IVX]+\b)|\bdeceased\b|"
    r"\bfor\s+(?:the\s+)?(?:women|men|females?|males?|SC|ST|OBC|PwD|widows?)\b|"
    r"^[^:]{0,120}\b(?:graduat\w*|post-?graduat\w*|diploma|degree|courses?|research|stud(?:y|ies)|"
    r"university|institute|college|school)\b[^:]{0,60}:",
    re.I,
)
_EVERY_APPLICANT = re.compile(
    r"(?:only\s+)?(?:(?:the|all|an?)\s+)?applicants?\s+(?:must|should|shall|has\s+to|needs\s+to)\s+(?:be|belong)\b",
    re.I,
)


def _limited_to_group(clause: str) -> bool:
    if _STRONG_GROUP.search(clause):
        return True
    return bool(_GROUP_WORDS.search(clause)) and not _EVERY_APPLICANT.match(clause)


def _excluded_bounds(clause: str) -> list[tuple[FactKey, str, int]]:
    """Inverse rules for a clause that plainly says who is not eligible."""

    if _limited_to_group(clause) or _NON_APPLICANT_AGE_PATTERN.search(clause):
        return []
    income = _EXCLUDED_INCOME_PATTERN.fullmatch(clause)
    if income:
        amount = marked_rupee_amount(income.group("amount"))
        annual = re.search(r"annual|per\s+annum|per\s+year|yearly|a\s+year", clause, re.I)
        return [("annual_household_income", "lte", amount)] if amount and annual else []
    match = _EXCLUDED_AGE_PATTERN.fullmatch(clause)
    if not match:
        return []
    rules: list[tuple[FactKey, str, int]] = []
    for index in ("1", "2"):
        direction, number = match.group("d" + index), match.group("n" + index)
        if number:
            over = re.fullmatch(_OVER, direction, re.I)
            rules.append(("age_years", "lte" if over else "gte", int(number)))
        elif match.group("m" + index):
            limit = int(match.group("m" + index))
            over = match.group("e" + index).casefold() in {"above", "more", "older"}
            rules.append(("age_years", "lte", limit - 1) if over else ("age_years", "gte", limit + 1))
    return rules


def _applicant_age_bounds(clause: str) -> tuple[int | None, int | None]:
    """Read an age rule only when it clearly describes the applicant's age."""

    if _NON_APPLICANT_AGE_PATTERN.search(clause) or _limited_to_group(clause):
        return None, None
    if _INELIGIBLE.search(clause):
        rules = _excluded_bounds(clause)
        bounds = {op: value for key, op, value in rules if key == "age_years"}
        return bounds.get("gte"), bounds.get("lte")

    negated_maximum: list[int] = []

    def take(match: re.Match[str]) -> str:
        limit = int(match.group(2) or match.group(3))
        # "not crossed 40" still allows 40; "not completed 60" does not allow 60.
        negated_maximum.append(limit if match.group(1).casefold() == "crossed" else limit - 1)
        return " "

    clause = _NEGATED_COMPLETION.sub(take, clause)
    for pattern, replacement in _NEGATED_BOUNDS:
        clause = pattern.sub(replacement, clause)
    if _LEFTOVER_NEGATION.search(clause):
        return None, None
    has_age_word = bool(_AGE_WORD_PATTERN.search(clause)) or bool(negated_maximum)
    if not has_age_word and _DURATION_PATTERN.search(clause):
        return None, None

    age_range = _AGE_RANGE_PATTERN.search(clause)
    if age_range and (has_age_word or re.search(r"\bbetween\b", clause, re.I)):
        minimum, maximum = int(age_range.group(1)), int(age_range.group(2))
        if 0 < minimum < maximum <= 120:
            return minimum, maximum
        return None, None

    def values(patterns: tuple[re.Pattern[str], ...]) -> set[int]:
        return {
            age
            for pattern in patterns
            for match in pattern.finditer(clause)
            if (age := _plausible_age(match.group(1))) is not None
        }

    minimums = values(_MINIMUM_AGE_PATTERNS)
    maximums = values(_MAXIMUM_AGE_PATTERNS) | set(negated_maximum)
    # Two different ages on one side mean two groups; neither applies to everyone.
    if len(minimums) > 1 or len(maximums) > 1:
        return None, None
    return next(iter(minimums), None), next(iter(maximums), None)


def _criterion_id(
    scheme_id: str,
    fact_key: FactKey | None,
    operator: str,
    expected: object,
    evidence: str,
) -> str:
    payload = f"{scheme_id}\0{fact_key}\0{operator}\0{expected!r}\0{evidence}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _clauses(text: str) -> tuple[str, ...]:
    parts = re.split(r"(?:\r?\n)+|(?<=[.!?])\s+(?=[A-Z])", text)
    clauses = []
    for part in parts:
        cleaned = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", part).strip()
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = " ".join(cleaned.split())
        if cleaned.casefold().startswith(
            ("scheme name:", "ministry:", "applicable states:", "section:")
        ):
            continue
        if cleaned:
            clauses.append(cleaned[:1_000])
    return tuple(clauses)


def _evaluate(
    fact: ProfileFact | None,
    operator: str,
    expected: bool | int | str | tuple[str, ...] | None,
) -> CriterionStatus:
    if fact is None or fact.status == "contradictory" or fact.value is None:
        return "unknown"
    if operator == "eq":
        return "met" if fact.value == expected else "not_met"
    if operator == "gte" and isinstance(fact.value, int) and isinstance(expected, int):
        return "met" if fact.value >= expected else "not_met"
    if operator == "lte" and isinstance(fact.value, int) and isinstance(expected, int):
        return "met" if fact.value <= expected else "not_met"
    if operator == "in" and isinstance(fact.value, str) and isinstance(expected, tuple):
        allowed = {item.casefold() for item in expected}
        return "met" if fact.value.casefold() in allowed else "not_met"
    return "unknown"


def _read_exclusion_clause(
    clause: str,
    source: Mapping[str, object],
    add_bound: Callable[..., None],
    review: Callable[..., None],
) -> None:
    if clause.casefold().strip(" .-") in {"", "na", "n/a", "none", "nil", "not applicable"}:
        return
    review(clause, source, "exclusion")
    for rule in _excluded_bounds(clause):
        add_bound(*rule, clause, source)


def _read_eligibility_clause(
    clause: str,
    source: Mapping[str, object],
    add: Callable[..., None],
    add_bound: Callable[..., None],
    review: Callable[..., None],
    text_for: Mapping[str, str],
) -> None:
    recognized = False
    lowered = clause.casefold()

    minimum_age, maximum_age = _applicant_age_bounds(clause)
    if minimum_age is not None:
        add_bound("age_years", "gte", minimum_age, clause, source)
        recognized = True
    if maximum_age is not None:
        add_bound("age_years", "lte", maximum_age, clause, source)
        recognized = True

    income_operator = re.search(
        r"\b(?:income|earnings).{0,100}?(?:must not exceed|should not exceed|"
        r"not exceed|less than|below|within|up\s*to|upto).{0,30}",
        clause,
        re.I,
    )
    if (
        income_operator
        and not _limited_to_group(clause)
        and not _INELIGIBLE.search(clause)
        and not re.search(r"per\s+month", clause, re.I)
    ):
        amount = marked_rupee_amount(clause[income_operator.start() :])
        annual_context = re.search(
            r"annual|per\s+annum|per\s+year|yearly",
            clause,
            re.I,
        )
        if amount is not None and annual_context:
            add_bound("annual_household_income", "lte", amount, clause, source)
            recognized = True
    elif _INELIGIBLE.search(clause):
        for rule in _excluded_bounds(clause):
            if rule[0] == "annual_household_income":
                add_bound(*rule, clause, source)
                recognized = True

    disability = re.search(
        r"(?:disability percentage|disabled).{0,30}?(\d{1,3})\s*%\s*(?:or|and)?\s*(?:above|more|higher)",
        clause,
        re.I,
    )
    if disability:
        percentage = int(disability.group(1))
        add(
            "disability_percentage",
            "gte",
            percentage,
            clause,
            source,
            70,
            text_for["disability_min"].format(n=percentage),
        )
        recognized = True

    audience_rules: tuple[tuple[FactKey, str], ...] = (
        ("is_student", r"(?:a\s+)?student"),
        ("is_farmer", r"(?:a\s+)?farmer"),
        ("is_woman", r"(?:a\s+)?(?:woman|widow)"),
        ("has_disability", r"disabled"),
    )
    for fact_key, noun in audience_rules:
        if re.search(rf"\bapplicant\s+(?:must|should)\s+be\s+{noun}\b", clause, re.I):
            add(fact_key, "eq", True, clause, source, 70, text_for[fact_key])
            recognized = True

    if not recognized and len(lowered) >= 15 and lowered not in {
        "eligibility",
        "eligibility criteria",
        "the following criteria must be fulfilled:",
    }:
        review(clause, source)


def _merge_conflicting_limits(
    criteria: Sequence[EligibilityCriterionResult],
    text_for: Mapping[str, str],
) -> list[EligibilityCriterionResult]:
    # Several different limits for one fact belong to groups we cannot tell apart,
    # so only the loosest can rule anyone out.
    loosest: dict[tuple[FactKey, str], int] = {}
    conflicting: set[tuple[FactKey, str]] = set()
    for item in criteria:
        if item.operator not in {"gte", "lte"} or item.fact_key is None:
            continue
        key = (item.fact_key, item.operator)
        value = item.expected
        assert isinstance(value, int)
        if key in loosest and loosest[key] != value:
            conflicting.add(key)
        choose = min if item.operator == "gte" else max
        loosest[key] = choose(loosest.get(key, value), value)
    impossible = {
        fact_key
        for (fact_key, operator), value in loosest.items()
        if operator == "gte" and value > loosest.get((fact_key, "lte"), value)
    }
    kept: list[EligibilityCriterionResult] = []
    seen: set[tuple[FactKey, str]] = set()
    for item in criteria:
        key = (item.fact_key, item.operator)
        if item.fact_key is None or key not in loosest or (
            key not in conflicting and item.fact_key not in impossible
        ):
            kept.append(item)
            continue
        if item.fact_key not in impossible:
            if item.expected != loosest[key] or key in seen:
                continue
            seen.add(key)
            if item.status != "met":
                kept.append(item)
                continue
        kept.append(replace(
            item,
            criterion_id=_criterion_id(
                item.scheme_id, None, "manual_review", item.expected, item.evidence,
            ),
            fact_key=None,
            operator="manual_review",
            expected=None,
            status="unknown",
            explanation=text_for["manual_review"],
            priority=0,
        ))
    return kept


def _assessment_level(criteria: Sequence[EligibilityCriterionResult]) -> AssessmentLevel:
    statuses = [criterion.status for criterion in criteria]
    if "not_met" in statuses:
        level = "unlikely"
    elif statuses and all(status == "met" for status in statuses):
        level = "likely"
    elif "unknown" in statuses and any(
        criterion.status == "met" and criterion.fact_key != "state"
        for criterion in criteria
    ):
        level = "possible"
    else:
        level = "unknown"
    return level


def _next_missing(
    criteria: Sequence[EligibilityCriterionResult],
    locale: SupportedLocale,
    declined_facts: frozenset[str],
) -> tuple[FactKey | None, bool | int | str | tuple[str, ...] | None, str | None]:
    missing = sorted(
        (
            criterion
            for criterion in criteria
            if criterion.status == "unknown"
            and criterion.fact_key is not None
            and criterion.fact_key not in declined_facts
        ),
        key=lambda item: (-item.priority, item.criterion_id),
    )
    missing_fact = missing[0].fact_key if missing else None
    missing_expected = missing[0].expected if missing else None
    next_question = profile_question(locale, missing_fact) if missing_fact else None
    return missing_fact, missing_expected, next_question


def assess_eligibility(
    evidence: Sequence[Mapping[str, object]],
    facts: Sequence[ProfileFact],
    *,
    locale: SupportedLocale,
    declined_facts: frozenset[str] = frozenset(),
) -> EligibilityAssessment:
    """Conservatively normalize supported criteria and preserve all uncertainty."""

    text_for = ASSESSMENT_TEXT[locale]
    if not evidence:
        return EligibilityAssessment(
            scheme_id=None,
            scheme_name=None,
            level="unknown",
            disclaimer=text_for["disclaimer"],
            criteria=(),
            missing_fact=None,
            missing_expected=None,
            next_question=None,
        )

    selected_scheme_id = str(evidence[0].get("scheme_id", "")) or None
    selected_scheme_name = str(evidence[0].get("scheme_name", "")) or None
    fact_map = {fact.key: fact for fact in facts}
    criteria: list[EligibilityCriterionResult] = []

    def add(
        fact_key: FactKey | None,
        operator: str,
        expected: bool | int | str | tuple[str, ...] | None,
        evidence_text: str,
        source: Mapping[str, object],
        priority: int,
        explanation: str,
    ) -> None:
        status = (
            _evaluate(fact_map.get(fact_key), operator, expected)
            if fact_key is not None
            else "unknown"
        )
        criteria.append(
            EligibilityCriterionResult(
                criterion_id=_criterion_id(
                    selected_scheme_id or "unknown",
                    fact_key,
                    operator,
                    expected,
                    evidence_text,
                ),
                fact_key=fact_key,
                operator=operator,
                expected=expected,
                status=status,
                explanation=explanation,
                evidence=evidence_text,
                scheme_id=selected_scheme_id or "unknown",
                scheme_name=selected_scheme_name or "Unknown scheme",
                source_url=(
                    str(source["source_url"])
                    if isinstance(source.get("source_url"), str)
                    else None
                ),
                priority=priority,
            )
        )

    def add_bound(
        fact_key: FactKey,
        operator: str,
        expected: int,
        clause: str,
        source: Mapping[str, object],
    ) -> None:
        name, priority = {
            ("age_years", "gte"): ("age_min", 90),
            ("age_years", "lte"): ("age_max", 90),
            ("annual_household_income", "lte"): ("income_max", 80),
        }[(fact_key, operator)]
        add(fact_key, operator, expected, clause, source, priority, text_for[name].format(n=expected))

    def review(clause: str, source: Mapping[str, object], operator: str = "manual_review") -> None:
        add(None, operator, None, clause, source, 0, text_for[operator])

    selected_evidence = [
        item
        for item in evidence
        if str(item.get("scheme_id", "")) == selected_scheme_id
        and item.get("section") in {"eligibility", "exclusions"}
    ]
    for source in selected_evidence:
        text = source.get("supporting_text")
        if not isinstance(text, str):
            continue
        for clause in _clauses(text):
            if source.get("section") == "exclusions":
                _read_exclusion_clause(clause, source, add_bound, review)
            else:
                _read_eligibility_clause(clause, source, add, add_bound, review, text_for)

    criteria[:] = _merge_conflicting_limits(criteria, text_for)

    source_is_verified = any(
        str(source.get("scheme_id", "")) == selected_scheme_id
        and source.get("source_status") == "verified"
        and isinstance(source.get("source_url"), str)
        and bool(source.get("source_url"))
        for source in evidence
    )
    if selected_scheme_id and not source_is_verified:
        add(
            None,
            "source_verification",
            None,
            "The retrieved record does not have verified official provenance.",
            evidence[0],
            0,
            text_for["source_verification"],
        )

    states: tuple[str, ...] = ()
    for source in evidence:
        if str(source.get("scheme_id", "")) != selected_scheme_id:
            continue
        raw_states = source.get("applicable_states")
        if isinstance(raw_states, list):
            states = tuple(
                str(item)
                for item in raw_states
                if isinstance(item, str)
                and item.casefold() not in {"all", "all india", "india", "nationwide", "unspecified"}
            )
        if states:
            add(
                "state",
                "in",
                states,
                f"Applicable states: {', '.join(states)}",
                source,
                100,
                text_for["state"].format(states=", ".join(states)),
            )
            break

    level = _assessment_level(criteria)
    missing_fact, missing_expected, next_question = _next_missing(
        criteria, locale, declined_facts
    )

    return EligibilityAssessment(
        scheme_id=selected_scheme_id,
        scheme_name=selected_scheme_name,
        level=level,
        disclaimer=text_for["disclaimer"],
        criteria=tuple(criteria),
        missing_fact=missing_fact,
        missing_expected=missing_expected,
        next_question=next_question,
    )


def assessment_rank(assessment: EligibilityAssessment) -> int:
    """Sort key that places the most promising scheme first."""

    return _ASSESSMENT_ORDER[assessment.level]
