from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Mapping


DEFAULT_SESSION_RETENTION_HOURS = 24
DEFAULT_PERSISTENT_RETENTION_DAYS = 30
DEFAULT_MAX_RETENTION_DAYS = 365

_AADHAAR_PATTERN = re.compile(r"(?<!\d)(?:\d{4}[ -]?){2}\d{4}(?!\d)")
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9](?:[ -]?\d){9}(?!\d)")
# "INR" plus seven digits is an amount, not an ID.
_VOTER_ID_PATTERN = re.compile(
    r"(?<![A-Z0-9])(?!INR)[A-Z]{3}\d{7}(?![A-Z0-9])", re.IGNORECASE
)
# Two round five-digit numbers, such as "60000-80000", are an income range.
_AMOUNT_RANGE = re.compile(r"[6-9]\d{2}00[ -]\d{3}00")
_AMOUNT_PREFIX = re.compile(
    r"(?:\u20b9|\b(?:rs\.?|inr|rupees|income))\s*(?:(?:is|of)\b|[:=-])?\s*$", re.IGNORECASE
)
_EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])",
    re.IGNORECASE,
)
_PAN_PATTERN = re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])", re.IGNORECASE)
_BANK_ACCOUNT_PATTERN = re.compile(
    r"\b(?:bank\s+)?(?:account|a/c)\s*(?:number|no\.?|#)?\s*[:=-]?\s*\d{9,18}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PrivacySettings:
    session_retention_hours: int = DEFAULT_SESSION_RETENTION_HOURS
    default_persistent_retention_days: int = DEFAULT_PERSISTENT_RETENTION_DAYS
    max_retention_days: int = DEFAULT_MAX_RETENTION_DAYS

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> PrivacySettings:
        values = os.environ if environment is None else environment
        session_hours = _bounded_int(
            values,
            "SESSION_RETENTION_HOURS",
            DEFAULT_SESSION_RETENTION_HOURS,
            1,
            168,
        )
        max_days = _bounded_int(
            values,
            "MAX_RETENTION_DAYS",
            DEFAULT_MAX_RETENTION_DAYS,
            1,
            365,
        )
        default_days = _bounded_int(
            values,
            "DEFAULT_PERSISTENT_RETENTION_DAYS",
            min(DEFAULT_PERSISTENT_RETENTION_DAYS, max_days),
            1,
            max_days,
        )
        return cls(
            session_retention_hours=session_hours,
            default_persistent_retention_days=default_days,
            max_retention_days=max_days,
        )


@dataclass(frozen=True)
class RedactionResult:
    text: str
    redacted_categories: tuple[str, ...]


def _bounded_int(
    environment: Mapping[str, str],
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    raw_value = environment.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def redact_sensitive_text(value: str) -> RedactionResult:
    redacted = value
    categories: list[str] = []
    patterns = (
        ("bank_account", _BANK_ACCOUNT_PATTERN, "[BANK ACCOUNT REDACTED]"),
        ("aadhaar", _AADHAAR_PATTERN, "[AADHAAR REDACTED]"),
        ("phone", _PHONE_PATTERN, "[PHONE REDACTED]"),
        ("email", _EMAIL_PATTERN, "[EMAIL REDACTED]"),
        ("pan", _PAN_PATTERN, "[PAN REDACTED]"),
        ("voter_id", _VOTER_ID_PATTERN, "[VOTER ID REDACTED]"),
    )
    for category, pattern, replacement in patterns:
        # Match with ASCII digits so every Indian script is covered. Lengths are unchanged.
        normalized = "".join(
            str(unicodedata.decimal(char)) if char.isdecimal() else char for char in redacted
        )
        pieces: list[str] = []
        end = 0
        for match in pattern.finditer(normalized):
            if category == "phone" and _AMOUNT_RANGE.fullmatch(match.group()):
                continue
            # An unbroken number after a currency or income word is an amount.
            if (
                category in {"aadhaar", "phone"}
                and match.group().isdecimal()
                and _AMOUNT_PREFIX.search(normalized, 0, match.start())
            ):
                continue
            pieces += (redacted[end : match.start()], replacement)
            end = match.end()
        if pieces:
            redacted = "".join(pieces) + redacted[end:]
            categories.append(category)
    return RedactionResult(text=redacted, redacted_categories=tuple(categories))
