from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Mapping


DEFAULT_SESSION_RETENTION_HOURS = 24
DEFAULT_PERSISTENT_RETENTION_DAYS = 30
DEFAULT_MAX_RETENTION_DAYS = 365

_AADHAAR_PATTERN = re.compile(r"(?<!\d)(?:\d{4}[ -]?){2}\d{4}(?!\d)")
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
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
    )
    for category, pattern, replacement in patterns:
        redacted, replacements = pattern.subn(replacement, redacted)
        if replacements:
            categories.append(category)
    return RedactionResult(text=redacted, redacted_categories=tuple(categories))
