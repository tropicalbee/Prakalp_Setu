from __future__ import annotations

import re
import unicodedata


_AMOUNT_UNITS = (
    r"crores?|lakhs?|lacs?|thousands?|"
    r"करोड़|लाख|हज़ार|हजार|কোটি|লাখ|লক্ষ|হাজাৰ|হাজার|கோடி|லட்சம்|ஆயிரம்|"
    r"కోటి|లక్ష|వేల|వేలు|કરોડ|લાખ|હજાર|കോടി|ലക്ഷം|ആയിരം|"
    r"ਕਰੋੜ|ਲੱਖ|ਹਜ਼ਾਰ|କୋଟି|ଲକ୍ଷ|ହଜାର"
)
_CRORE_UNITS = ("crore", "करोड़", "কোটি", "கோடி", "కోటి", "કરોડ", "കോടി", "ਕਰੋੜ", "କୋଟି")
_LAKH_UNITS = ("lakh", "lac", "लाख", "লাখ", "লক্ষ", "லட்சம்", "లక్ష", "લાખ", "ലക്ഷം", "ਲੱਖ", "ଲକ୍ଷ")
RUPEE_AMOUNT_PATTERN = re.compile(
    rf"(?:₹|rs\.?|inr)?\s*(\d[\d,.]*)\s*({_AMOUNT_UNITS}|k\b)?",
    re.I,
)
# Rule text mentions years and scheme numbers, so a limit needs a money marker.
_MARKED_RUPEE_AMOUNT_PATTERN = re.compile(
    rf"(?:₹|\brs\.?|\binr\b|\brupees?\b)\s*(\d[\d,.]*)\s*({_AMOUNT_UNITS}|k\b)?|"
    rf"(\d[\d,.]*)\s*({_AMOUNT_UNITS})|"
    r"(\d[\d,.]*)\s*(?:/-|rupees?\b)()",
    re.I,
)
def parse_number(value: str) -> float | None:
    ascii_value = "".join(
        str(unicodedata.digit(character))
        if unicodedata.category(character) == "Nd"
        else character
        for character in value
    )
    try:
        return float(ascii_value.replace(",", "").rstrip("."))
    except ValueError:
        return None


def rupee_value(number_text: str, unit_text: str | None) -> int | None:
    amount = parse_number(number_text)
    if amount is None:
        return None
    unit = (unit_text or "").casefold()
    multiplier = 1
    if unit.startswith(_CRORE_UNITS):
        multiplier = 10_000_000
    elif unit.startswith(_LAKH_UNITS):
        multiplier = 100_000
    elif unit:
        multiplier = 1_000
    converted = round(amount * multiplier)
    return converted if 0 <= converted <= 10_000_000_000 else None


def _rupee_amount(value: str) -> int | None:
    match = RUPEE_AMOUNT_PATTERN.search(value)
    return rupee_value(match.group(1), match.group(2)) if match else None


def marked_rupee_amount(value: str) -> int | None:
    match = _MARKED_RUPEE_AMOUNT_PATTERN.search(value)
    if not match:
        return None
    groups = [group for group in match.groups() if group is not None]
    return rupee_value(groups[0], groups[1] if len(groups) > 1 else None)


_NUMBER_WORD_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20,
    "twenty five": 25, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_NUMBER_WORD_PATTERN = re.compile(
    rf"\b({'|'.join(sorted(_NUMBER_WORD_VALUES, key=len, reverse=True))})[ -]"
    r"(hundred|thousand|lakhs?|lacs?|crores?)\b",
    re.I,
)


def figures_in_text(text: str) -> frozenset[float]:
    """Numbers in a text with lakh and crore units expanded, for comparing claims."""

    figures: set[float] = set()
    for match in RUPEE_AMOUNT_PATTERN.finditer(text):
        value = rupee_value(match.group(1), match.group(2))
        if value is not None:
            figures.add(float(value))
    for match in _NUMBER_WORD_PATTERN.finditer(text):
        base = _NUMBER_WORD_VALUES[match.group(1).casefold()]
        unit = match.group(2).casefold()
        multiplier = (
            100 if unit == "hundred"
            else 1_000 if unit == "thousand"
            else 10_000_000 if unit.startswith("crore")
            else 100_000
        )
        figures.add(float(base * multiplier))
    return frozenset(figures)
