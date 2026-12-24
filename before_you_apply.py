"""Lines of one scheme record worth reading before applying, each quoted word for word."""

import re
from collections.abc import Mapping, Sequence

from api_contracts import _CHUNK_HEADER_PATTERN, MAX_DOCUMENTS, MAX_QUOTE_CHARS, MAX_QUOTES
from scheme_ingestion import _FAQ_PATTERN, SENTENCE_END, plain_scheme_text

SECTIONS = ("eligibility", "exclusions", "application", "benefits", "faqs")
MAX_SECTION_CHUNKS = 30

_LIST_MARKER = re.compile(r"^(?:(?:[-*•●▪➢]|\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)]|step\s*\d+\s*[:.-]|note\s*(?:\d+)?\s*:)\s*)+", re.I)
_NOTHING = re.compile(r"(?:n\.?\s?/?\s?a|nil|none|not applicable|no exclusions?)\W*", re.I)

_NEGATION = r"(?:\bnot\b|n't\b|\bneither\b|\bnor\b|\bcannot\b|\bineligible\b|\bexcluded\b|\bno\s+(?:other|applicant|beneficiary|student|candidate|person))"
_RECEIVING = r"\b(?:receiv\w*|avail(?:s|ed|ing)?|get(?:s|ting)?|got|draw(?:s|ing|n)?|hold(?:s|ing)?|obtain\w*|enjoy\w*|in receipt of|taken|taking|benefited|covered under|claim(?:s|ed|ing)?|(?:beneficiar(?:y|ies)|recipients?) (?:of|under))\b"
_OTHER_SCHEME = (
    r"\b(?:any other|another|other|similar|same)\b(?:[\s/,-]+(?!(?:than|documents?)\b)[\w'()]+){0,5}?[\s/-]+"
    r"(?:scheme|scholarship|pension|yojana|stipend|fellowship|assistance|benefit|grant|subsidy|financial (?:aid|help))s?\b"
)
_PERSON = re.compile(r"\b(?:applicants?|beneficiar\w+|students?|candidates?|you|he|she|they|persons?|farmers?|wom[ae]n|child(?:ren)?|family|scholars?|holders?|awardees?|workers?|who|artists?|pensioners?|trainees?|widows?|fisherm[ae]n|units?|societ(?:y|ies)|undertakings?|enterprises?)\b", re.I)
_CLASH = tuple(re.compile(pattern, re.I) for pattern in (_NEGATION, _RECEIVING, _OTHER_SCHEME))
# Sentences that permit a second benefit, or only rank applicants, use the same words.
_PERMITS = re.compile(
    r"\b(?:no (?:bar|restriction|objection)|can also|may also|in addition to|even if|irrespective|regardless|whether or not|"
    r"priority|preference|eligible to apply|apply again|defaulter|not (?:be )?(?:barred|debarred|affect\w*|deprived|disqualif\w+)|does not (?:bar|affect|preclude|disqualify))\b",
    re.I,
)

_AMOUNT = r"(?:\d+|one|two|three|four|five|six|seven|ten|twelve|fifteen|thirty|forty[- ]five|sixty|ninety)(?:\s*\([\w ]+\))?"
_DATE = r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december)\b"
_LIMIT = (
    rf"(?:\b(?:within|not later than|no later than)\s+(?:within\s+)?(?:a (?:period|maximum) of\s+|the\s+)?{_AMOUNT}\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?)\b"
    r"|\b(?:on or before|before|by|till|until|is)\s+(?:the\s+)?" + _DATE + ")"
)
_DUTY = r"(?:should|must|shall|ha(?:s|ve) to|need(?:s|ed)? to|is to|are to|(?:is|are) required to)"
_DEADLINE = tuple(re.compile(pattern, re.I) for pattern in (
    # "The applicant must apply within ..." and "... should submit the form within ..."
    rf"\b{_DUTY}\s+(?:\w+\s+){{0,2}}?(?:apply|submit|register|file|lodge|send|furnish|intimate|enrol)\b.*{_LIMIT}",
    # "The application must be submitted within ..."
    rf"\b(?:application|claim|form|proposal|request|registration|(?:required|necessary|supporting) document)s?\b.{{0,100}}?\b{_DUTY}\s+be\s+(?:\w+\s+)?(?:submitted|made|filed|lodged|sent|furnished|applied|registered|preferred|done)\b.*{_LIMIT}",
    rf"\b(?:apply|submit (?:a |the |an |your )?(?:application|claim|form)\w*)\b.{{0,80}}?{_LIMIT}",
    rf"\blast date\b.{{0,60}}?\b(?:apply|appl\w+|submi\w+|registration)\b.{{0,60}}?{_LIMIT}",
    rf"\b(?:time limit|deadline)\b.{{0,60}}?\b(?:apply|appl\w+|submi\w+|claim\w*|registration)\b.{{0,60}}?{_LIMIT}",
    # "Within six months ..., the farmer must apply ..."
    rf"{_LIMIT}.{{0,120}}?\b(?:applicant|farmer|beneficiary|you)\s+{_DUTY}\s+(?:apply|register)\b",
    # "Last date of receipt of applications: 31st July"
    rf"\blast date\b.{{0,60}}?\b(?:appl\w+|submi\w+|registration)\b.{{0,30}}?(?::|\bwill be\b)\s*{_DATE}",
))
# Office processing, fund accounting and repayment are not the applicant's time limit.
_NOT_THEIRS = re.compile(
    r"\b(?:settle\w*|(?:after|on) (?:receipt of|receiving) (?:the )?applications?|utili[sz]ation|repa(?:y|id|yment)\w*|instal+ments?|process(?:ed|ing)|sanction(?:ed|ing)|disburs\w+|credited|"
    r"will be (?:verified|scrutini[sz]ed|forwarded|issued|paid|released|approved|informed|communicated)|"
    r"(?:department|office|officer|committee|bank|authority|ministry|board|agency|institut\w+|college|school)\s+(?:will|shall|should|must|has to|is to))\b",
    re.I,
)


def _cannot_combine(sentence: str) -> bool:
    return (
        all(pattern.search(sentence) for pattern in _CLASH)
        and bool(_PERSON.search(sentence))
        and not _PERMITS.search(sentence)
    )


def _deadline(sentence: str) -> bool:
    return any(pattern.search(sentence) for pattern in _DEADLINE) and not _NOT_THEIRS.search(sentence)


def _section_text(sections: Sequence[Mapping[str, object]], name: str) -> str:
    """One section put back together from its overlapping chunks."""

    chunks = list(dict.fromkeys(
        _CHUNK_HEADER_PATTERN.sub("", str(item.get("supporting_text", "")), count=1).strip()
        for item in sections if item.get("section") == name
    ))
    text = ""
    for chunk in chunks:
        overlap = next(
            (size for size in range(min(len(text), len(chunk)), 0, -1)
             if text.endswith(chunk[:size]) and (size == len(text) or text[-size - 1].isspace())),
            0,
        )
        text += chunk[overlap:] if overlap else f"\n{chunk}" if text else chunk
    # A section longer than the load limit ends mid-sentence, so its last line is left out.
    return text.rpartition("\n")[0] if len(chunks) >= MAX_SECTION_CHUNKS else text


def _sentences(text: str) -> list[str]:
    found = []
    for line in plain_scheme_text(text).split("\n"):
        for part in SENTENCE_END.split(_LIST_MARKER.sub("", line.strip())):
            part = _LIST_MARKER.sub("", part.strip())
            # Lead-ins, headings and questions state nothing on their own.
            if len(part.split()) >= 3 and not part.endswith((":", "?", ",")):
                found.append(part)
    return found


def build_before_you_apply(
    sections: Sequence[Mapping[str, object]],
    required_documents: Sequence[str] = (),
) -> dict[str, object] | None:
    if not sections:
        return None
    texts = {name: _section_text(sections, name) for name in SECTIONS}
    texts["faqs"] = "\n".join(answer for _, answer in _FAQ_PATTERN.findall(texts["faqs"]))
    by_section = {
        name: [] if _NOTHING.fullmatch(text.strip()) else _sentences(text)
        for name, text in texts.items()
    }
    wanted = {
        "cannot_apply": [("exclusions", line) for line in by_section["exclusions"]],
        "cannot_combine": [
            (name, line) for name, lines in by_section.items() for line in lines if _cannot_combine(line)
        ],
        "deadlines": [
            (name, line) for name, lines in by_section.items() for line in lines if _deadline(line)
        ],
    }
    card: dict[str, object] = {
        key: str(sections[0].get(key) or "") for key in ("scheme_id", "scheme_name", "myscheme_url")
    }
    # Groups where the record says more than is shown, so an empty one is not reported as silence.
    incomplete = []
    for group, matches in wanted.items():
        quotes: dict[str, dict[str, str]] = {}
        for section, line in matches:
            if len(line) <= MAX_QUOTE_CHARS:
                quotes.setdefault(line.casefold().rstrip(" .;"), {"quote": line, "section": section})
            else:
                incomplete.append(group)
        if len(quotes) > MAX_QUOTES:
            incomplete.append(group)
        card[group] = list(quotes.values())[:MAX_QUOTES]
    documents = list(dict.fromkeys(str(item) for item in required_documents if str(item).strip()))
    if len(documents) > MAX_DOCUMENTS or (
        not documents and re.search(r"\bdocuments?\b", " ".join(texts.values()), re.I)
    ):
        incomplete.append("documents")
    card["documents"] = documents[:MAX_DOCUMENTS]
    card["incomplete"] = list(dict.fromkeys(incomplete))
    return card
