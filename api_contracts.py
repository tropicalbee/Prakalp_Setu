from __future__ import annotations

import json
import re
import unicodedata
from enum import Enum
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from scheme_ingestion import plain_scheme_text


class SupportedLocale(str, Enum):
    ENGLISH = "en-IN"
    HINDI = "hi-IN"
    BENGALI = "bn-IN"
    TAMIL = "ta-IN"
    TELUGU = "te-IN"
    MARATHI = "mr-IN"
    GUJARATI = "gu-IN"
    MALAYALAM = "ml-IN"
    PUNJABI = "pa-IN"
    ODIA = "od-IN"
    ASSAMESE = "as-IN"


class StorageConsent(str, Enum):
    SESSION_ONLY = "session_only"
    PERSISTENT = "persistent"


class AnonymousSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    storage_consent: StorageConsent = StorageConsent.SESSION_ONLY
    retention_days: int | None = Field(default=None, ge=1, le=365)

    @model_validator(mode="after")
    def validate_retention_choice(self) -> "AnonymousSessionRequest":
        if (
            self.storage_consent == StorageConsent.SESSION_ONLY
            and self.retention_days is not None
        ):
            raise ValueError("retention_days is only valid for persistent storage")
        return self


LOCALE_NAMES: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "English",
    SupportedLocale.HINDI: "Hindi",
    SupportedLocale.BENGALI: "Bengali",
    SupportedLocale.TAMIL: "Tamil",
    SupportedLocale.TELUGU: "Telugu",
    SupportedLocale.MARATHI: "Marathi",
    SupportedLocale.GUJARATI: "Gujarati",
    SupportedLocale.MALAYALAM: "Malayalam",
    SupportedLocale.PUNJABI: "Punjabi",
    SupportedLocale.ODIA: "Odia",
    SupportedLocale.ASSAMESE: "Assamese",
}

StatusStage = Literal["reading", "searching", "checking", "writing"]

_STATUS_MESSAGES: Mapping[SupportedLocale, Mapping[StatusStage, str]] = {
    SupportedLocale.ENGLISH: {
        "reading": "Reading your question.",
        "searching": "Searching scheme evidence.",
        "checking": "Checking the eligibility rules.",
        "writing": "Writing your answer.",
    },
    SupportedLocale.HINDI: {
        "reading": "आपका सवाल पढ़ा जा रहा है।",
        "searching": "योजना की जानकारी खोजी जा रही है।",
        "checking": "पात्रता के नियम जाँचे जा रहे हैं।",
        "writing": "आपका उत्तर लिखा जा रहा है।",
    },
    SupportedLocale.BENGALI: {
        "reading": "আপনার প্রশ্নটি পড়া হচ্ছে।",
        "searching": "প্রকল্পের তথ্য খোঁজা হচ্ছে।",
        "checking": "যোগ্যতার নিয়ম যাচাই করা হচ্ছে।",
        "writing": "আপনার উত্তর লেখা হচ্ছে।",
    },
    SupportedLocale.TAMIL: {
        "reading": "உங்கள் கேள்வி படிக்கப்படுகிறது.",
        "searching": "திட்ட ஆதாரங்கள் தேடப்படுகின்றன.",
        "checking": "தகுதி விதிகள் சரிபார்க்கப்படுகின்றன.",
        "writing": "உங்கள் பதில் எழுதப்படுகிறது.",
    },
    SupportedLocale.TELUGU: {
        "reading": "మీ ప్రశ్నను చదువుతోంది.",
        "searching": "పథకం ఆధారాలను వెతుకుతోంది.",
        "checking": "అర్హత నియమాలను తనిఖీ చేస్తోంది.",
        "writing": "మీ సమాధానం రాస్తోంది.",
    },
    SupportedLocale.MARATHI: {
        "reading": "तुमचा प्रश्न वाचत आहे.",
        "searching": "योजनेची माहिती शोधत आहे.",
        "checking": "पात्रतेचे नियम तपासत आहे.",
        "writing": "तुमचे उत्तर लिहित आहे.",
    },
    SupportedLocale.GUJARATI: {
        "reading": "તમારો પ્રશ્ન વંચાઈ રહ્યો છે.",
        "searching": "યોજનાની માહિતી શોધાઈ રહી છે.",
        "checking": "પાત્રતાના નિયમો ચકાસાઈ રહ્યા છે.",
        "writing": "તમારો જવાબ લખાઈ રહ્યો છે.",
    },
    SupportedLocale.MALAYALAM: {
        "reading": "നിങ്ങളുടെ ചോദ്യം വായിക്കുന്നു.",
        "searching": "പദ്ധതിയുടെ തെളിവുകൾ തിരയുന്നു.",
        "checking": "യോഗ്യതാ നിയമങ്ങൾ പരിശോധിക്കുന്നു.",
        "writing": "നിങ്ങളുടെ മറുപടി എഴുതുന്നു.",
    },
    SupportedLocale.PUNJABI: {
        "reading": "ਤੁਹਾਡਾ ਸਵਾਲ ਪੜ੍ਹਿਆ ਜਾ ਰਿਹਾ ਹੈ।",
        "searching": "ਯੋਜਨਾ ਦੀ ਜਾਣਕਾਰੀ ਲੱਭੀ ਜਾ ਰਹੀ ਹੈ।",
        "checking": "ਯੋਗਤਾ ਦੇ ਨਿਯਮ ਜਾਂਚੇ ਜਾ ਰਹੇ ਹਨ।",
        "writing": "ਤੁਹਾਡਾ ਜਵਾਬ ਲਿਖਿਆ ਜਾ ਰਿਹਾ ਹੈ।",
    },
    SupportedLocale.ODIA: {
        "reading": "ଆପଣଙ୍କ ପ୍ରଶ୍ନ ପଢ଼ାଯାଉଛି।",
        "searching": "ଯୋଜନାର ତଥ୍ୟ ଖୋଜାଯାଉଛି।",
        "checking": "ଯୋଗ୍ୟତା ନିୟମ ଯାଞ୍ଚ କରାଯାଉଛି।",
        "writing": "ଆପଣଙ୍କ ଉତ୍ତର ଲେଖାଯାଉଛି।",
    },
    SupportedLocale.ASSAMESE: {
        "reading": "আপোনাৰ প্ৰশ্নটো পঢ়া হৈছে।",
        "searching": "আঁচনিৰ তথ্য বিচৰা হৈছে।",
        "checking": "যোগ্যতাৰ নিয়ম পৰীক্ষা কৰা হৈছে।",
        "writing": "আপোনাৰ উত্তৰ লিখা হৈছে।",
    },
}

AgentStep = Literal["search", "read", "check"]
_AGENT_STATUS: Mapping[SupportedLocale, tuple[str, str, str]] = {
    SupportedLocale.ENGLISH: ("Searching schemes.", "Reading {name}.", "Checking your details against {name}."),
    SupportedLocale.HINDI: ("योजनाएँ खोजी जा रही हैं।", "{name} पढ़ी जा रही है।", "{name} के नियमों से आपका विवरण मिलाया जा रहा है।"),
    SupportedLocale.BENGALI: ("প্রকল্প খোঁজা হচ্ছে।", "{name} পড়া হচ্ছে।", "{name} এর নিয়মের সঙ্গে আপনার তথ্য মেলানো হচ্ছে।"),
    SupportedLocale.TAMIL: ("திட்டங்கள் தேடப்படுகின்றன.", "{name} படிக்கப்படுகிறது.", "உங்கள் விவரங்கள் {name} விதிகளுடன் சரிபார்க்கப்படுகின்றன."),
    SupportedLocale.TELUGU: ("పథకాలను వెతుకుతోంది.", "{name} చదువుతోంది.", "మీ వివరాలను {name} నియమాలతో సరిపోల్చుతోంది."),
    SupportedLocale.MARATHI: ("योजना शोधत आहे.", "{name} वाचत आहे.", "तुमची माहिती {name} च्या नियमांशी तपासत आहे."),
    SupportedLocale.GUJARATI: ("યોજનાઓ શોધાઈ રહી છે.", "{name} વંચાઈ રહી છે.", "તમારી વિગતો {name} ના નિયમો સાથે ચકાસાઈ રહી છે."),
    SupportedLocale.MALAYALAM: ("പദ്ധതികൾ തിരയുന്നു.", "{name} വായിക്കുന്നു.", "നിങ്ങളുടെ വിവരങ്ങൾ {name} നിയമങ്ങളുമായി ഒത്തുനോക്കുന്നു."),
    SupportedLocale.PUNJABI: ("ਯੋਜਨਾਵਾਂ ਲੱਭੀਆਂ ਜਾ ਰਹੀਆਂ ਹਨ।", "{name} ਪੜ੍ਹੀ ਜਾ ਰਹੀ ਹੈ।", "ਤੁਹਾਡੇ ਵੇਰਵੇ {name} ਦੇ ਨਿਯਮਾਂ ਨਾਲ ਜਾਂਚੇ ਜਾ ਰਹੇ ਹਨ।"),
    SupportedLocale.ODIA: ("ଯୋଜନା ଖୋଜାଯାଉଛି।", "{name} ପଢ଼ାଯାଉଛି।", "ଆପଣଙ୍କ ବିବରଣୀ {name} ନିୟମ ସହ ଯାଞ୍ଚ କରାଯାଉଛି।"),
    SupportedLocale.ASSAMESE: ("আঁচনি বিচৰা হৈছে।", "{name} পঢ়া হৈছে।", "আপোনাৰ তথ্য {name} ৰ নিয়মৰ লগত মিলাই চোৱা হৈছে।"),
}

_ERROR_MESSAGES: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "I could not complete that request. Please try again.",
    SupportedLocale.HINDI: "अनुरोध पूरा नहीं हो सका। कृपया फिर कोशिश करें।",
    SupportedLocale.BENGALI: "অনুরোধটি সম্পূর্ণ করা যায়নি। আবার চেষ্টা করুন।",
    SupportedLocale.TAMIL: "கோரிக்கையை முடிக்க முடியவில்லை. மீண்டும் முயற்சிக்கவும்.",
    SupportedLocale.TELUGU: "అభ్యర్థనను పూర్తి చేయలేకపోయాను. మళ్లీ ప్రయత్నించండి.",
    SupportedLocale.MARATHI: "विनंती पूर्ण करता आली नाही. पुन्हा प्रयत्न करा.",
    SupportedLocale.GUJARATI: "વિનંતી પૂર્ણ થઈ શકી નથી. ફરી પ્રયાસ કરો.",
    SupportedLocale.MALAYALAM: "അഭ്യർത്ഥന പൂർത്തിയാക്കാനായില്ല. വീണ്ടും ശ്രമിക്കുക.",
    SupportedLocale.PUNJABI: "ਬੇਨਤੀ ਪੂਰੀ ਨਹੀਂ ਹੋ ਸਕੀ। ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।",
    SupportedLocale.ODIA: "ଅନୁରୋଧଟି ସମ୍ପୂର୍ଣ୍ଣ ହୋଇପାରିଲା ନାହିଁ। ପୁଣି ଚେଷ୍ଟା କରନ୍ତୁ।",
    SupportedLocale.ASSAMESE: "অনুৰোধটো সম্পূৰ্ণ কৰিব পৰা নগ'ল। আকৌ চেষ্টা কৰক।",
}

_OPAQUE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
_CHUNK_HEADER_PATTERN = re.compile(r"\AScheme Name:[^\n]*\n(?:[^\n]*\n){3}")
MAX_SOURCE_EXCERPT_CHARS = 700
MAX_CRITERIA = 100
MAX_QUOTES = 5
MAX_QUOTE_CHARS = 300
MAX_DOCUMENTS = 25
MAX_COMPARED_SCHEMES = 3
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
SSEEventName = Literal["status", "token", "sources", "result", "error", "done"]
_SSE_EVENT_NAMES = frozenset(
    {"status", "token", "sources", "result", "error", "done"}
)


def normalize_user_message(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    characters: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)
        if character in {"\n", "\t"} or not category.startswith("C"):
            characters.append(character)
    lines = [" ".join(line.split()) for line in "".join(characters).split("\n")]
    return "\n".join(line for line in lines if line).strip()


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4_000)
    conversation_id: str = Field(min_length=32, max_length=128)
    request_id: str = Field(min_length=16, max_length=64)
    locale: SupportedLocale

    @field_validator("message", mode="before")
    @classmethod
    def normalize_message(cls, value: Any) -> Any:
        return normalize_user_message(value) if isinstance(value, str) else value

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str) -> str:
        if not _OPAQUE_ID_PATTERN.fullmatch(value):
            raise ValueError("conversation_id must be an opaque server-issued identifier")
        return value

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value: str) -> str:
        if not _REQUEST_ID_PATTERN.fullmatch(value):
            raise ValueError("request_id must be an opaque idempotency identifier")
        return value


def locale_instruction(locale: SupportedLocale) -> str:
    language_name = LOCALE_NAMES[locale]
    return (
        f"The user selected {language_name} ({locale.value}). "
        f"Write the entire user-visible answer only in {language_name}. "
        "Copy scheme names exactly as the evidence writes them, in English letters. "
        "Never translate or transliterate a scheme name, and use no other script."
    )


def localized_status(locale: SupportedLocale, stage: StatusStage = "reading") -> str:
    return _STATUS_MESSAGES[locale][stage]


def agent_status(locale: SupportedLocale, step: AgentStep, name: str = "") -> str:
    return _AGENT_STATUS[locale][("search", "read", "check").index(step)].format(name=name)


def localized_error(locale: SupportedLocale) -> str:
    return _ERROR_MESSAGES[locale]


def encode_sse(event: SSEEventName, payload: Mapping[str, object]) -> str:
    if event not in _SSE_EVENT_NAMES:
        raise ValueError(f"unsupported SSE event: {event}")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


def final_response_text(result: Mapping[str, Any]) -> str:
    messages = result.get("messages")
    if not isinstance(messages, Sequence):
        return ""
    for message in reversed(messages):
        if getattr(message, "type", None) != "ai":
            continue
        text = _content_text(getattr(message, "content", None)).strip()
        if text:
            return text
    return ""


def source_excerpt(supporting_text: str) -> str:
    """Readable passage for citizens, without the chunk header or page markup."""

    body = plain_scheme_text(_CHUNK_HEADER_PATTERN.sub("", supporting_text, count=1))
    if len(body) <= MAX_SOURCE_EXCERPT_CHARS:
        return body
    return f"{body[:MAX_SOURCE_EXCERPT_CHARS].rsplit(' ', 1)[0]}..."


def _web_address(value: object) -> str | None:
    return value if isinstance(value, str) and value.startswith(("http://", "https://")) else None


def _criterion_rank(criterion: object) -> int:
    """Checkable criteria first, then exclusions, then the rest."""

    if not isinstance(criterion, Mapping):
        return 2
    if criterion.get("fact_key") is not None:
        return 0
    return 1 if "exclu" in str(criterion.get("operator", "")) else 2


def _append_evidence_sources(
    evidence: object,
    sources: list[dict[str, object]],
    seen: set[tuple[str, str, str]],
) -> None:
    if not isinstance(evidence, list):
        return
    for item in evidence:
        if not isinstance(item, dict):
            continue
        scheme_id = item.get("scheme_id")
        section = item.get("section")
        supporting_text = item.get("supporting_text")
        if not all(
            isinstance(value, str) and value
            for value in (scheme_id, section, supporting_text)
        ):
            continue
        key = (scheme_id, section, supporting_text)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "scheme_id": scheme_id,
                "scheme_name": item.get("scheme_name"),
                "section": section,
                "supporting_text": supporting_text,
                "excerpt": source_excerpt(supporting_text),
                "source_url": item.get("source_url"),
                "myscheme_url": _web_address(item.get("myscheme_url")),
                "reference_url": _web_address(item.get("reference_url")),
                "last_verified_at": item.get("last_verified_at"),
                "publication_status": item.get("publication_status"),
                "source_status": item.get("source_status"),
            }
        )


def retrieval_sources(result: Mapping[str, Any]) -> tuple[dict[str, object], ...]:
    sources: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    _append_evidence_sources(result.get("evidence"), sources, seen)

    messages = result.get("messages")
    if not isinstance(messages, Sequence):
        return tuple(sources)
    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue
        content = _content_text(getattr(message, "content", None))
        try:
            payload = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            continue
        evidence = payload.get("evidence") if isinstance(payload, dict) else None
        _append_evidence_sources(evidence, sources, seen)
    return tuple(sources)


def eligibility_result(result: Mapping[str, Any]) -> dict[str, object] | None:
    assessment = result.get("eligibility_assessment")
    if not isinstance(assessment, Mapping):
        return None
    level = assessment.get("level")
    criteria = assessment.get("criteria")
    if level not in {"likely", "possible", "unknown", "unlikely"}:
        return None
    if not isinstance(criteria, list):
        return None
    try:
        serialized = json.dumps(assessment, ensure_ascii=False, separators=(",", ":"))
        copied = json.loads(serialized)
    except (TypeError, ValueError):
        return None
    if not isinstance(copied, dict):
        return None
    if len(criteria) > MAX_CRITERIA:
        copied["criteria"] = sorted(copied["criteria"], key=_criterion_rank)[:MAX_CRITERIA]
    return copied


def before_you_apply_result(card: object) -> dict[str, object] | None:
    if not isinstance(card, Mapping):
        return None
    if not all(isinstance(card.get(key), str) for key in ("scheme_id", "scheme_name", "myscheme_url")):
        return None
    result: dict[str, object] = {
        "scheme_id": card["scheme_id"],
        "scheme_name": card["scheme_name"],
        "myscheme_url": _web_address(card["myscheme_url"]),
    }
    for group in ("cannot_apply", "cannot_combine", "deadlines"):
        quotes = card.get(group)
        if not isinstance(quotes, list) or len(quotes) > MAX_QUOTES or not all(
            isinstance(item, Mapping)
            and isinstance(item.get("quote"), str)
            and len(item["quote"]) <= MAX_QUOTE_CHARS
            and isinstance(item.get("section"), str)
            for item in quotes
        ):
            return None
        result[group] = [{"quote": item["quote"], "section": item["section"]} for item in quotes]
    for key, limit in (("documents", MAX_DOCUMENTS), ("incomplete", 4)):
        values = card.get(key)
        if not isinstance(values, list) or len(values) > limit or not all(isinstance(item, str) for item in values):
            return None
        result[key] = list(values)
    return result


def comparison_result(value: object) -> dict[str, object] | None:
    schemes = value.get("schemes") if isinstance(value, Mapping) else None
    if not isinstance(schemes, list) or not 2 <= len(schemes) <= MAX_COMPARED_SCHEMES:
        return None
    result = []
    for item in schemes:
        if not (
            isinstance(item, Mapping)
            and all(isinstance(item.get(key), str) for key in ("scheme_id", "scheme_name"))
            and item.get("level") in ("likely", "possible", "unknown", "unlikely")
            and all(item.get(key) is None or isinstance(item.get(key), str) for key in ("reason", "amount", "warning"))
        ):
            return None
        card = item.get("before_you_apply")
        result.append({
            **{key: item.get(key) for key in ("scheme_id", "scheme_name", "level", "reason", "amount", "warning")},
            "before_you_apply": before_you_apply_result(card),
            "myscheme_url": _web_address(item.get("myscheme_url")),
        })
    return {"schemes": result}


def application_result(result: Mapping[str, Any]) -> dict[str, object] | None:
    assistance = result.get("application_assistance")
    if not isinstance(assistance, Mapping):
        return None
    checklist = assistance.get("checklist")
    if not isinstance(checklist, Mapping):
        return None
    if checklist.get("submission_mode") != "guidance_only":
        return None
    items = checklist.get("items")
    if not isinstance(items, list) or len(items) > 50:
        return None
    if not isinstance(assistance.get("action_blocked"), bool):
        return None
    try:
        serialized = json.dumps(assistance, ensure_ascii=False, separators=(",", ":"))
        copied = json.loads(serialized)
    except (TypeError, ValueError):
        return None
    return copied if isinstance(copied, dict) else None
