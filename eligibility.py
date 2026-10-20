from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Literal, Mapping, Sequence

from api_contracts import SupportedLocale


FactKey = Literal[
    "age_years",
    "annual_household_income",
    "state",
    "is_student",
    "is_farmer",
    "is_woman",
    "has_disability",
    "disability_percentage",
]
CriterionStatus = Literal["met", "not_met", "unknown"]
AssessmentLevel = Literal["likely", "possible", "unknown", "unlikely"]
FactValue = bool | int | str | None


@dataclass(frozen=True)
class ProfileFact:
    key: FactKey
    value: FactValue
    source_run_id: str
    source_message_index: int
    status: Literal["user_asserted", "contradictory"] = "user_asserted"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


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


_INDIAN_STATES = (
    "Andaman and Nicobar Islands",
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chandigarh",
    "Chhattisgarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jammu and Kashmir",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Ladakh",
    "Lakshadweep",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Puducherry",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
)
_STATE_ALIASES = {
    "nct of delhi": "Delhi",
    "orissa": "Odisha",
    "दिल्ली": "Delhi",
    "उत्तर प्रदेश": "Uttar Pradesh",
    "उत्तराखंड": "Uttarakhand",
    "मध्य प्रदेश": "Madhya Pradesh",
    "महाराष्ट्र": "Maharashtra",
    "बिहार": "Bihar",
    "झारखंड": "Jharkhand",
    "छत्तीसगढ़": "Chhattisgarh",
    "राजस्थान": "Rajasthan",
    "हरियाणा": "Haryana",
    "हिमाचल प्रदेश": "Himachal Pradesh",
    "जम्मू और कश्मीर": "Jammu and Kashmir",
    "লাদাখ": "Ladakh",
    "পশ্চিমবঙ্গ": "West Bengal",
    "অসম": "Assam",
    "আসাম": "Assam",
    "தமிழ்நாடு": "Tamil Nadu",
    "കേരളം": "Kerala",
    "ಕರ್ನಾಟಕ": "Karnataka",
    "ఆంధ్ర ప్రదేశ్": "Andhra Pradesh",
    "తెలంగాణ": "Telangana",
    "ગુજરાત": "Gujarat",
    "ਪੰਜਾਬ": "Punjab",
    "ଓଡ଼ିଶା": "Odisha",
}
_YES_ANSWERS = frozenset(
    {
        "yes",
        "y",
        "true",
        "haan",
        "ha",
        "hya",
        "hyan",
        "हाँ",
        "হ্যাঁ",
        "ஆம்",
        "అవును",
        "हो",
        "હા",
        "അതെ",
        "ਹਾਂ",
        "ହଁ",
        "হয়",
    }
)
_NO_ANSWERS = frozenset(
    {
        "no",
        "n",
        "false",
        "nahi",
        "na",
        "नहीं",
        "না",
        "இல்லை",
        "కాదు",
        "नाही",
        "ના",
        "അല്ല",
        "ਨਹੀਂ",
        "ନା",
        "নহয়",
    }
)
_AUDIENCE_PATTERNS: Mapping[FactKey, tuple[re.Pattern[str], ...]] = {
    "is_student": (
        re.compile(r"\b(?:i am|i'm|applicant is)\s+(?:a\s+)?student\b", re.I),
        re.compile(r"\bmy occupation is\s+student\b", re.I),
        re.compile(r"\bami\s+(?:ekjon\s+)?(?:student|chhatro|chatro|chhatri)\b", re.I),
        re.compile(r"আমি\s+(?:একজন\s+)?(?:ছাত্র|ছাত্রী|শিক্ষার্থী)", re.I),
    ),
    "is_farmer": (
        re.compile(r"\b(?:i am|i'm|applicant is)\s+(?:a\s+)?farmer\b", re.I),
        re.compile(r"\bmy occupation is\s+farmer\b", re.I),
    ),
    "is_woman": (
        re.compile(r"\b(?:i am|i'm|applicant is)\s+(?:a\s+)?(?:woman|female)\b", re.I),
    ),
    "has_disability": (
        re.compile(r"\b(?:i am|i'm|applicant is)\s+(?:disabled|a person with (?:a )?disability)\b", re.I),
        re.compile(r"\bi have (?:a )?disability\b", re.I),
    ),
}
_NEGATIVE_AUDIENCE_PATTERNS: Mapping[FactKey, tuple[re.Pattern[str], ...]] = {
    "is_student": (
        re.compile(r"\bi am not (?:a )?student\b", re.I),
        re.compile(r"\bami\s+(?:ekjon\s+)?(?:student|chhatro|chatro|chhatri)\s+(?:noi|noy|na)\b", re.I),
        re.compile(r"আমি\s+(?:একজন\s+)?(?:ছাত্রী|ছাত্র|শিক্ষার্থী)\s+(?:নই|নয়|না)", re.I),
    ),
    "is_farmer": (re.compile(r"\bi am not (?:a )?farmer\b", re.I),),
    "is_woman": (re.compile(r"\bi am not (?:a )?(?:woman|female)\b", re.I),),
    "has_disability": (
        re.compile(r"\bi (?:do not|don't) have (?:a )?disability\b", re.I),
    ),
}

_QUESTION_TEMPLATES: Mapping[SupportedLocale, Mapping[str, str]] = {
    SupportedLocale.ENGLISH: {
        "age_years": "What is your age in completed years?",
        "annual_household_income": "What is your household's total annual income in rupees?",
        "state": "Which state or union territory do you live in?",
        "boolean": "Does this describe you: {label}?",
        "disability_percentage": "What is your certified disability percentage?",
    },
    SupportedLocale.HINDI: {
        "age_years": "आपकी आयु पूरे वर्षों में कितनी है?",
        "annual_household_income": "आपके परिवार की कुल वार्षिक आय रुपये में कितनी है?",
        "state": "आप किस राज्य या केंद्र शासित प्रदेश में रहते हैं?",
        "boolean": "क्या यह आपके बारे में सही है: {label}?",
        "disability_percentage": "आपकी प्रमाणित दिव्यांगता का प्रतिशत कितना है?",
    },
    SupportedLocale.BENGALI: {
        "age_years": "পূর্ণ বছরে আপনার বয়স কত?",
        "annual_household_income": "আপনার পরিবারের মোট বার্ষিক আয় কত টাকা?",
        "state": "আপনি কোন রাজ্য বা কেন্দ্রশাসিত অঞ্চলে থাকেন?",
        "boolean": "এই পরিচয়টি কি আপনার ক্ষেত্রে প্রযোজ্য: {label}?",
        "disability_percentage": "আপনার প্রত্যয়িত প্রতিবন্ধিতার হার কত শতাংশ?",
    },
    SupportedLocale.TAMIL: {
        "age_years": "நிறைவடைந்த ஆண்டுகளில் உங்கள் வயது என்ன?",
        "annual_household_income": "உங்கள் குடும்பத்தின் மொத்த ஆண்டு வருமானம் ரூபாயில் எவ்வளவு?",
        "state": "நீங்கள் எந்த மாநிலம் அல்லது யூனியன் பிரதேசத்தில் வசிக்கிறீர்கள்?",
        "boolean": "இந்த விவரம் உங்களுக்கு பொருந்துமா: {label}?",
        "disability_percentage": "உங்கள் சான்றளிக்கப்பட்ட மாற்றுத்திறன் சதவீதம் என்ன?",
    },
    SupportedLocale.TELUGU: {
        "age_years": "పూర్తయిన సంవత్సరాల్లో మీ వయస్సు ఎంత?",
        "annual_household_income": "మీ కుటుంబ మొత్తం వార్షిక ఆదాయం రూపాయల్లో ఎంత?",
        "state": "మీరు ఏ రాష్ట్రం లేదా కేంద్రపాలిత ప్రాంతంలో నివసిస్తున్నారు?",
        "boolean": "ఈ వివరణ మీకు వర్తిస్తుందా: {label}?",
        "disability_percentage": "మీ ధృవీకరించబడిన వైకల్య శాతం ఎంత?",
    },
    SupportedLocale.MARATHI: {
        "age_years": "पूर्ण झालेल्या वर्षांमध्ये तुमचे वय किती आहे?",
        "annual_household_income": "तुमच्या कुटुंबाचे एकूण वार्षिक उत्पन्न रुपयांत किती आहे?",
        "state": "तुम्ही कोणत्या राज्यात किंवा केंद्रशासित प्रदेशात राहता?",
        "boolean": "हे वर्णन तुम्हाला लागू होते का: {label}?",
        "disability_percentage": "तुमच्या प्रमाणित दिव्यांगत्वाची टक्केवारी किती आहे?",
    },
    SupportedLocale.GUJARATI: {
        "age_years": "પૂર્ણ વર્ષોમાં તમારી ઉંમર કેટલી છે?",
        "annual_household_income": "તમારા પરિવારની કુલ વાર્ષિક આવક રૂપિયામાં કેટલી છે?",
        "state": "તમે કયા રાજ્ય અથવા કેન્દ્રશાસિત પ્રદેશમાં રહો છો?",
        "boolean": "શું આ વર્ણન તમને લાગુ પડે છે: {label}?",
        "disability_percentage": "તમારી પ્રમાણિત દિવ્યાંગતાની ટકાવારી કેટલી છે?",
    },
    SupportedLocale.MALAYALAM: {
        "age_years": "പൂർത്തിയായ വർഷങ്ങളിൽ നിങ്ങളുടെ പ്രായം എത്രയാണ്?",
        "annual_household_income": "നിങ്ങളുടെ കുടുംബത്തിന്റെ ആകെ വാർഷിക വരുമാനം രൂപയിൽ എത്രയാണ്?",
        "state": "നിങ്ങൾ ഏത് സംസ്ഥാനത്തിലോ കേന്ദ്രഭരണ പ്രദേശത്തിലോ താമസിക്കുന്നു?",
        "boolean": "ഈ വിവരണം നിങ്ങൾക്ക് ബാധകമാണോ: {label}?",
        "disability_percentage": "നിങ്ങളുടെ സാക്ഷ്യപ്പെടുത്തിയ ഭിന്നശേഷി ശതമാനം എത്രയാണ്?",
    },
    SupportedLocale.PUNJABI: {
        "age_years": "ਪੂਰੇ ਸਾਲਾਂ ਵਿੱਚ ਤੁਹਾਡੀ ਉਮਰ ਕਿੰਨੀ ਹੈ?",
        "annual_household_income": "ਤੁਹਾਡੇ ਪਰਿਵਾਰ ਦੀ ਕੁੱਲ ਸਾਲਾਨਾ ਆਮਦਨ ਰੁਪਏ ਵਿੱਚ ਕਿੰਨੀ ਹੈ?",
        "state": "ਤੁਸੀਂ ਕਿਹੜੇ ਰਾਜ ਜਾਂ ਕੇਂਦਰ ਸ਼ਾਸਿਤ ਪ੍ਰਦੇਸ਼ ਵਿੱਚ ਰਹਿੰਦੇ ਹੋ?",
        "boolean": "ਕੀ ਇਹ ਵੇਰਵਾ ਤੁਹਾਡੇ ਉੱਤੇ ਲਾਗੂ ਹੁੰਦਾ ਹੈ: {label}?",
        "disability_percentage": "ਤੁਹਾਡੀ ਪ੍ਰਮਾਣਿਤ ਅਪੰਗਤਾ ਦੀ ਪ੍ਰਤੀਸ਼ਤਤਾ ਕਿੰਨੀ ਹੈ?",
    },
    SupportedLocale.ODIA: {
        "age_years": "ପୂର୍ଣ୍ଣ ବର୍ଷରେ ଆପଣଙ୍କ ବୟସ କେତେ?",
        "annual_household_income": "ଆପଣଙ୍କ ପରିବାରର ମୋଟ ବାର୍ଷିକ ଆୟ ଟଙ୍କାରେ କେତେ?",
        "state": "ଆପଣ କେଉଁ ରାଜ୍ୟ କିମ୍ବା କେନ୍ଦ୍ରଶାସିତ ଅଞ୍ଚଳରେ ରହନ୍ତି?",
        "boolean": "ଏହି ବର୍ଣ୍ଣନା ଆପଣଙ୍କ ପାଇଁ ପ୍ରଯୁଜ୍ୟ କି: {label}?",
        "disability_percentage": "ଆପଣଙ୍କ ପ୍ରମାଣିତ ଦିବ୍ୟାଙ୍ଗତା ପ୍ରତିଶତ କେତେ?",
    },
    SupportedLocale.ASSAMESE: {
        "age_years": "পূৰ্ণ বছৰত আপোনাৰ বয়স কিমান?",
        "annual_household_income": "আপোনাৰ পৰিয়ালৰ মুঠ বাৰ্ষিক আয় টকাত কিমান?",
        "state": "আপুনি কোন ৰাজ্য বা কেন্দ্ৰীয়শাসিত অঞ্চলত থাকে?",
        "boolean": "এই বৰ্ণনাটো আপোনাৰ ক্ষেত্ৰত প্ৰযোজ্য নেকি: {label}?",
        "disability_percentage": "আপোনাৰ প্ৰমাণিত প্ৰতিবন্ধিতাৰ শতাংশ কিমান?",
    },
}

_AUDIENCE_LABELS: Mapping[FactKey, str] = {
    "is_student": "student",
    "is_farmer": "farmer",
    "is_woman": "woman",
    "has_disability": "person with a disability",
    "age_years": "age",
    "annual_household_income": "annual household income",
    "state": "state of residence",
    "disability_percentage": "certified disability percentage",
}


def _number(value: str) -> float:
    ascii_value = "".join(
        str(unicodedata.digit(character))
        if unicodedata.category(character) == "Nd"
        else character
        for character in value
    )
    return float(ascii_value.replace(",", ""))


def _rupee_amount(value: str) -> int | None:
    match = re.search(
        r"(?:₹|rs\.?|inr)?\s*(\d[\d,.]*)\s*(crores?|lakhs?|lacs?|thousands?|k)?",
        value,
        re.I,
    )
    if not match:
        return None
    amount = _number(match.group(1))
    unit = (match.group(2) or "").casefold()
    multiplier = 1
    if unit.startswith("crore"):
        multiplier = 10_000_000
    elif unit.startswith(("lakh", "lac")):
        multiplier = 100_000
    elif unit.startswith("thousand") or unit == "k":
        multiplier = 1_000
    converted = round(amount * multiplier)
    return converted if 0 <= converted <= 10_000_000_000 else None


def _find_state(value: str, *, direct_answer: bool) -> str | None:
    normalized = value.casefold().strip(" .")
    for alias, canonical in _STATE_ALIASES.items():
        if alias in normalized:
            return canonical
    for state in sorted(_INDIAN_STATES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(state.casefold())}\b", normalized):
            if direct_answer or re.search(
                rf"\b(?:live|living|resident|reside|from)\b.{{0,24}}\b{re.escape(state.casefold())}\b",
                normalized,
            ):
                return state
    return None


def _deserialize_facts(
    facts: Sequence[Mapping[str, object]],
) -> dict[FactKey, ProfileFact]:
    restored: dict[FactKey, ProfileFact] = {}
    valid_keys = set(FactKey.__args__)
    for item in facts:
        key = item.get("key")
        if key not in valid_keys:
            continue
        status = item.get("status")
        restored[key] = ProfileFact(
            key=key,  # type: ignore[arg-type]
            value=item.get("value")
            if isinstance(item.get("value"), (bool, int, str))
            else None,
            source_run_id=str(item.get("source_run_id", "unknown")),
            source_message_index=int(item.get("source_message_index", -1)),
            status=(
                "contradictory" if status == "contradictory" else "user_asserted"
            ),
        )
    return restored


def extract_profile_facts(
    messages: Sequence[str],
    *,
    run_id: str,
    existing_facts: Sequence[Mapping[str, object]] = (),
    pending_fact: FactKey | None = None,
) -> tuple[ProfileFact, ...]:
    """Extract only explicit user assertions; conflicts remain unresolved."""

    facts = _deserialize_facts(existing_facts)

    def record(
        key: FactKey,
        value: bool | int | str,
        message_index: int,
        *,
        direct: bool = False,
    ) -> None:
        current = facts.get(key)
        if current is not None and current.value != value and not direct:
            facts[key] = ProfileFact(
                key=key,
                value=None,
                source_run_id=run_id,
                source_message_index=message_index,
                status="contradictory",
            )
            return
        facts[key] = ProfileFact(
            key=key,
            value=value,
            source_run_id=run_id,
            source_message_index=message_index,
        )

    for message_index, message in enumerate(messages):
        normalized = " ".join(message.split()).strip()
        lowered = normalized.casefold().strip(" .?!")
        direct = pending_fact is not None and message_index == len(messages) - 1

        age_match = re.search(
            r"\b(?:i am|i'm|my age is|age|amar boyosh|amar boyos|আমার বয়স|আমার বয়স)\s*(\d{1,3})(?:\s*years?(?:\s*old)?)?\b",
            normalized,
            re.I,
        )
        if direct and pending_fact == "age_years" and age_match is None:
            age_match = re.fullmatch(r"\s*(\d{1,3})(?:\s*years?)?\s*", normalized, re.I)
        if age_match:
            age = int(age_match.group(1))
            if 0 <= age <= 120:
                record("age_years", age, message_index, direct=direct)

        income_context = re.search(
            r"\b(?:annual|yearly|family|household|parents?|guardians?)\b.{0,40}\bincome\b|\bincome\b.{0,40}\b(?:annual|yearly|family|household)\b",
            normalized,
            re.I,
        )
        if income_context:
            amount = _rupee_amount(normalized[income_context.start() :])
            if amount is not None:
                record(
                    "annual_household_income",
                    amount,
                    message_index,
                    direct=direct,
                )
        elif direct and pending_fact == "annual_household_income":
            amount = _rupee_amount(normalized)
            if amount is not None:
                record("annual_household_income", amount, message_index, direct=True)

        state = _find_state(
            normalized,
            direct_answer=direct and pending_fact == "state",
        )
        if state:
            record("state", state, message_index, direct=direct)

        percentage_match = re.search(
            r"(?:disability|disabled).{0,24}?(\d{1,3})\s*%|"
            r"(\d{1,3})\s*%.{0,24}?(?:disability|disabled)",
            normalized,
            re.I,
        )
        if direct and pending_fact == "disability_percentage" and not percentage_match:
            percentage_match = re.fullmatch(r"\s*(\d{1,3})\s*%?\s*", normalized)
        if percentage_match:
            percentage = int(percentage_match.group(1) or percentage_match.group(2))
            if 0 <= percentage <= 100:
                record("disability_percentage", percentage, message_index, direct=direct)
                record("has_disability", percentage > 0, message_index, direct=direct)

        for key, patterns in _AUDIENCE_PATTERNS.items():
            negative_patterns = _NEGATIVE_AUDIENCE_PATTERNS.get(key, ())
            if any(pattern.search(normalized) for pattern in negative_patterns):
                record(key, False, message_index, direct=direct)
            elif any(pattern.search(normalized) for pattern in patterns):
                record(key, True, message_index, direct=direct)

        if direct and pending_fact in _AUDIENCE_PATTERNS:
            if lowered in _YES_ANSWERS:
                record(pending_fact, True, message_index, direct=True)
            elif lowered in _NO_ANSWERS:
                record(pending_fact, False, message_index, direct=True)

    return tuple(facts[key] for key in sorted(facts))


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


def _question(
    locale: SupportedLocale,
    fact_key: FactKey,
) -> str:
    templates = _QUESTION_TEMPLATES[locale]
    if fact_key in {
        "is_student",
        "is_farmer",
        "is_woman",
        "has_disability",
    }:
        return templates["boolean"].format(label=_AUDIENCE_LABELS[fact_key])
    return templates[fact_key]


def profile_question(locale: SupportedLocale, fact_key: FactKey) -> str:
    """Return the localized, single-question prompt for one explicit fact."""

    return _question(locale, fact_key)


def assess_eligibility(
    evidence: Sequence[Mapping[str, object]],
    facts: Sequence[ProfileFact],
    *,
    locale: SupportedLocale,
) -> EligibilityAssessment:
    """Conservatively normalize supported criteria and preserve all uncertainty."""

    if not evidence:
        return EligibilityAssessment(
            scheme_id=None,
            scheme_name=None,
            level="unknown",
            disclaimer="This is guidance only, not an official eligibility decision.",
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

    selected_evidence = [
        item
        for item in evidence
        if str(item.get("scheme_id", "")) == selected_scheme_id
        and item.get("section") == "eligibility"
    ]
    for source in selected_evidence:
        text = source.get("supporting_text")
        if not isinstance(text, str):
            continue
        for clause in _clauses(text):
            recognized = False
            lowered = clause.casefold()

            between = re.search(
                r"\b(?:age(?:d| limit)?|applicant.{0,24}?age).{0,30}?between\s+(\d{1,3})\s+(?:and|to|-)\s*(\d{1,3})\s*years?",
                clause,
                re.I,
            )
            if between:
                minimum, maximum = int(between.group(1)), int(between.group(2))
                add("age_years", "gte", minimum, clause, source, 90, f"Age must be at least {minimum}.")
                add("age_years", "lte", maximum, clause, source, 90, f"Age must be at most {maximum}.")
                recognized = True
            else:
                minimum_age = re.search(
                    r"\b(?:age.{0,28}?(?:at least|minimum)|not be less than)\s*(\d{1,3})\s*(?:years?)?",
                    clause,
                    re.I,
                )
                maximum_age = re.search(
                    r"\b(?:age.{0,28}?(?:not exceed|not be greater than|maximum|up to)|"
                    r"(\d{1,3})\s*years?\s+or\s+(?:less|lesser))",
                    clause,
                    re.I,
                )
                if minimum_age:
                    minimum = int(minimum_age.group(1))
                    add("age_years", "gte", minimum, clause, source, 90, f"Age must be at least {minimum}.")
                    recognized = True
                if maximum_age:
                    maximum_text = maximum_age.group(1) or maximum_age.group(2)
                    if maximum_text:
                        maximum = int(maximum_text)
                        add("age_years", "lte", maximum, clause, source, 90, f"Age must be at most {maximum}.")
                        recognized = True

            income_operator = re.search(
                r"\b(?:income|earnings).{0,100}?(?:must not exceed|should not exceed|"
                r"not exceed|less than|below|within|up\s*to|upto).{0,30}",
                clause,
                re.I,
            )
            if income_operator and not re.search(r"per\s+month", clause, re.I):
                amount = _rupee_amount(clause[income_operator.start() :])
                annual_context = re.search(
                    r"annual|per\s+annum|per\s+year|yearly",
                    clause,
                    re.I,
                )
                if amount is not None and annual_context:
                    add(
                        "annual_household_income",
                        "lte",
                        amount,
                        clause,
                        source,
                        80,
                        f"Annual household income must be at most ₹{amount:,}.",
                    )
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
                    f"Certified disability must be at least {percentage}%.",
                )
                recognized = True

            audience_rules: tuple[tuple[FactKey, re.Pattern[str], str], ...] = (
                ("is_student", re.compile(r"\bapplicant\s+(?:must|should)\s+be\s+(?:a\s+)?student\b", re.I), "Applicant must be a student."),
                ("is_farmer", re.compile(r"\bapplicant\s+(?:must|should)\s+be\s+(?:a\s+)?farmer\b", re.I), "Applicant must be a farmer."),
                ("is_woman", re.compile(r"\bapplicant\s+(?:must|should)\s+be\s+(?:a\s+)?woman\b", re.I), "Applicant must be a woman."),
                ("has_disability", re.compile(r"\bapplicant\s+(?:must|should)\s+be\s+disabled\b", re.I), "Applicant must have a disability."),
            )
            for fact_key, pattern, explanation in audience_rules:
                if pattern.search(clause):
                    add(fact_key, "eq", True, clause, source, 70, explanation)
                    recognized = True

            if not recognized and len(lowered) >= 15 and lowered not in {
                "eligibility",
                "eligibility criteria",
                "the following criteria must be fulfilled:",
            }:
                add(
                    None,
                    "manual_review",
                    None,
                    clause,
                    source,
                    0,
                    "This official condition is not safely machine-normalized.",
                )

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
            "Official source verification is still required.",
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
                f"Applicant must live in one of: {', '.join(states)}.",
            )
            break

    statuses = [criterion.status for criterion in criteria]
    if "not_met" in statuses:
        level: AssessmentLevel = "unlikely"
    elif statuses and all(status == "met" for status in statuses):
        level = "likely"
    elif "unknown" in statuses and any(
        criterion.status == "met" and criterion.fact_key != "state"
        for criterion in criteria
    ):
        level = "possible"
    else:
        level = "unknown"

    missing = sorted(
        (
            criterion
            for criterion in criteria
            if criterion.status == "unknown" and criterion.fact_key is not None
        ),
        key=lambda item: (-item.priority, item.criterion_id),
    )
    missing_fact = missing[0].fact_key if missing else None
    missing_expected = missing[0].expected if missing else None
    next_question = profile_question(locale, missing_fact) if missing_fact else None

    return EligibilityAssessment(
        scheme_id=selected_scheme_id,
        scheme_name=selected_scheme_name,
        level=level,
        disclaimer="This is guidance only, not an official eligibility decision.",
        criteria=tuple(criteria),
        missing_fact=missing_fact,
        missing_expected=missing_expected,
        next_question=next_question,
    )
