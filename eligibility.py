from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, replace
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
    "new delhi": "Delhi",
    "orissa": "Odisha",
    "odissa": "Odisha",
    "pondicherry": "Puducherry",
    "bengal": "West Bengal",
    "jammu": "Jammu and Kashmir",
    "kashmir": "Jammu and Kashmir",
    "uttaranchal": "Uttarakhand",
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
    "जम्मू": "Jammu and Kashmir",
    "कश्मीर": "Jammu and Kashmir",
    "लद्दाख": "Ladakh",
    "पश्चिम बंगाल": "West Bengal",
    "बंगाल": "West Bengal",
    "असम": "Assam",
    "ओडिशा": "Odisha",
    "उड़ीसा": "Odisha",
    "तमिलनाडु": "Tamil Nadu",
    "तमिल नाडु": "Tamil Nadu",
    "केरल": "Kerala",
    "कर्नाटक": "Karnataka",
    "आंध्र प्रदेश": "Andhra Pradesh",
    "तेलंगाना": "Telangana",
    "गुजरात": "Gujarat",
    "पंजाब": "Punjab",
    "गोवा": "Goa",
    "सिक्किम": "Sikkim",
    "त्रिपुरा": "Tripura",
    "मणिपुर": "Manipur",
    "मेघालय": "Meghalaya",
    "मिजोरम": "Mizoram",
    "मिज़ोरम": "Mizoram",
    "नागालैंड": "Nagaland",
    "अरुणाचल प्रदेश": "Arunachal Pradesh",
    "चंडीगढ़": "Chandigarh",
    "पुडुचेरी": "Puducherry",
    "लक्षद्वीप": "Lakshadweep",
    "अंडमान": "Andaman and Nicobar Islands",
    "गोंय": "Goa",
    "लाडाख": "Ladakh",
    "মহারাষ্ট্র": "Maharashtra",
    "বিহার": "Bihar",
    "ত্রিপুরা": "Tripura",
    "ঝাড়খণ্ড": "Jharkhand",
    "দিল্লি": "Delhi",
    "উত্তর প্রদেশ": "Uttar Pradesh",
    "ওড়িশা": "Odisha",
    "মেঘালয়": "Meghalaya",
    "মণিপুর": "Manipur",
    "লাদাখ": "Ladakh",
    "পশ্চিমবঙ্গ": "West Bengal",
    "পশ্চিম বঙ্গ": "West Bengal",
    "অসম": "Assam",
    "আসাম": "Assam",
    "தமிழ்நாடு": "Tamil Nadu",
    "புதுச்சேரி": "Puducherry",
    "கேரளா": "Kerala",
    "கர்நாடகா": "Karnataka",
    "ஆந்திரா": "Andhra Pradesh",
    "தெலங்கானா": "Telangana",
    "கேரளம்": "Kerala",
    "കേരളം": "Kerala",
    "കേരള": "Kerala",
    "തമിഴ്നാട്": "Tamil Nadu",
    "കർണാടക": "Karnataka",
    "ಕರ್ನಾಟಕ": "Karnataka",
    "ఆంధ్ర ప్రదేశ్": "Andhra Pradesh",
    "ఆంధ్రప్రదేశ్": "Andhra Pradesh",
    "తెలంగాణ": "Telangana",
    "తమిళనాడు": "Tamil Nadu",
    "కర్ణాటక": "Karnataka",
    "ગુજરાત": "Gujarat",
    "મહારાષ્ટ્ર": "Maharashtra",
    "રાજસ્થાન": "Rajasthan",
    "ਪੰਜਾਬ": "Punjab",
    "ਹਰਿਆਣਾ": "Haryana",
    "ਚੰਡੀਗੜ੍ਹ": "Chandigarh",
    "ਦਿੱਲੀ": "Delhi",
    "ଓଡ଼ିଶା": "Odisha",
    "ଓଡିଶା": "Odisha",
    "केरळ": "Kerala",
    "गोव्या": "Goa",
    "কেরল": "Kerala",
    "কেরালা": "Kerala",
    "பீகார்": "Bihar",
    "தமிழ்நாட்ட": "Tamil Nadu",
    "బీహార్": "Bihar",
    "કેરળ": "Kerala",
    "બિહાર": "Bihar",
    "കേരളത്ത": "Kerala",
    "തമിഴ്നാട്ട": "Tamil Nadu",
    "ബീഹാർ": "Bihar",
    "ബീഹാറ": "Bihar",
    "ਕੇਰਲ": "Kerala",
    "ਬਿਹਾਰ": "Bihar",
    "କେରଳ": "Kerala",
    "ବିହାର": "Bihar",
}
# Abbreviations are too short to trust inside a sentence, so they only count as
# a direct reply to the state question.
_STATE_ABBREVIATIONS = {
    "ap": "Andhra Pradesh",
    "dl": "Delhi",
    "hp": "Himachal Pradesh",
    "jk": "Jammu and Kashmir",
    "j&k": "Jammu and Kashmir",
    "mh": "Maharashtra",
    "mp": "Madhya Pradesh",
    "tn": "Tamil Nadu",
    "ts": "Telangana",
    "up": "Uttar Pradesh",
    "uk": "Uttarakhand",
    "wb": "West Bengal",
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
_ADJECTIVES = r"(?:(?!(?:not|no|former|ex|retired|future|aspiring|past)\b)[a-z]+\s+){0,2}?"
_ENGLISH_SELF = r"\b(?:i am|i'm|applicant is)\s+"
_AGE_ADJECTIVE = r"(?:\d{1,3}[\s-]*(?:years?|yrs?)[\s-]*old\s+)?"
_NOUN_END = r"\b(?![-'’])(?!\s+(?:loan|union|teacher|welfare|counsell?or)\b)"
_ENGLISH_NOUNS: Mapping[FactKey, str] = {
    "is_student": r"student",
    "is_farmer": r"farmer",
    "is_woman": r"(?:woman|female|widow)",
}
_AUDIENCE_PATTERNS: dict[FactKey, list[re.Pattern[str]]] = {
    key: [re.compile(rf"{_ENGLISH_SELF}(?:an?\s+{_AGE_ADJECTIVE}{_ADJECTIVES})?{noun}{_NOUN_END}", re.I)]
    for key, noun in _ENGLISH_NOUNS.items()
}
_NEGATIVE_AUDIENCE_PATTERNS: dict[FactKey, list[re.Pattern[str]]] = {
    key: [re.compile(rf"\b(?:i am not|i'm not|applicant is not)\s+(?:an?\s+{_ADJECTIVES})?{noun}{_NOUN_END}", re.I)]
    for key, noun in _ENGLISH_NOUNS.items()
}
_CLASS = r"(?:class|std\.?|standard|grade)\s*(?:\d{1,2}|[ivx]+)\b"
_AUDIENCE_PATTERNS["is_student"] += [
    re.compile(
        rf"{_ENGLISH_SELF}(?:\d{{1,3}}\s*(?:years?|yrs?)(?:\s+old)?\s*(?:,|and)\s*)?(?:currently\s+)?"
        rf"(?:(?:studying\s+)?in\s+{_CLASS}|studying\s+in\s+(?:a\s+)?(?:school|college|university)\b|"
        rf"(?:an?\s+)?{_CLASS}\s+student\b)",
        re.I,
    ),
    re.compile(rf"\bi\s+study\s+in\s+{_CLASS}", re.I),
    # "10 pass student": the number is a class, and the speaker says they are a student.
    re.compile(rf"{_ENGLISH_SELF}(?:an?\s+)?\d{{1,2}}(?:th)?\s+pass\s+student{_NOUN_END}", re.I),
    re.compile(r"\bmy occupation is\s+student\b", re.I),
    re.compile(r"\bami\s+(?:ekjon\s+)?(?:student|chhatro|chatro|chhatri)\b", re.I),
]
_NEGATIVE_AUDIENCE_PATTERNS["is_student"].append(
    re.compile(r"\bami\s+(?:ekjon\s+)?(?:student|chhatro|chatro|chhatri)\s+(?:noi|noy|na)\b", re.I)
)
_AUDIENCE_PATTERNS["is_farmer"].append(re.compile(r"\bmy occupation is\s+farmer\b", re.I))
_AUDIENCE_PATTERNS["has_disability"] = [
    re.compile(r"\b(?:i am|i'm|applicant is)\s+(?:disabled|a person with (?:a )?disability)\b", re.I),
    re.compile(r"\bi have (?:a )?disability\b", re.I),
]
_NEGATIVE_AUDIENCE_PATTERNS["has_disability"] = [
    re.compile(r"\b(?:i am not|i'm not)\s+(?:disabled|a person with (?:a )?disability)\b", re.I),
    re.compile(r"\bi (?:do not|don't) have (?:a |any )?disability\b", re.I),
]

# Combining marks make \b unreliable in Indic scripts, so tokens end at space or punctuation.
_TOKEN_START = r"""(?<![^\s.,!?।;:"'(])"""
_TOKEN_END = r"""(?![^\s.,!?।;:"')])"""


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\u200c", "")


# pronoun, article, adjectives, student, farmer, woman, disability, copula, negation
_INDIC_SELF = (
    ("मैं", "एक", "गरीब|छोटा|छोटी|सीमांत|कॉलेज", "छात्र|छात्रा|विद्यार्थी", "किसान|कृषक",
     "महिला|औरत|विधवा", "दिव्यांग|विकलांग", "हूँ|हूं|हू", "नहीं"),
    ("আমি", "একজন", "গরিব|গরীব|ছোট|কলেজ", "ছাত্র|ছাত্রী|শিক্ষার্থী", "কৃষক|চাষী|চাষি",
     "মহিলা|নারী|বিধবা", "প্রতিবন্ধী", "", "নই|নয়|না"),
    ("நான்", "ஒரு", "ஏழை|சிறு|கல்லூரி", "மாணவன்|மாணவி|மாணவர்", "விவசாயி",
     "பெண்|விதவை", "மாற்றுத்திறனாளி", "ஆவேன்", "இல்லை|அல்ல"),
    ("నేను", "ఒక", "పేద|చిన్న|కళాశాల", "విద్యార్థిని|విద్యార్థి", "రైతు",
     "మహిళ|స్త్రీ|వితంతువు", "దివ్యాంగుడి|దివ్యాంగుడు|దివ్యాంగురాలు|వికలాంగుడు|వికలాంగురాలు",
     "ను|ని", "కాదు|కాను"),
    ("मी", "एक", "गरीब|लहान", "विद्यार्थी|विद्यार्थिनी", "शेतकरी",
     "महिला|स्त्री|विधवा", "दिव्यांग|अपंग", "आहे", "नाही"),
    ("હું", "એક", "ગરીબ|નાનો", "વિદ્યાર્થી|વિદ્યાર્થિની", "ખેડૂત",
     "મહિલા|સ્ત્રી|વિધવા", "દિવ્યાંગ|અપંગ", "છું", "નથી"),
    ("ഞാൻ", "ഒരു", "പാവപ്പെട്ട|ചെറുകിട", "വിദ്യാർത്ഥിനി|വിദ്യാർത്ഥി|വിദ്യാർഥി", "കർഷകൻ|കർഷക",
     "സ്ത്രീ|വനിത|വിധവ", "ഭിന്നശേഷിക്കാരൻ|ഭിന്നശേഷിക്കാരി|വികലാംഗൻ",
     "നാണ്|യാണ്|ാണ്|ആണ്", "നല്ല|യല്ല|അല്ല"),
    ("ਮੈਂ", "ਇੱਕ|ਇਕ", "ਗਰੀਬ|ਛੋਟਾ", "ਵਿਦਿਆਰਥੀ|ਵਿਦਿਆਰਥਣ", "ਕਿਸਾਨ",
     "ਔਰਤ|ਮਹਿਲਾ|ਵਿਧਵਾ", "ਅਪੰਗ|ਦਿਵਿਆਂਗ", "ਹਾਂ", "ਨਹੀਂ"),
    ("ମୁଁ", "ଜଣେ|ଏକ", "ଗରିବ|ଛୋଟ", "ଛାତ୍ର|ଛାତ୍ରୀ", "କୃଷକ|ଚାଷୀ",
     "ମହିଳା|ବିଧବା", "ଦିବ୍ୟାଙ୍ଗ|ଭିନ୍ନକ୍ଷମ", "ଅଟେ", "ନୁହେଁ"),
    ("মই", "এজন|এগৰাকী", "দুখীয়া|সৰু", "ছাত্ৰ|ছাত্ৰী", "কৃষক|খেতিয়ক",
     "মহিলা|বিধবা", "প্ৰতিবন্ধী|দিব্যাংগ", "হওঁ", "নহয়"),
)
for _pronoun, _article, _adjective, *_nouns, _copula, _negation in _INDIC_SELF:
    _lead = rf"{_TOKEN_START}{_pronoun}\s+(?:(?:{_article})\s+)?(?:(?:{_adjective})\s+){{0,2}}"
    _ending = rf"{_TOKEN_END}(?=\s*(?:[.,!।;]|$))"
    if _copula:
        _ending = rf"(?:\s*(?:{_copula}){_TOKEN_END}|{_ending})"
    for _key, _noun in zip(("is_student", "is_farmer", "is_woman", "has_disability"), _nouns):
        _AUDIENCE_PATTERNS[_key].append(re.compile(_nfc(rf"{_lead}(?:{_noun}){_ending}")))
        _suffix = rf"(?:\s*(?:{_copula}))?" if _copula else ""
        _NEGATIVE_AUDIENCE_PATTERNS[_key].append(re.compile(_nfc(
            rf"{_lead}(?:{_noun}){_suffix}\s*(?:{_negation}){_TOKEN_END}|"
            rf"{_TOKEN_START}{_pronoun}\s+(?:{_negation})\s+(?:(?:{_article})\s+)?(?:{_noun}){_TOKEN_END}"
        )))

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

_AUDIENCE_LABELS: Mapping[SupportedLocale, Mapping[str, str]] = {
    SupportedLocale.ENGLISH: {
        "is_student": "student",
        "is_farmer": "farmer",
        "is_woman": "woman",
        "has_disability": "person with a disability",
    },
    SupportedLocale.HINDI: {
        "is_student": "छात्र",
        "is_farmer": "किसान",
        "is_woman": "महिला",
        "has_disability": "दिव्यांग व्यक्ति",
    },
    SupportedLocale.BENGALI: {
        "is_student": "ছাত্র বা ছাত্রী",
        "is_farmer": "কৃষক",
        "is_woman": "মহিলা",
        "has_disability": "প্রতিবন্ধী ব্যক্তি",
    },
    SupportedLocale.TAMIL: {
        "is_student": "மாணவர்",
        "is_farmer": "விவசாயி",
        "is_woman": "பெண்",
        "has_disability": "மாற்றுத்திறனாளி",
    },
    SupportedLocale.TELUGU: {
        "is_student": "విద్యార్థి",
        "is_farmer": "రైతు",
        "is_woman": "మహిళ",
        "has_disability": "దివ్యాంగులు",
    },
    SupportedLocale.MARATHI: {
        "is_student": "विद्यार्थी",
        "is_farmer": "शेतकरी",
        "is_woman": "महिला",
        "has_disability": "दिव्यांग व्यक्ती",
    },
    SupportedLocale.GUJARATI: {
        "is_student": "વિદ્યાર્થી",
        "is_farmer": "ખેડૂત",
        "is_woman": "મહિલા",
        "has_disability": "દિવ્યાંગ વ્યક્તિ",
    },
    SupportedLocale.MALAYALAM: {
        "is_student": "വിദ്യാർത്ഥി",
        "is_farmer": "കർഷകൻ",
        "is_woman": "സ്ത്രീ",
        "has_disability": "ഭിന്നശേഷിക്കാർ",
    },
    SupportedLocale.PUNJABI: {
        "is_student": "ਵਿਦਿਆਰਥੀ",
        "is_farmer": "ਕਿਸਾਨ",
        "is_woman": "ਔਰਤ",
        "has_disability": "ਦਿਵਿਆਂਗ ਵਿਅਕਤੀ",
    },
    SupportedLocale.ODIA: {
        "is_student": "ଛାତ୍ର",
        "is_farmer": "କୃଷକ",
        "is_woman": "ମହିଳା",
        "has_disability": "ଦିବ୍ୟାଙ୍ଗ ବ୍ୟକ୍ତି",
    },
    SupportedLocale.ASSAMESE: {
        "is_student": "ছাত্ৰ বা ছাত্ৰী",
        "is_farmer": "কৃষক",
        "is_woman": "মহিলা",
        "has_disability": "দিব্যাংগ ব্যক্তি",
    },
}

_ASSESSMENT_TEXT: Mapping[SupportedLocale, Mapping[str, str]] = {
    SupportedLocale.ENGLISH: {
        "disclaimer": "This is guidance only, not an official eligibility decision.",
        "age_min": "Age must be at least {n}.",
        "age_max": "Age must be at most {n}.",
        "income_max": "Annual household income must be at most ₹{n:,}.",
        "disability_min": "Certified disability must be at least {n}%.",
        "is_student": "Applicant must be a student.",
        "is_farmer": "Applicant must be a farmer.",
        "is_woman": "Applicant must be a woman.",
        "has_disability": "Applicant must have a disability.",
        "manual_review": "This condition needs a person to check it.",
        "exclusion": "Check that this exclusion does not apply to you.",
        "source_verification": "Official source verification is still required.",
        "state": "Applicant must live in one of: {states}.",
    },
    SupportedLocale.HINDI: {
        "disclaimer": "यह केवल मार्गदर्शन है, पात्रता का आधिकारिक निर्णय नहीं।",
        "age_min": "आयु कम से कम {n} वर्ष होनी चाहिए।",
        "age_max": "आयु अधिकतम {n} वर्ष होनी चाहिए।",
        "income_max": "परिवार की वार्षिक आय अधिकतम ₹{n:,} होनी चाहिए।",
        "disability_min": "प्रमाणित दिव्यांगता कम से कम {n}% होनी चाहिए।",
        "is_student": "आवेदक छात्र होना चाहिए।",
        "is_farmer": "आवेदक किसान होना चाहिए।",
        "is_woman": "आवेदक महिला होनी चाहिए।",
        "has_disability": "आवेदक दिव्यांग होना चाहिए।",
        "manual_review": "इस शर्त की जाँच किसी व्यक्ति से करानी होगी।",
        "exclusion": "जाँच लें कि यह अपवर्जन शर्त आप पर लागू नहीं होती।",
        "source_verification": "आधिकारिक स्रोत की पुष्टि अभी बाकी है।",
        "state": "आवेदक इनमें से किसी राज्य में रहता हो: {states}।",
    },
    SupportedLocale.BENGALI: {
        "disclaimer": "এটি শুধু নির্দেশনা, যোগ্যতার সরকারি সিদ্ধান্ত নয়।",
        "age_min": "বয়স কমপক্ষে {n} বছর হতে হবে।",
        "age_max": "বয়স সর্বোচ্চ {n} বছর হতে হবে।",
        "income_max": "পরিবারের বার্ষিক আয় সর্বোচ্চ ₹{n:,} হতে হবে।",
        "disability_min": "প্রত্যয়িত প্রতিবন্ধিতা কমপক্ষে {n}% হতে হবে।",
        "is_student": "আবেদনকারীকে ছাত্র বা ছাত্রী হতে হবে।",
        "is_farmer": "আবেদনকারীকে কৃষক হতে হবে।",
        "is_woman": "আবেদনকারীকে মহিলা হতে হবে।",
        "has_disability": "আবেদনকারীর প্রতিবন্ধিতা থাকতে হবে।",
        "manual_review": "এই শর্তটি একজন ব্যক্তিকে দিয়ে যাচাই করাতে হবে।",
        "exclusion": "দেখে নিন এই বর্জন শর্তটি আপনার ক্ষেত্রে প্রযোজ্য নয়।",
        "source_verification": "সরকারি উৎস যাচাই এখনও বাকি।",
        "state": "আবেদনকারীকে এর কোনো একটিতে থাকতে হবে: {states}।",
    },
    SupportedLocale.TAMIL: {
        "disclaimer": "இது வழிகாட்டுதல் மட்டுமே, அதிகாரப்பூர்வ தகுதி முடிவு அல்ல.",
        "age_min": "வயது குறைந்தது {n} ஆக இருக்க வேண்டும்.",
        "age_max": "வயது அதிகபட்சம் {n} ஆக இருக்க வேண்டும்.",
        "income_max": "குடும்ப ஆண்டு வருமானம் அதிகபட்சம் ₹{n:,} ஆக இருக்க வேண்டும்.",
        "disability_min": "சான்றளிக்கப்பட்ட மாற்றுத்திறன் குறைந்தது {n}% இருக்க வேண்டும்.",
        "is_student": "விண்ணப்பதாரர் மாணவராக இருக்க வேண்டும்.",
        "is_farmer": "விண்ணப்பதாரர் விவசாயியாக இருக்க வேண்டும்.",
        "is_woman": "விண்ணப்பதாரர் பெண்ணாக இருக்க வேண்டும்.",
        "has_disability": "விண்ணப்பதாரர் மாற்றுத்திறனாளியாக இருக்க வேண்டும்.",
        "manual_review": "இந்த நிபந்தனையை ஒருவர் சரிபார்க்க வேண்டும்.",
        "exclusion": "இந்த விலக்கு விதி உங்களுக்குப் பொருந்தாது என்பதைச் சரிபார்க்கவும்.",
        "source_verification": "அதிகாரப்பூர்வ மூலத்தின் சரிபார்ப்பு இன்னும் தேவை.",
        "state": "விண்ணப்பதாரர் இவற்றில் ஒன்றில் வசிக்க வேண்டும்: {states}.",
    },
    SupportedLocale.TELUGU: {
        "disclaimer": "ఇది మార్గదర్శకం మాత్రమే, అధికారిక అర్హత నిర్ణయం కాదు.",
        "age_min": "వయస్సు కనీసం {n} ఉండాలి.",
        "age_max": "వయస్సు గరిష్ఠంగా {n} ఉండాలి.",
        "income_max": "కుటుంబ వార్షిక ఆదాయం గరిష్ఠంగా ₹{n:,} ఉండాలి.",
        "disability_min": "ధృవీకరించిన వైకల్యం కనీసం {n}% ఉండాలి.",
        "is_student": "దరఖాస్తుదారు విద్యార్థి అయి ఉండాలి.",
        "is_farmer": "దరఖాస్తుదారు రైతు అయి ఉండాలి.",
        "is_woman": "దరఖాస్తుదారు మహిళ అయి ఉండాలి.",
        "has_disability": "దరఖాస్తుదారుకు వైకల్యం ఉండాలి.",
        "manual_review": "ఈ షరతును ఒక వ్యక్తి పరిశీలించాలి.",
        "exclusion": "ఈ మినహాయింపు మీకు వర్తించదని నిర్ధారించుకోండి.",
        "source_verification": "అధికారిక మూల ధృవీకరణ ఇంకా అవసరం.",
        "state": "దరఖాస్తుదారు వీటిలో ఒకచోట నివసించాలి: {states}.",
    },
    SupportedLocale.MARATHI: {
        "disclaimer": "हे केवळ मार्गदर्शन आहे, पात्रतेचा अधिकृत निर्णय नाही.",
        "age_min": "वय किमान {n} वर्षे असावे.",
        "age_max": "वय कमाल {n} वर्षे असावे.",
        "income_max": "कुटुंबाचे वार्षिक उत्पन्न कमाल ₹{n:,} असावे.",
        "disability_min": "प्रमाणित दिव्यांगत्व किमान {n}% असावे.",
        "is_student": "अर्जदार विद्यार्थी असावा.",
        "is_farmer": "अर्जदार शेतकरी असावा.",
        "is_woman": "अर्जदार महिला असावी.",
        "has_disability": "अर्जदार दिव्यांग असावा.",
        "manual_review": "ही अट एखाद्या व्यक्तीकडून तपासून घ्यावी लागेल.",
        "exclusion": "ही अपात्रतेची अट तुम्हाला लागू होत नाही याची खात्री करा.",
        "source_verification": "अधिकृत स्रोताची पडताळणी अजून बाकी आहे.",
        "state": "अर्जदार यांपैकी एका ठिकाणी राहणारा असावा: {states}.",
    },
    SupportedLocale.GUJARATI: {
        "disclaimer": "આ માત્ર માર્ગદર્શન છે, પાત્રતાનો સત્તાવાર નિર્ણય નથી.",
        "age_min": "ઉંમર ઓછામાં ઓછી {n} વર્ષ હોવી જોઈએ.",
        "age_max": "ઉંમર વધુમાં વધુ {n} વર્ષ હોવી જોઈએ.",
        "income_max": "પરિવારની વાર્ષિક આવક વધુમાં વધુ ₹{n:,} હોવી જોઈએ.",
        "disability_min": "પ્રમાણિત દિવ્યાંગતા ઓછામાં ઓછી {n}% હોવી જોઈએ.",
        "is_student": "અરજદાર વિદ્યાર્થી હોવો જોઈએ.",
        "is_farmer": "અરજદાર ખેડૂત હોવો જોઈએ.",
        "is_woman": "અરજદાર મહિલા હોવી જોઈએ.",
        "has_disability": "અરજદાર દિવ્યાંગ હોવો જોઈએ.",
        "manual_review": "આ શરત કોઈ વ્યક્તિ પાસે તપાસાવવી પડશે.",
        "exclusion": "ખાતરી કરો કે આ બાકાત શરત તમને લાગુ પડતી નથી.",
        "source_verification": "સત્તાવાર સ્રોતની ચકાસણી હજી બાકી છે.",
        "state": "અરજદાર આમાંથી એકમાં રહેતો હોવો જોઈએ: {states}.",
    },
    SupportedLocale.MALAYALAM: {
        "disclaimer": "ഇത് മാർഗനിർദേശം മാത്രമാണ്, ഔദ്യോഗിക അർഹതാ തീരുമാനമല്ല.",
        "age_min": "പ്രായം കുറഞ്ഞത് {n} ആയിരിക്കണം.",
        "age_max": "പ്രായം പരമാവധി {n} ആയിരിക്കണം.",
        "income_max": "കുടുംബ വാർഷിക വരുമാനം പരമാവധി ₹{n:,} ആയിരിക്കണം.",
        "disability_min": "സാക്ഷ്യപ്പെടുത്തിയ ഭിന്നശേഷി കുറഞ്ഞത് {n}% ആയിരിക്കണം.",
        "is_student": "അപേക്ഷകൻ വിദ്യാർത്ഥി ആയിരിക്കണം.",
        "is_farmer": "അപേക്ഷകൻ കർഷകൻ ആയിരിക്കണം.",
        "is_woman": "അപേക്ഷക സ്ത്രീ ആയിരിക്കണം.",
        "has_disability": "അപേക്ഷകന് ഭിന്നശേഷി ഉണ്ടായിരിക്കണം.",
        "manual_review": "ഈ വ്യവസ്ഥ ഒരാൾ പരിശോധിക്കേണ്ടതുണ്ട്.",
        "exclusion": "ഈ ഒഴിവാക്കൽ നിങ്ങൾക്ക് ബാധകമല്ലെന്ന് ഉറപ്പാക്കുക.",
        "source_verification": "ഔദ്യോഗിക ഉറവിടത്തിന്റെ സ്ഥിരീകരണം ഇനിയും ആവശ്യമാണ്.",
        "state": "അപേക്ഷകൻ ഇവയിലൊന്നിൽ താമസിക്കണം: {states}.",
    },
    SupportedLocale.PUNJABI: {
        "disclaimer": "ਇਹ ਸਿਰਫ਼ ਮਾਰਗਦਰਸ਼ਨ ਹੈ, ਯੋਗਤਾ ਦਾ ਸਰਕਾਰੀ ਫ਼ੈਸਲਾ ਨਹੀਂ।",
        "age_min": "ਉਮਰ ਘੱਟੋ-ਘੱਟ {n} ਸਾਲ ਹੋਣੀ ਚਾਹੀਦੀ ਹੈ।",
        "age_max": "ਉਮਰ ਵੱਧ ਤੋਂ ਵੱਧ {n} ਸਾਲ ਹੋਣੀ ਚਾਹੀਦੀ ਹੈ।",
        "income_max": "ਪਰਿਵਾਰ ਦੀ ਸਾਲਾਨਾ ਆਮਦਨ ਵੱਧ ਤੋਂ ਵੱਧ ₹{n:,} ਹੋਣੀ ਚਾਹੀਦੀ ਹੈ।",
        "disability_min": "ਪ੍ਰਮਾਣਿਤ ਅਪੰਗਤਾ ਘੱਟੋ-ਘੱਟ {n}% ਹੋਣੀ ਚਾਹੀਦੀ ਹੈ।",
        "is_student": "ਬਿਨੈਕਾਰ ਵਿਦਿਆਰਥੀ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ।",
        "is_farmer": "ਬਿਨੈਕਾਰ ਕਿਸਾਨ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ।",
        "is_woman": "ਬਿਨੈਕਾਰ ਔਰਤ ਹੋਣੀ ਚਾਹੀਦੀ ਹੈ।",
        "has_disability": "ਬਿਨੈਕਾਰ ਦਿਵਿਆਂਗ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ।",
        "manual_review": "ਇਸ ਸ਼ਰਤ ਦੀ ਜਾਂਚ ਕਿਸੇ ਵਿਅਕਤੀ ਤੋਂ ਕਰਵਾਉਣੀ ਪਵੇਗੀ।",
        "exclusion": "ਜਾਂਚ ਲਓ ਕਿ ਇਹ ਬਾਹਰ ਰੱਖਣ ਵਾਲੀ ਸ਼ਰਤ ਤੁਹਾਡੇ ਉੱਤੇ ਲਾਗੂ ਨਹੀਂ ਹੁੰਦੀ।",
        "source_verification": "ਸਰਕਾਰੀ ਸਰੋਤ ਦੀ ਪੁਸ਼ਟੀ ਅਜੇ ਬਾਕੀ ਹੈ।",
        "state": "ਬਿਨੈਕਾਰ ਇਹਨਾਂ ਵਿੱਚੋਂ ਕਿਸੇ ਇੱਕ ਵਿੱਚ ਰਹਿੰਦਾ ਹੋਵੇ: {states}।",
    },
    SupportedLocale.ODIA: {
        "disclaimer": "ଏହା କେବଳ ମାର୍ଗଦର୍ଶନ, ଯୋଗ୍ୟତାର ସରକାରୀ ନିଷ୍ପତ୍ତି ନୁହେଁ।",
        "age_min": "ବୟସ ଅତିକମରେ {n} ବର୍ଷ ହେବା ଆବଶ୍ୟକ।",
        "age_max": "ବୟସ ସର୍ବାଧିକ {n} ବର୍ଷ ହେବା ଆବଶ୍ୟକ।",
        "income_max": "ପରିବାରର ବାର୍ଷିକ ଆୟ ସର୍ବାଧିକ ₹{n:,} ହେବା ଆବଶ୍ୟକ।",
        "disability_min": "ପ୍ରମାଣିତ ଦିବ୍ୟାଙ୍ଗତା ଅତିକମରେ {n}% ହେବା ଆବଶ୍ୟକ।",
        "is_student": "ଆବେଦନକାରୀ ଛାତ୍ର ହୋଇଥିବା ଆବଶ୍ୟକ।",
        "is_farmer": "ଆବେଦନକାରୀ କୃଷକ ହୋଇଥିବା ଆବଶ୍ୟକ।",
        "is_woman": "ଆବେଦନକାରୀ ମହିଳା ହୋଇଥିବା ଆବଶ୍ୟକ।",
        "has_disability": "ଆବେଦନକାରୀ ଦିବ୍ୟାଙ୍ଗ ହୋଇଥିବା ଆବଶ୍ୟକ।",
        "manual_review": "ଏହି ସର୍ତ୍ତକୁ ଜଣେ ବ୍ୟକ୍ତି ଯାଞ୍ଚ କରିବା ଆବଶ୍ୟକ।",
        "exclusion": "ଏହି ବାଦ୍ ସର୍ତ୍ତ ଆପଣଙ୍କ ପାଇଁ ଲାଗୁ ହୁଏ ନାହିଁ ବୋଲି ଯାଞ୍ଚ କରନ୍ତୁ।",
        "source_verification": "ସରକାରୀ ଉତ୍ସର ଯାଞ୍ଚ ଏପର୍ଯ୍ୟନ୍ତ ବାକି ଅଛି।",
        "state": "ଆବେଦନକାରୀ ଏଥିରୁ ଗୋଟିଏରେ ରହୁଥିବା ଆବଶ୍ୟକ: {states}।",
    },
    SupportedLocale.ASSAMESE: {
        "disclaimer": "ই কেৱল নিৰ্দেশনা, যোগ্যতাৰ চৰকাৰী সিদ্ধান্ত নহয়।",
        "age_min": "বয়স কমেও {n} বছৰ হ'ব লাগিব।",
        "age_max": "বয়স সৰ্বাধিক {n} বছৰ হ'ব লাগিব।",
        "income_max": "পৰিয়ালৰ বাৰ্ষিক আয় সৰ্বাধিক ₹{n:,} হ'ব লাগিব।",
        "disability_min": "প্ৰমাণিত প্ৰতিবন্ধিতা কমেও {n}% হ'ব লাগিব।",
        "is_student": "আবেদনকাৰী ছাত্ৰ বা ছাত্ৰী হ'ব লাগিব।",
        "is_farmer": "আবেদনকাৰী কৃষক হ'ব লাগিব।",
        "is_woman": "আবেদনকাৰী মহিলা হ'ব লাগিব।",
        "has_disability": "আবেদনকাৰী দিব্যাংগ হ'ব লাগিব।",
        "manual_review": "এই চৰ্তটো এজন ব্যক্তিৰ দ্বাৰা পৰীক্ষা কৰাব লাগিব।",
        "exclusion": "এই বৰ্জন চৰ্তটো আপোনাৰ ক্ষেত্ৰত প্ৰযোজ্য নহয় বুলি নিশ্চিত হওক।",
        "source_verification": "চৰকাৰী উৎসৰ সত্যাপন এতিয়াও বাকী।",
        "state": "আবেদনকাৰী ইয়াৰে এখনত বাস কৰিব লাগিব: {states}।",
    },
}

_AMOUNT_UNITS = (
    r"crores?|lakhs?|lacs?|thousands?|"
    r"करोड़|लाख|हज़ार|हजार|কোটি|লাখ|লক্ষ|হাজাৰ|হাজার|கோடி|லட்சம்|ஆயிரம்|"
    r"కోటి|లక్ష|వేల|వేలు|કરોડ|લાખ|હજાર|കോടി|ലക്ഷം|ആയിരം|"
    r"ਕਰੋੜ|ਲੱਖ|ਹਜ਼ਾਰ|କୋଟି|ଲକ୍ଷ|ହଜାର"
)
_CRORE_UNITS = ("crore", "करोड़", "কোটি", "கோடி", "కోటి", "કરોડ", "കോടി", "ਕਰੋੜ", "କୋଟି")
_LAKH_UNITS = ("lakh", "lac", "लाख", "লাখ", "লক্ষ", "லட்சம்", "లక్ష", "લાખ", "ലക്ഷം", "ਲੱਖ", "ଲକ୍ଷ")
_RUPEE_AMOUNT_PATTERN = re.compile(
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


def _number(value: str) -> float | None:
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


def _rupee_value(number_text: str, unit_text: str | None) -> int | None:
    amount = _number(number_text)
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
    match = _RUPEE_AMOUNT_PATTERN.search(value)
    return _rupee_value(match.group(1), match.group(2)) if match else None


def _marked_rupee_amount(value: str) -> int | None:
    match = _MARKED_RUPEE_AMOUNT_PATTERN.search(value)
    if not match:
        return None
    groups = [group for group in match.groups() if group is not None]
    return _rupee_value(groups[0], groups[1] if len(groups) > 1 else None)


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
    for match in _RUPEE_AMOUNT_PATTERN.finditer(text):
        value = _rupee_value(match.group(1), match.group(2))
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
        amount = _marked_rupee_amount(income.group("amount"))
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


_STATE_NAMES = sorted(
    {
        **{_nfc(alias): state for alias, state in _STATE_ALIASES.items()},
        **{state.casefold(): state for state in _INDIAN_STATES},
    }.items(),
    key=lambda item: len(item[0]),
    reverse=True,
)
_STATE_SUFFIXES = _nfc("|".join((
    # Devanagari (Marathi)
    "मध्ये|मधील|मधून|ातील|ातून|ात|त|च्या|चा|ची|चे|ला|हून|तून",
    # Bengali and Assamese
    "েৰ|ের|ে|এ|তে|তৰ|ত|র|ৰ|য়ের|য়ে|য়|বাসী",
    # Tamil
    "ாவிலிருந்து|ாவில்|ாவின்|ாவைச்|ாவை|விலிருந்து|வில்|வின்|வைச்|யிலிருந்து|யில்|யின்|"
    "ிலிருந்து|ில்|ின்|ைச்|த்தில்|க்கு",
    # Telugu, Kannada
    "లోని|లో|నుండి|నుంచి|కు|కి|దల్లి|ದಲ್ಲಿ|ನಲ್ಲಿ",
    # Gujarati
    "માંથી|માં|ના|ની|નો|નું|થી|ને",
    # Malayalam
    "യിൽനിന്ന്|യിൽ|യിലെ|ിൽനിന്ന്|ിൽ|ിലെ|ിലാണ്|ിലാണു|ിലുള്ള",
    # Punjabi, Odia
    "ੋਂ|ରେ|ରୁ|ର",
)))
_INDIC_RESIDENCE_CUE = re.compile(_nfc(
    r"में\s+(?:ही\s+)?रह(?!ा\s+था)|से\s+(?:हूँ|हूं|हू|आया|आई|आता|आती)|"
    r"(?:का|की|के)\s+(?:एक\s+)?(?:रहने|निवासी|किसान|छात्र|महिला|युवक|युवती|व्यक्ति|नागरिक)|निवासी|"
    r"राह(?:तो|ते|त)|रहिवासी|(?:चा|ची)\s+(?:आहे|शेतकरी|विद्यार्थी)|हून\s+आल|"
    r"থাকি|থাকেন|বাস\s+কর|বসবাস|বাসিন্দা|থেকে|নিবাসী|অধিবাসী|(?:ের|র)\s+(?:একজন|কৃষক|ছাত্র)|"
    r"থাকোঁ|থাকো|বাস\s+কৰ|পৰা|"
    r"வசிக்க|வசிக்கி|இருக்கிறேன்|வாழ்கி|சேர்ந்த|விலிருந்து|யிலிருந்து|ிலிருந்து|"
    r"నివసి|ఉంటా|ఉంటున్న|నుండి|నుంచి|వాసి|నివాసి|"
    r"રહું|રહે|રહેવાસી|નિવાસી|થી\s+છું|(?:નો|ની)\s+છું|"
    r"താമസി|നിന്നാണ്|നിന്നുള്ള|സ്വദേശി|"
    r"(?:ਵਿੱਚ|ਵਿਚ)\s+ਰਹ|ਤੋਂ\s+ਹਾਂ|(?:ਦਾ|ਦੀ)\s+(?:ਰਹਿਣ|ਵਸਨੀਕ)|ਨਿਵਾਸੀ|"
    r"ରହେ|ରହୁ|ରହୁଛି|ବାସିନ୍ଦା|ରୁ\s+ଆସ|ନିବାସୀ"
))
_INDIC_STATE_NEGATION = re.compile(_nfc(
    r"नहीं|नाही|নই|নয়|না(?![^\s.,!?।])|নহয়|இல்லை|లేదు|లేను|નથી|ഇല്ല|ਨਹੀਂ|ନାହିଁ|ନୁହେଁ"
))
_PAST_AFTER_CUE = re.compile(r"\S*\s*(?:था|थी|थे)(?!\S)")
# Higher rank wins when one message names two places.
_ENGLISH_CUES: tuple[tuple[int, str], ...] = (
    (3, r"\b(?:now|currently|presently)\s+(?:\w+\s+)?(?:live|lives|living|reside|resides|residing|stay|staying|settled|based)\b"),
    (3, r"\b(?:moved|shifted|relocated|migrated)\s+to\b"),
    (2, r"\b(?:live|lives|living|reside|resides|residing|resident|stay|staying|domicile|native|settled|based)\b"),
    (1, r"(?:\b(?:i am|i'm|we are|i come|i hail|belong|belonging)\b[^.?!]{0,40}?\bfrom\b|^from\b|\bbelong\s+to\b)"),
)
_QUESTION_START = re.compile(
    r"^(?:what|which|how|is|are|can|could|do|does|will|who|why|when|where|tell|show|explain|list|give)\b"
)


def _state_mentions(text: str) -> list[tuple[int, int, str]]:
    """Whole-token state names, longest first so that one name is not counted twice."""

    found: list[tuple[int, int, str]] = []
    for name, state in _STATE_NAMES:
        # A final virama gives way to the vowel sign of a case suffix.
        stems = (name, name[:-1]) if unicodedata.combining(name[-1]) == 9 else (name,)
        for stem in stems:
            if name.isascii():
                pattern = rf"\b{re.escape(stem)}\b"
            else:
                suffix = f"(?:{_STATE_SUFFIXES})?" if stem == name else f"(?:{_STATE_SUFFIXES})"
                pattern = rf"{_TOKEN_START}{re.escape(stem)}(?={suffix}{_TOKEN_END})"
            for match in re.finditer(pattern, text):
                if not any(match.start() < end and start < match.end() for start, end, _ in found):
                    found.append((match.start(), match.end(), state))
    return sorted(found)


def _residence_rank(text: str, start: int, end: int) -> int:
    if text[start:end].isascii():
        before = re.split(r"[.?!;]", text[max(0, start - 60):start])[-1]
        best_rank, best_position = 0, -1
        for rank, cue in _ENGLISH_CUES:
            for match in re.finditer(cue, before):
                if len(before) - match.end() <= 24 and match.end() >= best_position and (
                    match.end() > best_position or rank > best_rank
                ):
                    best_rank, best_position = rank, match.end()
        if best_rank:
            if re.search(r"(?:\bnot\b|n't\b|\bnever\b|\bno longer\b)[^,]*$", before[:best_position]):
                return 0
            return best_rank
        after = text[end:end + 25]
        if re.match(r"\s+(?:resident|native|domicile)\b", after):
            return 2
        return 0
    tail = re.split(r"[.?!।;,]", text[end:end + 40])[0]
    cue = _INDIC_RESIDENCE_CUE.search(tail)
    if not cue or cue.start() > 20:
        return 0
    if _INDIC_STATE_NEGATION.search(tail[:cue.end() + 12]) or _PAST_AFTER_CUE.match(tail, cue.end()):
        return 0
    return 2


def _find_state(value: str, *, direct_answer: bool) -> str | None:
    text = _nfc(value).casefold().strip(" .")
    if direct_answer and text in _STATE_ABBREVIATIONS:
        return _STATE_ABBREVIATIONS[text]
    mentions = _state_mentions(text)
    ranked = [(_residence_rank(text, start, end), start, state) for start, end, state in mentions]
    cued = max((item for item in ranked if item[0]), default=None)
    if cued:
        return cued[2]
    states = {state for _, _, state in mentions}
    if (
        direct_answer
        and len(states) == 1
        and len(text.split()) <= 8
        and not re.search(r"[?？]", value)
        and not _QUESTION_START.match(text)
        and not re.search(r"\bnot\b|n't\b|\bmoved\b", text)
        and not _INDIC_STATE_NEGATION.search(text)
    ):
        return states.pop()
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


def normalized_fact_value(key: FactKey, value: object) -> FactValue:
    """Validate a value from the model before it can become a profile fact."""

    if key in {"is_student", "is_farmer", "is_woman", "has_disability"}:
        return value if isinstance(value, bool) else None
    if key == "state":
        if not isinstance(value, str):
            return None
        return next(
            (state for state in _INDIAN_STATES if state.casefold() == value.strip().casefold()),
            None,
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = round(value)
    limits = {
        "age_years": (1, 120),
        "annual_household_income": (0, 10_000_000_000),
        "disability_percentage": (0, 100),
    }
    minimum, maximum = limits[key]
    return number if minimum <= number <= maximum else None


def assert_profile_fact(
    existing_facts: Sequence[Mapping[str, object]],
    key: FactKey,
    value: bool | int | str,
    *,
    run_id: str,
) -> tuple[ProfileFact, ...]:
    """Record the user's direct answer to the question that was just asked."""

    facts = _deserialize_facts(existing_facts)
    facts[key] = ProfileFact(
        key=key,
        value=value,
        source_run_id=run_id,
        source_message_index=0,
    )
    return tuple(facts[item] for item in sorted(facts))


_NOT_AN_AGE_AFTER = _nfc(
    r"(?!\s*(?:(?:st|nd|rd|th)\b|pass|fail|standard|std\b|class|grade|lakh|lac\b|crore|thousand|hundred|k\b|"
    r"feet|foot|ft\b|inch|cm\b|kg|km\b|acre|%|percent|rupees?|months?|days?\b|children|kids|members?|"
    r"वीं|वी\b|पास|कक्षा|लाख|हज़ार|हजार|লাখ|পাস|শ্রেণি|হাজার)|[.,]\d)"
)
_AGE_PATTERNS = tuple(
    re.compile(_nfc(pattern), re.I)
    for pattern in (
        r"\b(?:i am|i'm|my age is|my age|age|amar boyosh|amar boyos)\s*(?:is\s+|:\s*)?"
        r"(?<!\d)(\d{1,3})(?!\d)" + _NOT_AN_AGE_AFTER,
        r"\b(?:i am|i'm)\s+(?:an?\s+)?(\d{1,3})[\s-]*(?:years?|yrs?)[\s-]*old\b",
        r"(?:मेरी\s+(?:उम्र|आयु)|আমার\s+(?:বয়স|বয়স)|মোৰ\s+বয়স|என்\s+வயது|எனக்கு|నా\s+(?:వయస్సు|వయసు)|"
        r"माझे\s+वय|માર[ીું]\s+(?:ઉંમર|વય)|എന്റെ\s+(?:പ്രായം|വയസ്സ്)|എനിക്ക്|ਮੇਰੀ\s+ਉਮਰ|"
        r"ମୋ(?:ର)?\s+ବୟସ)\s*(?:है|:)?\s*(\d{1,3})(?!\d)" + _NOT_AN_AGE_AFTER,
        r"मैं\s+(\d{1,3})\s*(?:साल|वर्ष)\s*(?:का|की)\s+(?:हूँ|हूं)",
    )
)
_RELATIVE_WORDS = _nfc("|".join((
    r"\b(?:sons?|daughters?|wife|husband|mother|father|child(?:ren)?|kids?|brother|sister|grand\w+|spouse|parents?)\b",
    r"\b(?:beta|beti|patni|pati|maa|papa|chele|meye)\b",
    "बेटा|बेटे|बेटी|पत्नी|पति|माँ|मां|पिता|बच्च|ছেলে|মেয়ে|স্ত্রী|স্বামী|বাবা|সন্তান|"
    "மகன்|மகள்|மனைவி|கணவ|அம்மா|அப்பா|குழந்தை|కొడుకు|కూతురు|భార్య|భర్త|అమ్మ|నాన్న|పిల్ల|"
    "मुलगा|मुलाचे|मुलगी|मुलीचे|पती|आई|वडील|वडिल|દીકર|પત્ની|પતિ|માતા|પિતા|બાળક|"
    "മകൻ|മകന്റെ|മകൾ|മകളുടെ|ഭാര്യ|ഭർത്താവ|അമ്മ|അച്ഛ|കുട്ടി|"
    "ਪੁੱਤਰ|ਬੇਟਾ|ਬੇਟੇ|ਬੇਟੀ|ਪਤਨੀ|ਪਤੀ|ਪਿਤਾ|ਬੱਚ|ପୁଅ|ଝିଅ|ସ୍ୱାମୀ|ବାପା|ପିଲା|ল'ৰা|ছোৱালী|দেউতা",
    rf"(?<!\S)(?:মা|মাৰ|ମା|ਮਾਂ|ਧੀ){_TOKEN_END}",
)))
_RELATIVE_OR_SELF = re.compile(
    rf"(?P<relative>{_RELATIVE_WORDS})|(?P<self>\bi am\b|\bi'm\b|\bi have\b|\bmy age\b)", re.I
)


def _about_someone_else(before: str) -> bool:
    matches = list(_RELATIVE_OR_SELF.finditer(re.split(r"[.!?;।]", before)[-1]))
    return bool(matches) and matches[-1].group("relative") is not None


def _stated_age(message: str, *, direct_answer: bool) -> int | None:
    for pattern in _AGE_PATTERNS:
        for match in pattern.finditer(message):
            # Include the cue itself, so "my age" counts as the speaker.
            if not _about_someone_else(message[: match.start(1)]):
                return int(match.group(1))
    if not direct_answer or re.search(_RELATIVE_WORDS, message, re.I):
        return None
    numbers = [
        match.group()
        for match in re.finditer(r"(?<![\d.,])\d{1,3}(?![\d.,]\d|\d)", message)
        if re.compile(_NOT_AN_AGE_AFTER, re.I).match(message, match.end())
        and not re.search(r"(?:class|std|standard|कक्षा|শ্রেণি|\bnot)\s*$", message[: match.start()], re.I)
    ]
    return int(numbers[0]) if len(numbers) == 1 else None


_MONTHLY = re.compile(_nfc(
    r"\b(?:per|a|every|each)\s+month\b|\bmonthly\b|/\s*month\b|\bmahin[ae]\b|"
    r"महीन|माह(?!िती)|मासिक|महिन|दरमहा|মাসে|মাসিক|প্রতি মাস|মাহে|মাহিলী|மாதம்|மாதத்|மாதாந்திர|"
    r"నెలకు|నెలకి|నెలవారీ|మహિ|મહિને|માસિક|മാസം|മാസത്തി|പ്രതിമാസ|ਮਹੀਨ|ਮਾਸਿਕ|ମାସକୁ|ମାସିକ|ମାସରେ"
), re.I)
_AMOUNT_RANGE = re.compile(
    rf"\d[\d,.]*\s*(?:{_AMOUNT_UNITS}|k\b)?\s*(?:-|–|—|\bto\b|से|থেকে)\s*(?=(?:₹|rs\.?|inr)?\s*\d)|"
    r"\bbetween\b[^.;]{0,20}?\d",
    re.I,
)


# A limit is not the income itself.
_AMOUNT_BOUND = re.compile(_nfc(
    r"\b(?:below|under|less\s+than|lower\s+than|up\s?to|within|above|over|more\s+than|at\s+least|at\s+most|"
    r"max(?:imum)?|min(?:imum)?|exceed\w*)(?:\s+of)?\s*(?:₹|rs\.?|inr)?\s*\d|"
    r"\b(?:or|and)\s+(?:less|below|under|more|above)\b|"
    r"से\s+(?:कम|नीचे|ज़्यादा|ज्यादा|अधिक|ऊपर)|(?<!\S)तक(?!\S)|पेक्षा|पर्यंत|"
    r"(?<!\S)(?:কম|বেশি|বেছি)(?!\S)|পর্যন্ত|লৈকে|"
    r"குறைவ|குறைந்த|கீழ்|மேல்|அதிக|வரை|లోపు|తక్కువ|ఎక్కువ|వరకు|"
    r"થી\s+(?:ઓછ|વધ)|સુધી|താഴെ|കുറവ|കൂടുതൽ|വരെ|"
    r"ਤੋਂ\s+(?:ਘੱਟ|ਵੱਧ)|ਤੱਕ|ରୁ\s+(?:କମ|ଅଧିକ)|ପର୍ଯ୍ୟନ୍ତ"
), re.I)
# Spoken fractions, read only when a money unit follows.
_FRACTION_WORDS = tuple(
    (re.compile(_nfc(rf"(?<!\S)(?:{words})(?=\s+(?:{_AMOUNT_UNITS}))"), re.I), value)
    for words, value in (
        ("one and a half|डेढ़|दीड|দেড়|ডেৰ|ஒன்றரை|ఒకటిన్నర|દોઢ|ഒന്നര|ਡੇਢ|ଦେଢ଼", "1.5"),
        ("two and a half|ढाई|अढ़ाई|अडीच|আড়াই|இரண்டரை|రెండున్నర|અઢી|രണ്ടര|ਢਾਈ|ଅଢ଼େଇ", "2.5"),
    )
)
# Income words end at a token boundary, so that "आय" is not found inside "आयु".
_INDIC_INCOME_WORD = re.compile(_nfc(
    rf"{_TOKEN_START}(?:आय|आमदनी|कमाई|उत्पन्न|আয়|ইনকাম|வருமானம்|ఆదాయం|આવક|വരുമാനം|ਆਮਦਨ|ਆਮਦਨੀ|ଆୟ){_TOKEN_END}"
))
_INDIC_HOUSEHOLD_OR_PERIOD = re.compile(_nfc(
    r"वार्षिक|सालाना|परिवार|कुटुंब|घर|বার্ষিক|বাৰ্ষিক|বছরে|পরিবার|পৰিয়াল|ஆண்டு|வருட|குடும்ப|"
    r"వార్షిక|సంవత్సర|కుటుంబ|વાર્ષિક|પરિવાર|કુટુંબ|വാർഷിക|കുടുംബ|ਸਾਲਾਨਾ|ਪਰਿਵਾਰ|ବାର୍ଷିକ|ପରିବାର"
))


def _volunteered_indic_income(text: str) -> int | None:
    """Yearly rupees from an unprompted statement in an Indian language."""

    word = _INDIC_INCOME_WORD.search(text)
    if (
        not word
        or not (_INDIC_HOUSEHOLD_OR_PERIOD.search(text) or _MONTHLY.search(text))
        or re.search(r"[?？]", text)
        or _INDIC_STATE_NEGATION.search(text)
        or _about_someone_else(text[: word.start()])
    ):
        return None
    for pattern, value in _FRACTION_WORDS:
        text = pattern.sub(value, text)
    figures = [
        match for match in _RUPEE_AMOUNT_PATTERN.finditer(text)
        if match.group(2) or (_number(match.group(1)) or 0) >= 1000
    ]
    # Two figures may be two different things; do not pick one.
    return _stated_income(text) if len(figures) == 1 or _AMOUNT_RANGE.search(text) else None


def _stated_income(text: str) -> int | None:
    """Yearly rupees from a user's answer; None when the figure is ambiguous."""

    for pattern, value in _FRACTION_WORDS:
        text = pattern.sub(value, text)
    if _AMOUNT_RANGE.search(text) or _AMOUNT_BOUND.search(text):
        return None
    matches = list(_RUPEE_AMOUNT_PATTERN.finditer(text))
    if not matches:
        return None
    match = next((item for item in matches if item.group(2)), matches[0])
    number = _number(match.group(1))
    marked = re.search(r"₹|\brs\b|\binr\b|rupee|/-|रुपय|টাকা", text, re.I)
    if number is None or (not match.group(2) and not marked and 0 < number < 1000):
        return None
    amount = _rupee_value(match.group(1), match.group(2))
    if amount is None:
        return None
    if _MONTHLY.search(text):
        amount *= 12
    return amount if amount <= 10_000_000_000 else None


_CORRECTION_CUE = re.compile(_nfc(
    r"\b(?:sorry|actually|correction|now\s+(?:live|living|reside|stay))\b|\bi\s+now\b|^no\b[, ]+(?:i\b|my\b)|"
    r"माफ़?|सॉरी|दरअसल|असल\s+में|गलती|^नहीं[, ]+(?:मैं|मेरी)|अब\s.*रह|"
    r"দুঃখিত|সরি|আসলে|ভুল|^না[, ]+(?:আমি|আমার)|এখন\s.*থাকি"
), re.I)


_ONES = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_AGE_NUMBER_WORDS = {
    **{word: number for number, word in enumerate((
        *_ONES, "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ), 1)},
    **{
        f"{ten} {one}".strip(): tens * 10 + units
        for tens, ten in enumerate(
            ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"), 2
        )
        for units, one in enumerate(("", *_ONES))
    },
}
_AGE_WORDS_ALTERNATION = "|".join(
    word.replace(" ", r"[\s-]+") for word in sorted(_AGE_NUMBER_WORDS, key=len, reverse=True)
)
# Number words count as an age only next to "years"/"my age is", or as the whole reply.
_SPOKEN_AGE = re.compile(
    rf"\b({_AGE_WORDS_ALTERNATION})\b(?=[\s-]*(?:years?|yrs?)\b)|(?<=\bmy age is )({_AGE_WORDS_ALTERNATION})\b",
    re.I,
)
_SPOKEN_AGE_REPLY = re.compile(
    rf"(?:(?:i am|i'm)\s+)?({_AGE_WORDS_ALTERNATION})(?=[.!]?$)", re.I
)


def _digits_for_age(match: re.Match[str]) -> str:
    word = next(group for group in match.groups() if group)
    return match.group().replace(word, str(_AGE_NUMBER_WORDS[" ".join(re.split(r"[\s-]+", word.casefold()))]))


_FIGURE = rf"\d[\d,.]*(?:\s*(?:{_AMOUNT_UNITS}|k\b))?"
# "not 25, 26" and "25, sorry I mean 26": drop the withdrawn figure.
_CORRECTED_FIGURE = re.compile(
    rf"(?:\bnot\s+{_FIGURE}\s*(?:,|\bbut\b)|(?<![\d.,]){_FIGURE}\s*,?\s*(?:\b(?:sorry|no|actually|i\s+mean|rather)\b[\s,]*)+)"
    rf"\s*(?=\d[\d,.]*(?:\s*(?:{_AMOUNT_UNITS}|k\b|years?|yrs?|old|per\s+month|a\s+month|monthly))*\s*(?:[.,;!?]|$))",
    re.I,
)


def extract_profile_facts(
    messages: Sequence[str],
    *,
    run_id: str,
    existing_facts: Sequence[Mapping[str, object]] = (),
    pending_fact: FactKey | None = None,
) -> tuple[ProfileFact, ...]:
    """Extract only explicit user assertions; conflicts remain unresolved."""

    facts = _deserialize_facts(existing_facts)

    def record(key: FactKey, value: bool | int | str, message_index: int) -> None:
        current = facts.get(key)
        replaces = (direct and key == pending_fact) or corrects
        if current is not None and current.value != value and not replaces:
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
        normalized = _nfc(" ".join(message.split()))
        lowered = normalized.casefold().strip(" .?!")
        direct = pending_fact is not None and message_index == len(messages) - 1
        normalized, withdrawn = _CORRECTED_FIGURE.subn("", normalized)
        corrects = bool(withdrawn or _CORRECTION_CUE.search(normalized))
        normalized = _SPOKEN_AGE.sub(_digits_for_age, normalized)
        if direct and pending_fact == "age_years":
            normalized = _SPOKEN_AGE_REPLY.sub(_digits_for_age, normalized)

        age = _stated_age(normalized, direct_answer=direct and pending_fact == "age_years")
        if age is not None and 0 <= age <= 120:
            record("age_years", age, message_index)

        income_context = re.search(
            r"\b(?:annual|yearly|family|household|parents?|guardians?)\b.{0,40}\bincome\b|\bincome\b.{0,40}\b(?:annual|yearly|family|household)\b",
            normalized,
            re.I,
        )
        amount = None
        if income_context:
            stated = normalized[income_context.start() :]
            amount = _stated_income(stated)
            # "monthly" can come before the words that mark the income; multiply once only.
            if amount is not None and not _MONTHLY.search(stated) and _MONTHLY.search(normalized[: income_context.start()]):
                amount *= 12
        elif direct and pending_fact == "annual_household_income":
            amount = _stated_income(normalized)
        else:
            amount = _volunteered_indic_income(normalized)
        if amount is not None:
            record("annual_household_income", amount, message_index)

        state = _find_state(normalized, direct_answer=direct and pending_fact == "state")
        if state:
            record("state", state, message_index)

        percentage_match = re.search(
            r"(?:disability|disabled).{0,24}?(\d{1,3})\s*%|"
            r"(\d{1,3})\s*%.{0,24}?(?:disability|disabled)",
            normalized,
            re.I,
        )
        if direct and pending_fact == "disability_percentage" and not percentage_match:
            percentage_match = re.fullmatch(r"\s*(\d{1,3})\s*%?\s*", normalized)
        if percentage_match and not _about_someone_else(normalized[: percentage_match.start()]):
            percentage = int(percentage_match.group(1) or percentage_match.group(2))
            if 0 <= percentage <= 100:
                record("disability_percentage", percentage, message_index)
                record("has_disability", percentage > 0, message_index)

        for key, patterns in _AUDIENCE_PATTERNS.items():
            if any(pattern.search(normalized) for pattern in _NEGATIVE_AUDIENCE_PATTERNS[key]):
                record(key, False, message_index)
            elif any(pattern.search(normalized) for pattern in patterns):
                record(key, True, message_index)

        if direct and pending_fact == "is_student" and re.fullmatch(
            rf"(?:(?:i am|i'm)\s+)?(?:studying\s+)?(?:in\s+)?{_CLASS}", lowered
        ):
            record("is_student", True, message_index)

        if direct and pending_fact in _AUDIENCE_PATTERNS:
            if lowered in _YES_ANSWERS:
                record(pending_fact, True, message_index)
            elif lowered in _NO_ANSWERS:
                record(pending_fact, False, message_index)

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
        return templates["boolean"].format(label=_AUDIENCE_LABELS[locale][fact_key])
    return templates[fact_key]


def profile_question(locale: SupportedLocale, fact_key: FactKey) -> str:
    """Return the localized, single-question prompt for one explicit fact."""

    return _question(locale, fact_key)


def assess_eligibility(
    evidence: Sequence[Mapping[str, object]],
    facts: Sequence[ProfileFact],
    *,
    locale: SupportedLocale,
    declined_facts: frozenset[str] = frozenset(),
) -> EligibilityAssessment:
    """Conservatively normalize supported criteria and preserve all uncertainty."""

    text_for = _ASSESSMENT_TEXT[locale]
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
                if clause.casefold().strip(" .-") in {"", "na", "n/a", "none", "nil", "not applicable"}:
                    continue
                review(clause, source, "exclusion")
                for rule in _excluded_bounds(clause):
                    add_bound(*rule, clause, source)
                continue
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
                amount = _marked_rupee_amount(clause[income_operator.start() :])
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
    criteria[:] = kept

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
            if criterion.status == "unknown"
            and criterion.fact_key is not None
            and criterion.fact_key not in declined_facts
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
        disclaimer=text_for["disclaimer"],
        criteria=tuple(criteria),
        missing_fact=missing_fact,
        missing_expected=missing_expected,
        next_question=next_question,
    )


def assessment_rank(assessment: EligibilityAssessment) -> int:
    """Sort key that places the most promising scheme first."""

    return _ASSESSMENT_ORDER[assessment.level]
