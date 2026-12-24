from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Literal, Mapping, Sequence

from amounts import _AMOUNT_UNITS, RUPEE_AMOUNT_PATTERN, parse_number, rupee_value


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
    # A student or worker may be away from home; a farmer "in" a state lives there.
    (1, r"\b(?:i am|i'm)\s+an?\s+(?:[\w-]+\s+){0,2}?farmer\s+(?:in|of)\b"),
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
        match for match in RUPEE_AMOUNT_PATTERN.finditer(text)
        if match.group(2) or (parse_number(match.group(1)) or 0) >= 1000
    ]
    # Two figures may be two different things; do not pick one.
    return _stated_income(text) if len(figures) == 1 or _AMOUNT_RANGE.search(text) else None


def _stated_income(text: str) -> int | None:
    """Yearly rupees from a user's answer; None when the figure is ambiguous."""

    for pattern, value in _FRACTION_WORDS:
        text = pattern.sub(value, text)
    if _AMOUNT_RANGE.search(text) or _AMOUNT_BOUND.search(text):
        return None
    matches = list(RUPEE_AMOUNT_PATTERN.finditer(text))
    if not matches:
        return None
    match = next((item for item in matches if item.group(2)), matches[0])
    number = parse_number(match.group(1))
    marked = re.search(r"₹|\brs\b|\binr\b|rupee|/-|रुपय|টাকা", text, re.I)
    if number is None or (not match.group(2) and not marked and 0 < number < 1000):
        return None
    amount = rupee_value(match.group(1), match.group(2))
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
