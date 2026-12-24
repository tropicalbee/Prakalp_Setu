from __future__ import annotations

import heapq
import json
import math
import re
import unicodedata
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Iterable, Mapping, Sequence
from urllib.parse import urlparse

from indic_terms import INDIC_TERM_ALIASES
from scheme_ingestion import MetadataValue, SchemeChunk


DEFAULT_RESULT_LIMIT = 6
DEFAULT_CANDIDATE_LIMIT = 60
DEFAULT_MIN_CONFIDENCE = 0.42
BM25_K1 = 1.2
BM25_B = 0.75
# Reciprocal Rank Fusion constant from Cormack et al., SIGIR 2009.
RRF_K = 60
NAME_MATCH_WEIGHT = 3.0
# Unknown state favours schemes open everywhere; a known state favours its own schemes.
SCOPE_MATCH_BONUS = 0.5 / RRF_K
# A cross-encoder reads each pair on CPU at about 90 ms, so it sees only the strongest
# candidates. These are the least harmful dev settings; hybrid search ranks better without it.
RERANK_CANDIDATE_LIMIT = 5
RERANK_WEIGHT = 0.5
SCHEME_NAME_FIELD_WEIGHT = 3
SCHEME_TAG_FIELD_WEIGHT = 2
FILTERED_VECTOR_OVERSAMPLE = 5
MAX_EVIDENCE_PER_SCHEME = 2
MIN_NAME_SCORE = 0.5
CONFIDENT_NAME_SCORE = 0.72
# Whole-name similarity alone lets one shared word through, as in "Seed Capital" for
# "capital of France", so every query word must also resemble a word in the name.
TRIGRAM_MATCH_THRESHOLD = 0.36
TRIGRAM_WORD_FLOOR = 0.25
TRIGRAM_RARE_TERM_SCHEMES = 3
# One transliterated word proves less: "thik" (okay) is close to "aarthik" and "dhanyavad"
# (thanks) to "dhan", so short words are left to exact matching and longer ones must be closer.
TRIGRAM_LONE_WORD_FLOOR = 0.35
TRIGRAM_LONE_WORD_LENGTH = 5
# all-MiniLM-L6-v2 cosine relevance: unrelated text sits near 0.3, matches above 0.6.
VECTOR_NOISE_FLOOR = 0.42
VECTOR_FULL_MATCH = 0.72
# multilingual-e5-small sits higher: unrelated top hits near 0.80, matches above 0.86.
E5_VECTOR_NOISE_FLOOR = 0.78
E5_VECTOR_FULL_MATCH = 0.86
MAX_ALTERNATIVE_QUERIES = 3
ALTERNATIVE_QUERY_WEIGHT = 0.5
# Off by default until measured: reject when the best scheme lacks the query's rarest known word.
OFF_TOPIC_KEY_TERM_RULE = False
TERM_CACHE_PASSAGES = 2048
_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "am",
        "an",
        "and",
        "are",
        "can",
        "do",
        "for",
        "help",
        "i",
        "in",
        "is",
        "me",
        "my",
        "of",
        "on",
        "please",
        "scheme",
        "schemes",
        "the",
        "to",
        "what",
        "which",
        "with",
    }
)

# The canonical dataset is currently English. These deterministic domain aliases
# keep common discovery queries useful across every locale exposed by the client.
_DOMAIN_TERM_ALIASES = {
    # English morphology and common alternatives.
    "scholarships": "scholarship",
    "students": "student",
    "farmers": "farmer",
    "pensions": "pension",
    "women": "woman",
    "jobs": "employment",
    "job": "employment",
    "documents": "document",
    "disabilities": "disability",
    "disabled": "disability",
    "work": "employment",
    "healthcare": "health",
    "studies": "education",
    "studying": "education",
    # Scheme text mixes British and American spellings, so both meet in one form.
    "unorganised": "unorganized",
    "organised": "organized",
    "organisation": "organization",
    "recognised": "recognized",
    "authorised": "authorized",
    "subsidised": "subsidized",
    "hospitalisation": "hospitalization",
    "hospitalised": "hospitalized",
    "fertiliser": "fertilizer",
    "mechanisation": "mechanization",
    "mechanised": "mechanized",
    "modernisation": "modernization",
    "utilisation": "utilization",
    "nationalised": "nationalized",
    "specialised": "specialized",
    "immunisation": "immunization",
    "labor": "labour",
    "laborer": "labourer",
    "center": "centre",
    "instalment": "installment",
    "enrolment": "enrollment",
    "enrol": "enroll",
    "licence": "license",
    "defense": "defence",
    "counselling": "counseling",
    "honor": "honour",
    # Trigrams cannot see this romanisation, since the two spellings share almost none.
    "beema": "bima",
    # Ages are written in digits in scheme text and often spoken as words.
    "eighteen": "18",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "पढ़ाई": "education",
    "शिक्षण": "education",
    "खेती": "agriculture",
    # Hindi and Marathi.
    "छात्रवृत्ति": "scholarship",
    "शिष्यवृत्ती": "scholarship",
    "किसान": "farmer",
    "शेतकरी": "farmer",
    "पेंशन": "pension",
    "पेन्शन": "pension",
    "स्वास्थ्य": "health",
    "आरोग्य": "health",
    "महिला": "woman",
    "आवास": "housing",
    "घरकुल": "housing",
    "रोजगार": "employment",
    "नोकरी": "employment",
    "ऋण": "loan",
    "कर्ज": "loan",
    "दस्तावेज": "document",
    "कागदपत्रे": "document",
    "पात्रता": "eligibility",
    "दिव्यांग": "disability",
    # Bengali and Assamese.
    "বৃত্তি": "scholarship",
    "জলপানি": "scholarship",
    "কৃষক": "farmer",
    "পেনশন": "pension",
    "স্বাস্থ্য": "health",
    "মহিলা": "woman",
    "আবাসন": "housing",
    "কৰ্মসংস্থান": "employment",
    "কর্মসংস্থান": "employment",
    "ঋণ": "loan",
    "নথি": "document",
    "যোগ্যতা": "eligibility",
    "প্রতিবন্ধী": "disability",
    "পড়াশোনা": "education",
    "ছাত্র": "student",
    "ছাত্রী": "student",
    "শিক্ষার্থী": "student",
    "চাকরি": "employment",
    "চিকিৎসা": "health",
    "কৃষিকাজ": "agriculture",
    "বাসস্থান": "housing",
    "ব্যবসা": "business",
    "porashona": "education",
    "porasuna": "education",
    "chhatro": "student",
    "chatro": "student",
    "chhatri": "student",
    "chakri": "employment",
    "chikitsa": "health",
    "byabsha": "business",
    "পঢ়া": "education",
    "শুনা": "education",
    "চাকৰি": "employment",
    "কৃষি": "agriculture",
    # Tamil.
    "உதவித்தொகை": "scholarship",
    "விவசாயி": "farmer",
    "ஓய்வூதியம்": "pension",
    "சுகாதாரம்": "health",
    "பெண்கள்": "woman",
    "வீடு": "housing",
    "வேலைவாய்ப்பு": "employment",
    "கடன்": "loan",
    "ஆவணங்கள்": "document",
    "தகுதி": "eligibility",
    "மாற்றுத்திறனாளி": "disability",
    "கல்வி": "education",
    "வேலை": "employment",
    "மருத்துவம்": "health",
    "விவசாயம்": "agriculture",
    # Telugu.
    "ఉపకారవేతనం": "scholarship",
    "రైతు": "farmer",
    "పింఛను": "pension",
    "ఆరోగ్యం": "health",
    "మహిళలు": "woman",
    "గృహం": "housing",
    "ఉపాధి": "employment",
    "రుణం": "loan",
    "పత్రాలు": "document",
    "అర్హత": "eligibility",
    "వికలాంగులు": "disability",
    "విద్య": "education",
    "ఉద్యోగం": "employment",
    "వైద్యం": "health",
    "వ్యవసాయం": "agriculture",
    # Gujarati.
    "શિષ્યવૃત્તિ": "scholarship",
    "ખેડૂત": "farmer",
    "પેન્શન": "pension",
    "આરોગ્ય": "health",
    "મહિલા": "woman",
    "આવાસ": "housing",
    "રોજગાર": "employment",
    "લોન": "loan",
    "દસ્તાવેજો": "document",
    "પાત્રતા": "eligibility",
    "દિવ્યાંગ": "disability",
    "શિક્ષણ": "education",
    "નોકરી": "employment",
    "ખેતી": "agriculture",
    "રહેઠાણ": "housing",
    # Malayalam.
    "സ്കോളർഷിപ്പ്": "scholarship",
    "കർഷകൻ": "farmer",
    "പെൻഷൻ": "pension",
    "ആരോഗ്യം": "health",
    "സ്ത്രീകൾ": "woman",
    "ഭവനം": "housing",
    "തൊഴിൽ": "employment",
    "വായ്പ": "loan",
    "രേഖകൾ": "document",
    "യോഗ്യത": "eligibility",
    "ഭിന്നശേഷി": "disability",
    "വിദ്യാഭ്യാസം": "education",
    "ജോലി": "employment",
    "ചികിത്സ": "health",
    "കൃഷി": "agriculture",
    "വീട്": "housing",
    # Punjabi.
    "ਵਜ਼ੀਫ਼ਾ": "scholarship",
    "ਕਿਸਾਨ": "farmer",
    "ਪੈਨਸ਼ਨ": "pension",
    "ਸਿਹਤ": "health",
    "ਮਹਿਲਾ": "woman",
    "ਰਿਹਾਇਸ਼": "housing",
    "ਰੁਜ਼ਗਾਰ": "employment",
    "ਕਰਜ਼ਾ": "loan",
    "ਦਸਤਾਵੇਜ਼": "document",
    "ਯੋਗਤਾ": "eligibility",
    "ਅਪਾਹਜ": "disability",
    "ਪੜ੍ਹਾਈ": "education",
    "ਨੌਕਰੀ": "employment",
    "ਖੇਤੀ": "agriculture",
    "ਘਰ": "housing",
    # Odia.
    "ବୃତ୍ତି": "scholarship",
    "କୃଷକ": "farmer",
    "ପେନସନ": "pension",
    "ସ୍ୱାସ୍ଥ୍ୟ": "health",
    "ମହିଳା": "woman",
    "ଆବାସ": "housing",
    "ରୋଜଗାର": "employment",
    "ଋଣ": "loan",
    "ଦଲିଲ": "document",
    "ଯୋଗ୍ୟତା": "eligibility",
    "ଭିନ୍ନକ୍ଷମ": "disability",
    "ଶିକ୍ଷା": "education",
    "ଚାକିରି": "employment",
    "ଚିକିତ୍ସା": "health",
    "କୃଷି": "agriculture",
    "ଘର": "housing",
    # Scheme vocabulary that the English dataset spells in Latin script.
    "पीएम": "pm",
    "পিএম": "pm",
    "பிஎம்": "pm",
    "పీఎం": "pm",
    "પીએમ": "pm",
    "പിഎം": "pm",
    "ਪੀਐਮ": "pm",
    "ପିଏମ": "pm",
    "কিষাণ": "kisan",
    "கிசான்": "kisan",
    "కిసాన్": "kisan",
    "કિસાન": "kisan",
    "കിസാൻ": "kisan",
    "କିଷାନ": "kisan",
    "স্কলারশিপ": "scholarship",
    "জলপানী": "scholarship",
    "ஸ்காலர்ஷிப்": "scholarship",
    "స్కాలర్‌షిప్": "scholarship",
    "സ്കോളർഷിപ്പ": "scholarship",
    "ਸਕਾਲਰਸ਼ਿਪ": "scholarship",
    "ଛାତ୍ରବୃତ୍ତି": "scholarship",
    "पात्र": "eligibility",
    "যোগ্য": "eligibility",
    "தகுதியான": "eligibility",
    "అర్హ": "eligibility",
    "അർഹത": "eligibility",
    "ਯੋਗ": "eligibility",
    "ଯୋଗ୍ୟ": "eligibility",
    "लाभ": "benefit",
    "फायदे": "benefit",
    "সুবিধা": "benefit",
    "நன்மை": "benefit",
    "ప్రయోజన": "benefit",
    "ફાયદા": "benefit",
    "ഗുണ": "benefit",
    "ਲਾਭ": "benefit",
    "ଲାଭ": "benefit",
    "ভাতা": "pension",
    "ଭତ୍ତା": "pension",
    "পেঞ্চন": "pension",
    "নথিপত্র": "document",
    "ନଥିପତ୍ର": "document",
    "କାଗଜପତ୍ର": "document",
    "दस्तावेज़": "document",
    # "Loan" borrowed from English.
    "लोन": "loan",
    "লোন": "loan",
    "லோன்": "loan",
    "లోన్": "loan",
    "ലോൺ": "loan",
    "ਲੋਨ": "loan",
    "ଲୋନ": "loan",
    # Application, eligibility and benefit words, which pick a section of a scheme.
    "आवेदन": "apply",
    "अप्लाई": "apply",
    "अर्ज": "apply",
    "আবেদন": "apply",
    "দরখাস্ত": "apply",
    "விண்ணப்ப": "apply",
    "దరఖాస్తు": "apply",
    "అప్లై": "apply",
    "અરજી": "apply",
    "અપ્લાય": "apply",
    "അപേക്ഷ": "apply",
    "ਅਰਜ਼ੀ": "apply",
    "ਅਪਲਾਈ": "apply",
    "ଆବେଦନ": "apply",
    "ଦରଖାସ୍ତ": "apply",
    # Arjuna is a name that starts like the Marathi word for an application.
    "अर्जुन": "arjuna",
    "लायक": "eligibility",
    "લાયક": "eligibility",
    "પાત્ર": "eligibility",
    "അർഹ": "eligibility",
    "ਹੱਕਦਾਰ": "eligibility",
    "फायदा": "benefit",
    "फ़ायदा": "benefit",
    "લાભ": "benefit",
    "ആനുകൂല്യ": "benefit",
    "சலுகை": "benefit",
}

_INVISIBLE_JOINERS = dict.fromkeys((0x200C, 0x200D))


def _normalized_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).translate(_INVISIBLE_JOINERS).casefold().strip()


def _normalized_aliases(aliases: Mapping[str, str]) -> dict[str, str]:
    return {_normalized_text(term): canonical for term, canonical in aliases.items()}


# A Malayalam word-final chillu turns back into its consonant before a suffix.
_CHILLU_BASES = dict(zip("\u0d7a\u0d7b\u0d7c\u0d7d\u0d7e\u0d7f", "\u0d23\u0d28\u0d30\u0d32\u0d33\u0d15"))


def _inflected_prefixes(aliases: Mapping[str, str]) -> dict[str, tuple[tuple[str, str], ...]]:
    """Indian-language aliases by first letter, longest first."""

    prefixes: dict[str, tuple[tuple[str, str], ...]] = {}
    for alias, canonical in sorted(
        (
            *aliases.items(),
            *(
                (alias[:-1] + _CHILLU_BASES[alias[-1]], canonical)
                for alias, canonical in aliases.items()
                if alias[-1] in _CHILLU_BASES
            ),
        ),
        key=lambda item: -len(item[0]),
    ):
        if not alias.isascii() and len(alias) >= 3:
            prefixes[alias[0]] = (*prefixes.get(alias[0], ()), (alias, canonical))
    return prefixes


# Topic search also reads the wider welfare vocabulary. Scheme names are matched without it,
# so a word inside a name is romanized rather than translated.
_NAME_ALIASES = _normalized_aliases(_DOMAIN_TERM_ALIASES)
_NORMALIZED_DOMAIN_TERM_ALIASES = {**_normalized_aliases(INDIC_TERM_ALIASES), **_NAME_ALIASES}
_NAME_PREFIXES = _inflected_prefixes(_NAME_ALIASES)
_INFLECTED_ALIAS_PREFIXES = _inflected_prefixes(_NORMALIZED_DOMAIN_TERM_ALIASES)

# Spoken shorthand that does not appear in official scheme names.
_TERM_EXPANSIONS: Mapping[str, tuple[str, ...]] = {
    "pm": ("pradhan", "mantri"),
    "cm": ("chief", "minister", "mukhyamantri"),
    "farmer": ("kisan",),
    "pmkisan": ("pradhan", "mantri", "kisan", "samman", "nidhi"),
    "pmay": ("pradhan", "mantri", "awas", "yojana"),
    "pmjay": ("pradhan", "mantri", "jan", "arogya", "yojana", "ayushman", "bharat"),
    "kcc": ("kisan", "credit", "card"),
}
_COMMON_SCHEME_NAMES: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"pm", "kisan"}), frozenset({"samman", "nidhi"})),
    (frozenset({"ayushman", "bharat"}), frozenset({"pradhan", "mantri", "jan", "arogya", "yojana"})),
    (frozenset({"mudra"}), frozenset({"pradhan", "mantri", "yojana"})),
)
# A name of this many words is a name even when all of them are common.
LONG_NAME_WORDS = 5
_BRACKETED_PATTERN = re.compile(r"[\(\[]([^()\[\]]*)[\)\]]")
# These words pick a section of a scheme and never identify the scheme itself.
_SECTION_TERMS = frozenset(
    {
        "amount",
        "application",
        "apply",
        "benefit",
        "criteria",
        "detail",
        "document",
        "eligibility",
        "eligible",
        "explain",
        "how",
        "qualify",
        "tell",
        "yojana",
        "yojna",
    }
)
_CHUNK_HEADER_PATTERN = re.compile(r"\A(?:[^\n]*\n){4}")
# Indian-language writers often space out the letters of "PM".
_SPACED_PM_PATTERN = re.compile(
    "पी\\s+एम|পি\\s+এম|பி\\s+எம்|పీ\\s+ఎం|પી\\s+એમ|പി\\s+എം|ਪੀ\\s+ਐਮ|ପି\\s+ଏମ"
)


# Grammar words, question words and polite verbs of the Indian languages. The dataset is
# English, so these only ever appear in queries.
_INDIC_STOPWORDS = frozenset(
    _normalized_text(word)
    for word in """
    का के की को में से पर ने है हैं था थे थी हो होता होती होते क्या कौन कौनसा कौनसी कैसे कैसा कब कहां कहाँ
    क्यों कितना कितनी कितने और या भी ही तो यह ये वह वो इस उस इन उन इसके इसकी इसका उसके उसकी मैं मुझे मेरा
    मेरी मेरे हम हमें हमारा आप आपको अपना अपनी लिए लिये बारे साथ वाली वाले वाला कोई कुछ सभी जो कि कृपया करें
    करे करो कीजिए कीजिये करना करता करती सकता सकती सकते हूं हूँ बताएं बताएँ बताइए बताइये बताओ बताना समझाएं
    समझाएँ समझाइए समझाओ व्याख्या वर्णन विवरण जानकारी दें दीजिए दीजिये दो देना चाहिए चाहता चाहती चाहते
    मिलता मिलती मिलते मिलेगा मिलेगी
    चा ची चे च्या ला ना मध्ये आहे आहेत काय कोण कोणती कोणते कोणता कसे कसा कधी कुठे किती आणि व किंवा मला
    माझा माझी माझे आम्हाला तुम्ही साठी बद्दल सांगा सांगावे समजावा समजावून स्पष्ट करा माहिती द्या द्यावी हवी
    हवे हवा पाहिजे मिळते मिळतात मिळेल करायचा करायची करायचे
    কী কি কে কোন কোনটি কীভাবে কিভাবে কখন কোথায় কেন কত আমি আমার আমাকে আমরা আপনি আপনার এই সেই ওই এটি এটা
    এর তার এবং ও বা জন্য সম্পর্কে বিষয়ে থেকে দিয়ে করে করুন করো করা করতে হয় হবে আছে পারি পারে পাব পাবো বলুন
    করব করবো করিব কৰিম বলো বলবেন ব্যাখ্যা বর্ণনা বিবরণ তথ্য দিন দাও চাই গুলো গুলি দয়া যা সব
    কেনেকৈ কেতিয়া কিমান মই মোৰ মোক আমি আপুনি আপোনাৰ ইয়াৰ তাৰ আৰু বাবে লাগে লাগিব পৰা কৰক কৰা কৰিব কওক
    কওঁক বৰ্ণনা দিয়ক অনুগ্ৰহ পাৰোঁ পাম
    என்ன எது எந்த எப்படி எப்போது எங்கே ஏன் எவ்வளவு யார் நான் என் எனக்கு எனது நாங்கள் நீங்கள் உங்கள் இந்த
    அந்த இது அது இதன் அதன் மற்றும் அல்லது பற்றி பற்றிய குறித்து குறித்த இருந்து ஆகும் உள்ள உள்ளது உள்ளன
    வேண்டும் முடியும் கிடைக்கும் விளக்கு விளக்கவும் விளக்குங்கள் விவரிக்கவும் சொல் சொல்லுங்கள் சொல்லவும்
    கூறு கூறுங்கள் கூறவும் தரவும் தாருங்கள் தகவல் செய்யவும் செய்யுங்கள் தயவுசெய்து தயவு
    ఏమిటి ఏమి ఏది ఎలా ఎప్పుడు ఎక్కడ ఎందుకు ఎంత ఎవరు నేను నా నాకు మేము మీరు మీ ఇది అది దీని దాని మరియు
    లేదా గురించి కోసం నుండి యొక్క ఉంది ఉన్నాయి అవుతుంది కావాలి చేయండి చెప్పండి వివరించండి వివరించు
    చేయాలి తెలియజేయండి తెలపండి ఇవ్వండి సమాచారం దయచేసి
    શું શુ કોણ કયો કયા કઈ કેવી કેમ ક્યારે ક્યાં કેટલો કેટલી કેટલા હું મારો મારી મારું મારા મને અમે તમે
    તમારા આ તે એ અને અથવા કે માટે વિશે થી માં છે હતું હોય શકું શકે જોઈએ કરો કરશો કરવી કહો જણાવો સમજાવો
    રીતે વર્ણન વ્યાખ્યા માહિતી આપો મળે મળશે કૃપા કરીને નો ની નું ના
    എന്ത് എന്താണ് എന്തെല്ലാം എന്തൊക്കെ ഏത് ഏതാണ് എങ്ങനെ എപ്പോൾ എവിടെ എന്തുകൊണ്ട് എത്ര ആര് ഞാൻ എന്റെ
    എനിക്ക് ഞങ്ങൾ നിങ്ങൾ ഇത് അത് ഇതിന്റെ അതിന്റെ കൂടാതെ അല്ലെങ്കിൽ കുറിച്ച് വേണ്ടി നിന്ന് ആണ് ഉണ്ട്
    ഉള്ള വേണം കഴിയും ലഭിക്കും വിശദീകരിക്കുക വിശദീകരിക്കൂ വിവരിക്കുക വിവരിക്കൂ പറയുക പറയൂ പറഞ്ഞുതരൂ തരൂ
    നൽകുക വിവരങ്ങൾ ദയവായി
    ਦਾ ਦੇ ਦੀ ਦੀਆਂ ਦਿਆਂ ਨੂੰ ਨੇ ਵਿੱਚ ਵਿਚ ਤੋਂ ਤੇ ਉੱਤੇ ਹੈ ਹਨ ਸੀ ਕੀ ਕੌਣ ਕਿਹੜਾ ਕਿਹੜੀ ਕਿਹੜੇ ਕਿਵੇਂ ਕਦੋਂ
    ਕਿੱਥੇ ਕਿਉਂ ਕਿੰਨਾ ਕਿੰਨੀ ਮੈਂ ਮੇਰਾ ਮੇਰੀ ਮੇਰੇ ਮੈਨੂੰ ਅਸੀਂ ਤੁਸੀਂ ਤੁਹਾਡਾ ਇਹ ਉਹ ਇਸ ਉਸ ਅਤੇ ਜਾਂ ਵੀ ਹੀ
    ਲਈ ਬਾਰੇ ਨਾਲ ਕਿਰਪਾ ਕਰਕੇ ਕਰੋ ਕਰਨ ਕਰਨਾ ਦੱਸੋ ਸਮਝਾਓ ਵਿਆਖਿਆ ਵਰਣਨ ਜਾਣਕਾਰੀ ਦਿਓ ਚਾਹੀਦਾ ਚਾਹੀਦੀ ਮਿਲਦਾ
    ਮਿਲਦੀ ਸਕਦਾ ਸਕਦੀ ਹਾਂ ਦੇਣੀ ਦੇਣਾ
    କଣ କିଏ କେଉଁ କେମିତି କିପରି କେବେ କେଉଁଠି କାହିଁକି କେତେ ମୁଁ ମୋ ମୋର ମୋତେ ଆମେ ଆପଣ ଆପଣଙ୍କ ଏହି ସେହି ଏହା ତାହା
    ଏହାର ଏବଂ କିମ୍ବା ପାଇଁ ବିଷୟରେ ସମ୍ପର୍କରେ ରୁ ରେ ଅଛି ଅଟେ ହେବ କରନ୍ତୁ କରିବା କୁହନ୍ତୁ ବୁଝାନ୍ତୁ ବର୍ଣ୍ଣନା
    କରିବେ ବ୍ୟାଖ୍ୟା ସୂଚନା ତଥ୍ୟ ଦିଅନ୍ତୁ ଦୟାକରି ଚାହୁଁଛି ମିଳିବ
    """.split()
)
# "Scheme" takes many endings, so these are matched as word beginnings.
_INDIC_SCHEME_WORDS = tuple(
    _normalized_text(stem)
    for stem in "योजन प्रकल्प যোজনা প্রকল্প প্ৰকল্প আঁচনি திட்ட పథక યોજના പദ്ധതി ਯੋਜਨਾ ଯୋଜନା".split()
)


def _is_indic_stopword(term: str) -> bool:
    return term in _INDIC_STOPWORDS or term.startswith(_INDIC_SCHEME_WORDS)


# The Indic Unicode blocks share the ISCII layout, so one table keyed by the offset
# inside a block romanizes all of them.
_INDIC_CONSONANTS = dict(
    zip(
        range(0x15, 0x3A),
        "k kh g gh n ch chh j jh n t th d dh n t th d dh n n p ph b bh m y r r l l l v sh sh s h".split(),
    )
)
_INDIC_VOWELS = dict(
    zip(range(0x05, 0x15), "a a i i u u ri li e e e ai o o o au".split())
)
_INDIC_VOWEL_SIGNS = dict(
    zip(range(0x3E, 0x4D), "a i i u u ri ri e e e ai o o o au".split())
)
# Nukta consonants and letters particular to one script.
_INDIC_EXTRA_LETTERS = {
    0x09CE: "t", 0x09DC: "r", 0x09DD: "rh", 0x09DF: "y", 0x09F0: "r", 0x09F1: "w",
    0x0A5C: "r", 0x0B5F: "y", 0x0B71: "w",
    0x0D7A: "n", 0x0D7B: "n", 0x0D7C: "r", 0x0D7D: "l", 0x0D7E: "l", 0x0D7F: "k",
}
_VIRAMAS = ("\u094d", "\u09cd", "\u0a4d", "\u0acd")
# Devanagari, Bengali, Gurmukhi and Gujarati leave the last inherent vowel unspoken.
_SCHWA_DROPPING_END = 0x0B00


def _romanized(term: str) -> str:
    """A rough Latin spelling, close enough for trigram matching of scheme names."""

    parts: list[str] = []
    pending_vowel = False
    joined = False
    doubled = False
    for character in term:
        code = ord(character)
        if not 0x0900 <= code < 0x0D80:
            continue
        offset = code & 0x7F
        consonant = _INDIC_EXTRA_LETTERS.get(code) or _INDIC_CONSONANTS.get(offset)
        if consonant:
            if pending_vowel:
                parts.append("a")
            if consonant == "v" and joined:
                consonant = "w"
            parts.append(consonant[0] + consonant if doubled else consonant)
            doubled = False
            # Khanda ta and chillus carry no vowel.
            pending_vowel = not (code == 0x09CE or 0x0D7A <= code <= 0x0D7F)
            joined = False
        elif code == 0x0A71:
            # Gurmukhi addak doubles the consonant after it.
            if pending_vowel:
                parts.append("a")
            pending_vowel, doubled = False, True
        elif offset == 0x4D:
            pending_vowel, joined = False, True
        elif offset in _INDIC_VOWEL_SIGNS:
            parts.append(_INDIC_VOWEL_SIGNS[offset])
            pending_vowel = joined = False
        elif offset in _INDIC_VOWELS:
            if pending_vowel:
                parts.append("a")
            parts.append(_INDIC_VOWELS[offset])
            pending_vowel = joined = False
        elif offset in (0x01, 0x02) or code == 0x0A70:
            if pending_vowel:
                parts.append("a")
            parts.append("n")
            pending_vowel = joined = False
    # It is still spoken after a cluster ending in r, y or w, as in "mitra" and "kendra".
    if pending_vowel and (
        ord(term[-1]) >= _SCHWA_DROPPING_END
        or len(parts) < 2
        or (term[-2:-1] in _VIRAMAS and parts[-1] in {"r", "y", "v", "w"})
    ):
        parts.append("a")
    return "".join(parts)


# Words that mean farmer in topic search but spell "Kisan" inside a scheme name.
_KISAN_AS_FARMER = tuple(_normalized_text(word) for word in ("किसान", "ਕਿਸਾਨ"))


def _latin_name_query(query: str) -> str | None:
    """The query as a scheme name would spell it, or None if nothing changes."""

    if query.isascii():
        return None
    terms = query_terms(query, for_name=True)
    latin = [term if term.isascii() else _romanized(term) for term in terms]
    # A bare "farmer" is a topic, so it becomes "kisan" only beside another name word.
    if ("pm" in terms or latin != list(terms)) and any(
        word.startswith(_KISAN_AS_FARMER) for word in _unicode_terms(query)
    ):
        latin = ["kisan" if term == "farmer" else term for term in latin]
    if latin == list(terms):
        return None
    return " ".join(latin)


def _unicode_terms(value: str) -> tuple[str, ...]:
    terms: list[str] = []
    current: list[str] = []
    for character in _normalized_text(value):
        if unicodedata.category(character)[0] in {"L", "M", "N"}:
            current.append(character)
        elif current:
            terms.append("".join(current))
            current = []
    if current:
        terms.append("".join(current))
    return tuple(terms)


def _english_stem(term: str) -> str:
    """Harman S-stemmer: merge plurals without the errors of aggressive stemming."""

    if len(term) <= 3 or not term.isalpha() or term.endswith(("ss", "us", "is")):
        return term
    if term.endswith("ies") and not term.endswith(("eies", "aies")):
        return f"{term[:-3]}y"
    if term.endswith(("sses", "shes", "ches", "xes", "zes")):
        return term[:-2]
    if term.endswith("es") and not term.endswith(("aes", "ees", "oes")):
        return term[:-1]
    if term.endswith("s"):
        return term[:-1]
    return term


@lru_cache(maxsize=200_000)
def _canonical_term(raw_term: str, for_name: bool = False) -> str:
    aliases = _NAME_ALIASES if for_name else _NORMALIZED_DOMAIN_TERM_ALIASES
    aliased = aliases.get(raw_term)
    if aliased is not None:
        return aliased
    if raw_term.isascii():
        stemmed = _english_stem(raw_term)
        return aliases.get(stemmed, stemmed)
    # Indian languages inflect with suffixes, so a known stem can start a longer word.
    prefixes = _NAME_PREFIXES if for_name else _INFLECTED_ALIAS_PREFIXES
    for alias, canonical in prefixes.get(raw_term[0], ()):
        if raw_term.startswith(alias):
            return canonical
    return raw_term


def index_terms(value: str, *, for_name: bool = False) -> tuple[str, ...]:
    """Tokens with repeats preserved, which BM25 needs for term frequency."""

    if not value.isascii():
        value = _SPACED_PM_PATTERN.sub(" pm ", value)
    terms = (
        _canonical_term(raw_term, for_name)
        for raw_term in _unicode_terms(value)
        if raw_term.isascii() or not _is_indic_stopword(raw_term)
    )
    return tuple(
        term for term in terms if len(term) >= 2 and term not in _ENGLISH_STOPWORDS
    )


def query_terms(value: str, *, for_name: bool = False) -> tuple[str, ...]:
    return tuple(dict.fromkeys(index_terms(value, for_name=for_name)))


def _expansion_terms(terms: Iterable[str]) -> tuple[str, ...]:
    term_set = set(terms)
    expansions: list[str] = []
    for term in term_set:
        expansions.extend(_TERM_EXPANSIONS.get(term, ()))
    for short_name, full_name in _COMMON_SCHEME_NAMES:
        if short_name <= term_set:
            expansions.extend(sorted(full_name))
    return tuple(dict.fromkeys(item for item in expansions if item not in term_set))


@lru_cache(maxsize=200_000)
def _word_trigrams(term: str) -> frozenset[str]:
    """Padded so the start and end of a word count, as in PostgreSQL pg_trgm."""

    padded = f" {term} "
    return frozenset(padded[index : index + 3] for index in range(len(padded) - 2))


def _word_similarity(first: str, second: str) -> float:
    first_trigrams = _word_trigrams(first)
    second_trigrams = _word_trigrams(second)
    return len(first_trigrams & second_trigrams) / len(first_trigrams | second_trigrams)


@lru_cache(maxsize=16_384)
def _metadata_values(value: MetadataValue | None) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        return ()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return tuple(parsed)
    return (value,)


@lru_cache(maxsize=4_096)
def _normalized_values(value: MetadataValue | None) -> frozenset[str]:
    return frozenset(_normalized_text(item) for item in _metadata_values(value))


@lru_cache(maxsize=8_192)
def _topic_text_terms(text: str) -> frozenset[str]:
    return frozenset(query_terms(text))


@dataclass(frozen=True)
class SearchFilters:
    states: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    include_inactive: bool = False
    topic_terms: tuple[str, ...] = ()

    @property
    def narrows_results(self) -> bool:
        return bool(self.states or self.categories or self.topic_terms)

    def matches(self, metadata: Mapping[str, MetadataValue]) -> bool:
        publication_status = str(metadata.get("publication_status", "unknown"))
        if not self.include_inactive and publication_status.casefold() == "inactive":
            return False

        requested_states = {
            _normalized_text(value) for value in self.states if value.strip()
        }
        if requested_states:
            available_states = _normalized_values(metadata.get("states"))
            if "all" not in available_states and not requested_states & available_states:
                return False

        requested_categories = {
            _normalized_text(value) for value in self.categories if value.strip()
        }
        if requested_categories and not requested_categories & _normalized_values(
            metadata.get("categories")
        ):
            return False
        if self.topic_terms:
            topic_text = " ".join(
                (
                    str(metadata.get("name", "")),
                    *sorted(_normalized_values(metadata.get("categories"))),
                    *_metadata_values(metadata.get("tags")),
                )
            )
            if not _topic_text_terms(topic_text).intersection(self.topic_terms):
                return False
        return True


@dataclass(frozen=True)
class VectorCandidate:
    page_content: str
    metadata: Mapping[str, MetadataValue]
    relevance_score: float


@dataclass(frozen=True)
class LexicalMatch:
    chunk: SchemeChunk
    score: float


@dataclass(frozen=True)
class RetrievalEvidence:
    scheme_id: str
    scheme_name: str
    section: str
    supporting_text: str
    source_url: str
    last_verified_at: str
    publication_status: str
    source_status: str
    applicable_states: tuple[str, ...]
    categories: tuple[str, ...]
    lexical_score: float
    vector_score: float
    reranker_score: float
    required_documents: tuple[str, ...] = ()
    confidence: float = 0.0
    myscheme_url: str = ""
    reference_url: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "scheme_id": self.scheme_id,
            "scheme_name": self.scheme_name,
            "section": self.section,
            "supporting_text": self.supporting_text,
            "source_url": self.source_url or None,
            "myscheme_url": self.myscheme_url or None,
            "reference_url": self.reference_url or None,
            "last_verified_at": self.last_verified_at or None,
            "publication_status": self.publication_status,
            "source_status": self.source_status,
            "applicable_states": list(self.applicable_states),
            "categories": list(self.categories),
            "required_documents": list(self.required_documents),
            "scores": {
                "lexical": self.lexical_score,
                "vector": self.vector_score,
                "reranker": self.reranker_score,
                "confidence": self.confidence,
            },
        }


@dataclass(frozen=True)
class SearchResponse:
    query: str
    normalized_terms: tuple[str, ...]
    evidence: tuple[RetrievalEvidence, ...]
    rejected: bool
    rejection_reason: str | None
    vector_degraded: bool
    reranker_degraded: bool = False

    def to_tool_payload(self) -> dict[str, object]:
        return {
            "query": self.query,
            "normalized_terms": list(self.normalized_terms),
            "rejected": self.rejected,
            "rejection_reason": self.rejection_reason,
            "vector_degraded": self.vector_degraded,
            "reranker_degraded": self.reranker_degraded,
            "evidence": [item.to_dict() for item in self.evidence],
        }


def _chunk_body(page_content: str) -> str:
    return _CHUNK_HEADER_PATTERN.sub("", page_content, count=1)


def _lexical_document(chunk: SchemeChunk) -> str:
    """Weight the fields a citizen is most likely to name, as in BM25F."""

    name = str(chunk.metadata.get("name", ""))
    tags = " ".join(_metadata_values(chunk.metadata.get("tags")))
    categories = " ".join(_metadata_values(chunk.metadata.get("categories")))
    return " ".join(
        (
            *[name] * SCHEME_NAME_FIELD_WEIGHT,
            *[tags] * SCHEME_TAG_FIELD_WEIGHT,
            categories,
            _chunk_body(chunk.page_content),
        )
    )


class LexicalIndex:
    """Small in-process BM25 index over the canonical section chunks."""

    def __init__(self, chunks: Sequence[SchemeChunk]) -> None:
        if not chunks:
            raise ValueError("lexical index requires at least one chunk")
        self._chunks = tuple(chunks)
        document_lengths = array("i")
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for document_index, chunk in enumerate(self._chunks):
            frequencies = Counter(index_terms(_lexical_document(chunk)))
            document_length = sum(frequencies.values())
            document_lengths.append(max(document_length, 1))
            for term, frequency in frequencies.items():
                postings[term].append((document_index, frequency))

        self._postings = dict(postings)
        average_length = sum(document_lengths) / len(document_lengths)
        self._length_norms = array(
            "d",
            (
                BM25_K1 * (1 - BM25_B + BM25_B * (length / average_length))
                for length in document_lengths
            ),
        )

    def inverse_document_frequency(self, term: str) -> float:
        document_count = len(self._chunks)
        document_frequency = len(self._postings.get(term, ()))
        return math.log(
            1 + (document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

    def search(
        self,
        terms: Sequence[str],
        *,
        filters: SearchFilters,
        limit: int,
    ) -> tuple[LexicalMatch, ...]:
        if not terms or limit < 1:
            return ()

        scores: dict[int, float] = defaultdict(float)
        allowed: dict[int, bool] = {}
        for term in dict.fromkeys(terms):
            matches = self._postings.get(term, ())
            if not matches:
                continue
            inverse_document_frequency = self.inverse_document_frequency(term)
            for document_index, frequency in matches:
                is_allowed = allowed.get(document_index)
                if is_allowed is None:
                    is_allowed = filters.matches(self._chunks[document_index].metadata)
                    allowed[document_index] = is_allowed
                if not is_allowed:
                    continue
                denominator = frequency + self._length_norms[document_index]
                scores[document_index] += inverse_document_frequency * (
                    frequency * (BM25_K1 + 1) / denominator
                )

        ordered = heapq.nsmallest(
            limit,
            scores.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].document_id),
        )
        return tuple(
            LexicalMatch(chunk=self._chunks[index], score=score)
            for index, score in ordered
        )


@dataclass(frozen=True)
class SchemeNameMatch:
    scheme_id: str
    scheme_name: str
    score: float


def _merged_name_matches(
    first: Iterable[SchemeNameMatch],
    second: Iterable[SchemeNameMatch],
) -> list[SchemeNameMatch]:
    """Each scheme once with its higher score, best first."""

    best: dict[str, SchemeNameMatch] = {}
    for item in (*first, *second):
        if item.scheme_id not in best or item.score > best[item.scheme_id].score:
            best[item.scheme_id] = item
    return sorted(best.values(), key=lambda item: (-item.score, item.scheme_id))


class SchemeNameIndex:
    """Find schemes a query names, weighting rare words such as Kanyashree."""

    def __init__(self, names: Mapping[str, str]) -> None:
        self._names = dict(names)
        self._terms = {
            scheme_id: frozenset(query_terms(name))
            for scheme_id, name in self._names.items()
        }
        self._postings: dict[str, list[str]] = defaultdict(list)
        for scheme_id, terms in self._terms.items():
            for term in terms:
                self._postings[term].append(scheme_id)
        scheme_count = max(len(self._names), 1)
        self._default_weight = math.log(1 + scheme_count)
        self._weights = {
            term: math.log(1 + scheme_count / len(scheme_ids))
            for term, scheme_ids in self._postings.items()
        }
        self._trigram_postings: dict[str, list[str]] = defaultdict(list)
        scheme_trigrams: dict[str, set[str]] = {}
        for scheme_id, terms in self._terms.items():
            scheme_trigrams[scheme_id] = {
                trigram
                for term in terms - _SECTION_TERMS
                for trigram in _word_trigrams(term)
            }
            for trigram in scheme_trigrams[scheme_id]:
                self._trigram_postings[trigram].append(scheme_id)
        self._trigram_weights = {
            trigram: math.log(1 + scheme_count / len(scheme_ids))
            for trigram, scheme_ids in self._trigram_postings.items()
        }
        self._trigram_norms = {
            scheme_id: math.sqrt(sum(self._trigram_weights[item] ** 2 for item in trigrams))
            for scheme_id, trigrams in scheme_trigrams.items()
        }
        self._build_phrases()

    def _build_phrases(self) -> None:
        """Full names and bracketed short names, keyed by their words; None if shared."""

        full: dict[tuple[str, ...], set[str]] = defaultdict(set)
        short: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for scheme_id, name in self._names.items():
            full[_unicode_terms(name)].add(scheme_id)
            for inner in _BRACKETED_PATTERN.findall(name):
                words = _unicode_terms(inner)
                # "SVANidhi" is a short name; "Gujarat" and "SHE" are not safe to read as one.
                if any(sum(map(str.isupper, word)) >= 2 for word in inner.split()) and (
                    len(words) > 1 or len(inner.strip()) >= 5
                ):
                    short[words].add(scheme_id)
        # A short name many schemes carry is a board or a state, not a name.
        unique_short = {words: ids for words, ids in short.items() if len(ids) == 1}
        self._phrases = {
            words: next(iter(ids)) if len(ids) == 1 else None
            for words, ids in {**unique_short, **full}.items()
            # Common topic words alone, such as "Education Loan", describe a need.
            if len(words) >= LONG_NAME_WORDS
            or any(
                0 < len(self._postings.get(term, ())) <= TRIGRAM_RARE_TERM_SCHEMES
                for term in query_terms(" ".join(words))
            )
        }
        self._longest_phrase = max(map(len, self._phrases), default=0)

    def phrase_match(self, query: str) -> SchemeNameMatch | None:
        """The scheme whose whole name the query contains, taking the longest name."""

        words = _unicode_terms(query)
        for length in range(min(self._longest_phrase, len(words)), 0, -1):
            found = {
                self._phrases[phrase]
                for start in range(len(words) - length + 1)
                if (phrase := words[start : start + length]) in self._phrases
            }
            if found:
                scheme_id = found.pop()
                if found or scheme_id is None:
                    return None
                return SchemeNameMatch(scheme_id, self._names[scheme_id], 1.0)
        return None

    def _weight(self, terms: Iterable[str]) -> float:
        return sum(self._weights.get(term, self._default_weight) for term in terms)

    def match(self, query: str, *, limit: int = 10) -> tuple[SchemeNameMatch, ...]:
        """Match the query as written, then its Latin spelling if that did not settle it."""

        matches = self._match(query)
        if not matches or matches[0].score < CONFIDENT_NAME_SCORE:
            latin_query = _latin_name_query(query)
            if latin_query:
                matches = _merged_name_matches(
                    matches, self._match(latin_query, romanized=True)
                )
        named = self.phrase_match(query)
        if named:
            matches = [named, *(item for item in matches if item.scheme_id != named.scheme_id)]
        return tuple(matches[:limit])

    def _match(self, query: str, *, romanized: bool = False) -> list[SchemeNameMatch]:
        """Exact words first; trigrams only rescue a query they did not settle."""

        matches = self._word_matches(query)
        if not matches or matches[0].score < CONFIDENT_NAME_SCORE:
            matches = _merged_name_matches(
                matches, self._misspelled_matches(query, romanized=romanized)
            )
        return matches

    def _is_misspelling_of(
        self,
        terms: Iterable[str],
        scheme_id: str,
        word_floor: float = TRIGRAM_WORD_FLOOR,
        *,
        same_initial: bool = False,
    ) -> bool:
        """Every word resembles the name, and at least one is not spelled as it is there."""

        name_terms = self._terms[scheme_id] - _SECTION_TERMS
        closest = [
            max(
                (
                    _word_similarity(term, name_term)
                    for name_term in name_terms
                    if not same_initial or term[0] == name_term[0]
                ),
                default=0.0,
            )
            for term in terms
        ]
        return word_floor <= min(closest) < 1.0

    def _misspelled_matches(
        self,
        query: str,
        *,
        romanized: bool = False,
    ) -> list[SchemeNameMatch]:
        """Rank names by IDF-weighted trigram cosine, which survives spelling changes."""

        terms = set(query_terms(query, for_name=True)) - _SECTION_TERMS - {"pm", "cm"}
        # A misspelling is missing from the names or looks like a rare one, as "krushak"
        # does. "old age pension" uses common words and must not become a named scheme.
        if not any(
            len(self._postings.get(term, ())) <= TRIGRAM_RARE_TERM_SCHEMES for term in terms
        ):
            return []
        # A lone short word ("sad") is inside too many names to say which one was meant.
        lone = len(terms) == 1
        if lone and len(next(iter(terms))) < TRIGRAM_LONE_WORD_LENGTH:
            return []
        word_floor = TRIGRAM_LONE_WORD_FLOOR if lone else TRIGRAM_WORD_FLOOR
        query_trigrams = {trigram for term in terms for trigram in _word_trigrams(term)}
        query_norm = math.sqrt(
            sum(
                self._trigram_weights.get(trigram, self._default_weight) ** 2
                for trigram in query_trigrams
            )
        )
        overlaps: Counter[str] = Counter()
        for trigram in query_trigrams:
            for scheme_id in self._trigram_postings.get(trigram, ()):
                overlaps[scheme_id] += self._trigram_weights[trigram] ** 2

        matches: list[SchemeNameMatch] = []
        for scheme_id, overlap in overlaps.items():
            similarity = overlap / (query_norm * self._trigram_norms[scheme_id])
            if similarity >= TRIGRAM_MATCH_THRESHOLD and self._is_misspelling_of(
                # English typos keep the first letter; "night" is not "bright".
                terms, scheme_id, word_floor, same_initial=not romanized
            ):
                # A match past the threshold is as trustworthy as a confident word match.
                rescaled = (similarity - TRIGRAM_MATCH_THRESHOLD) / (1 - TRIGRAM_MATCH_THRESHOLD)
                score = CONFIDENT_NAME_SCORE + (1 - CONFIDENT_NAME_SCORE) * rescaled
                matches.append(
                    SchemeNameMatch(scheme_id, self._names[scheme_id], round(score, 6))
                )
        return matches

    def _word_matches(self, query: str) -> list[SchemeNameMatch]:
        terms = query_terms(query, for_name=True)
        core_terms = {
            *(term for term in terms if term not in _SECTION_TERMS),
            *(item for term in terms for item in _TERM_EXPANSIONS.get(term, ())),
        }
        core_terms -= {"pm", "cm"}
        if not core_terms:
            return []
        supporting_terms = core_terms.union(_expansion_terms(terms))
        candidates: set[str] = set()
        for term in core_terms:
            candidates.update(self._postings.get(term, ()))

        core_weight = self._weight(core_terms)
        matches: list[SchemeNameMatch] = []
        for scheme_id in candidates:
            name_terms = self._terms[scheme_id]
            query_coverage = self._weight(core_terms & name_terms) / core_weight
            name_coverage = self._weight(supporting_terms & name_terms) / self._weight(name_terms)
            if query_coverage + name_coverage == 0:
                continue
            score = 2 * query_coverage * name_coverage / (query_coverage + name_coverage)
            if score >= MIN_NAME_SCORE:
                matches.append(
                    SchemeNameMatch(scheme_id, self._names[scheme_id], round(score, 6))
                )
        matches.sort(key=lambda item: (-item.score, item.scheme_id))
        return matches


VectorSearch =Callable[[str, int], Sequence[VectorCandidate]]
Reranker = Callable[[str, Sequence[str]], Sequence[float]]


def _candidate_key(
    page_content: str,
    metadata: Mapping[str, MetadataValue],
) -> tuple[str, str, int, str]:
    chunk_index = metadata.get("chunk_index", 0)
    return (
        str(metadata.get("scheme_id", "")),
        str(metadata.get("section", "")),
        int(chunk_index) if isinstance(chunk_index, int) else 0,
        page_content,
    )


def _english_terms(terms: Sequence[str]) -> Sequence[str]:
    """Untranslated words cannot occur in the English records, so they would only dilute a match."""

    translated = [term for term in terms if term.isascii()]
    # One known word is too little to tell a real question from an off-topic sentence.
    return translated if len(translated) >= 2 else terms


def _english_query(query: str, terms: Sequence[str]) -> str:
    """English-only models read non-Latin text through its aliases."""

    return query if query.isascii() else " ".join(_english_terms(terms))


def _bounded_score(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


@dataclass
class _Candidate:
    page_content: str
    metadata: Mapping[str, MetadataValue]
    lexical_raw: float = 0.0
    lexical_rank: int | None = None
    profile_rank: int | None = None
    vector_score: float = 0.0
    vector_rank: int | None = None
    rerank_rank: int | None = None
    alternative_score: float = 0.0

    @property
    def fused_score(self) -> float:
        score = sum(
            1 / (RRF_K + rank)
            for rank in (self.lexical_rank, self.vector_rank)
            if rank is not None
        )
        if self.rerank_rank is not None:
            score += RERANK_WEIGHT / (RRF_K + self.rerank_rank)
        return score + self.alternative_score

    @property
    def profile_score(self) -> float:
        """Strength of the scheme as a whole, which never reorders its passages."""

        return 1 / (RRF_K + self.profile_rank) if self.profile_rank is not None else 0.0


@lru_cache(maxsize=TERM_CACHE_PASSAGES)
def _passage_terms(name: str, tags: str, categories: str, page_content: str) -> frozenset[str]:
    """Only passages that become candidates are tokenized, and the common ones once."""

    return frozenset(
        index_terms(
            " ".join(
                (
                    name,
                    " ".join(_metadata_values(tags)),
                    " ".join(_metadata_values(categories)),
                    _chunk_body(page_content),
                )
            )
        )
    )


def _candidate_terms(candidate: _Candidate) -> frozenset[str]:
    return _passage_terms(
        str(candidate.metadata.get("name", "")),
        candidate.metadata.get("tags"),
        candidate.metadata.get("categories"),
        candidate.page_content,
    )


_LINK_PATTERN = re.compile(r"https?://[^\s<>\"\]|]+", re.IGNORECASE)


def _government_link(text: str) -> str:
    """First government link written in the passage; it is not a verified source."""

    for match in _LINK_PATTERN.finditer(text):
        link = match.group().rstrip(".,;:!?)([{}'*_`\u2019\u201d")
        try:
            parsed = urlparse(link)
        except ValueError:
            continue
        host = parsed.hostname or ""
        # A backslash or "@" makes browsers and urlparse disagree about the host.
        if "@" in parsed.netloc or not re.fullmatch(r"[a-z0-9.:-]+", parsed.netloc, re.IGNORECASE):
            continue
        if host == "myscheme.gov.in" or host.endswith(".myscheme.gov.in"):
            continue
        if host in {"gov.in", "nic.in"} or host.endswith((".gov.in", ".nic.in")):
            return link
    return ""


def _myscheme_url(metadata: Mapping[str, MetadataValue]) -> str:
    slug = str(metadata.get("slug", ""))
    if metadata.get("slug_collision_review_required") or not re.fullmatch(r"[a-z0-9-]+", slug):
        return ""
    return f"https://www.myscheme.gov.in/schemes/{slug}"


def _evidence(
    page_content: str,
    metadata: Mapping[str, MetadataValue],
    *,
    lexical_score: float = 0.0,
    vector_score: float = 0.0,
    reranker_score: float = 0.0,
    confidence: float = 0.0,
) -> RetrievalEvidence:
    return RetrievalEvidence(
        scheme_id=str(metadata.get("scheme_id", "")),
        scheme_name=str(metadata.get("name", "")),
        section=str(metadata.get("section", "unknown")),
        supporting_text=page_content,
        source_url=str(metadata.get("source_url", "")),
        last_verified_at=str(metadata.get("last_verified_at", "")),
        publication_status=str(metadata.get("publication_status", "unknown")),
        source_status=str(metadata.get("source_status", "unverified")),
        applicable_states=_metadata_values(metadata.get("states")),
        categories=_metadata_values(metadata.get("categories")),
        lexical_score=round(lexical_score, 6),
        vector_score=round(vector_score, 6),
        reranker_score=round(reranker_score, 6),
        required_documents=_metadata_values(metadata.get("required_documents")),
        confidence=round(confidence, 6),
        myscheme_url=_myscheme_url(metadata),
        reference_url=_government_link(page_content),
    )


class SchemeSearchService:
    """Hybrid search: BM25 and vector rankings merged with Reciprocal Rank Fusion."""

    def __init__(
        self,
        chunks: Sequence[SchemeChunk],
        *,
        vector_search: VectorSearch | None = None,
        reranker: Reranker | None = None,
        multilingual_vectors: bool = False,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    ) -> None:
        if not 0 < min_confidence <= 1:
            raise ValueError("min_confidence must be greater than zero and at most one")
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be positive")
        self._lexical_index = LexicalIndex(chunks)
        # One short document per scheme, so a long FAQ passage cannot outrank what a scheme is for.
        self._profile_index = LexicalIndex(
            [chunk for chunk in chunks if chunk.metadata.get("section") == "overview"] or chunks
        )
        self._vector_search = vector_search
        self._reranker = reranker
        self._multilingual_vectors = multilingual_vectors
        self._vector_noise_floor = E5_VECTOR_NOISE_FLOOR if multilingual_vectors else VECTOR_NOISE_FLOOR
        self._vector_full_match = E5_VECTOR_FULL_MATCH if multilingual_vectors else VECTOR_FULL_MATCH
        self._min_confidence = min_confidence
        self._candidate_limit = candidate_limit
        self._chunks_by_scheme: dict[str, list[SchemeChunk]] = defaultdict(list)
        for chunk in chunks:
            self._chunks_by_scheme[str(chunk.metadata.get("scheme_id", ""))].append(chunk)
        self._name_index = SchemeNameIndex(
            {
                scheme_id: str(scheme_chunks[0].metadata.get("name", ""))
                for scheme_id, scheme_chunks in self._chunks_by_scheme.items()
            }
        )

    def scheme_name_match(self, query: str) -> SchemeNameMatch | None:
        """Return the scheme a message clearly names, if any."""

        matches = self._name_index.match(query, limit=1)
        if matches and matches[0].score >= CONFIDENT_NAME_SCORE:
            return matches[0]
        return None

    def names_scheme_in_full(self, query: str) -> bool:
        return self._name_index.phrase_match(query) is not None

    def scheme_evidence(
        self,
        scheme_id: str,
        *,
        sections: Sequence[str],
        per_section: int = 3,
    ) -> tuple[RetrievalEvidence, ...]:
        """Load sections by identity so a rule never depends on what ranked highly."""

        selected: list[RetrievalEvidence] = []
        scheme_chunks = self._chunks_by_scheme.get(scheme_id, ())
        for section in sections:
            section_chunks = [
                chunk for chunk in scheme_chunks if chunk.metadata.get("section") == section
            ]
            selected.extend(
                _evidence(chunk.page_content, chunk.metadata)
                for chunk in section_chunks[:per_section]
            )
        return tuple(selected)

    def _section_chunk(
        self,
        scheme_id: str,
        section: str,
    ) -> SchemeChunk | None:
        return next(
            (
                chunk
                for chunk in self._chunks_by_scheme.get(scheme_id, ())
                if chunk.metadata.get("section") == section
            ),
            None,
        )

    def _term_weights(self, terms: Sequence[str]) -> dict[str, float]:
        return {
            term: self._lexical_index.inverse_document_frequency(term)
            for term in _english_terms(terms)
        }

    @staticmethod
    def _coverage(weights: Mapping[str, float], candidate: _Candidate) -> float:
        """Share of the query's information content that this chunk contains."""

        total_weight = sum(weights.values())
        if total_weight <= 0:
            return 0.0
        chunk_terms = _candidate_terms(candidate)
        return sum(weight for term, weight in weights.items() if term in chunk_terms) / total_weight

    def _lacks_key_term(
        self,
        terms: Sequence[str],
        candidates: Iterable[_Candidate],
    ) -> bool:
        """True if no passage of the scheme has the query's rarest word known to the data."""

        known = [
            term
            for term in terms
            if term not in _SECTION_TERMS and term in self._lexical_index._postings
        ]
        if not known:
            return False
        key_term = max(known, key=self._lexical_index.inverse_document_frequency)
        return not any(key_term in _candidate_terms(candidate) for candidate in candidates)

    def _vector_candidates(
        self,
        query: str,
        terms: Sequence[str],
        filters: SearchFilters,
    ) -> tuple[Sequence[VectorCandidate], bool]:
        if self._vector_search is None:
            return (), False
        vector_query = query if self._multilingual_vectors else _english_query(query, terms)
        fetch_limit = self._candidate_limit
        if filters.narrows_results:
            fetch_limit *= FILTERED_VECTOR_OVERSAMPLE
        try:
            return self._vector_search(vector_query, fetch_limit), False
        except Exception:
            return (), True

    def _rerank(
        self,
        query: str,
        terms: Sequence[str],
        candidates: Iterable[_Candidate],
    ) -> bool:
        """Rank the strongest candidates by content; return True if the reranker failed."""

        if self._reranker is None:
            return False
        pool = sorted(
            candidates,
            key=lambda item: -(item.fused_score + item.profile_score),
        )[:RERANK_CANDIDATE_LIMIT]
        try:
            scores = self._reranker(
                _english_query(query, terms),
                [candidate.page_content for candidate in pool],
            )
            if len(scores) != len(pool):
                raise ValueError("reranker must return one score per passage")
        except Exception:
            return True
        order = sorted(range(len(pool)), key=lambda index: -float(scores[index]))
        for rank, index in enumerate(order, start=1):
            pool[index].rerank_rank = rank
        return False

    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = DEFAULT_RESULT_LIMIT,
        alternative_queries: Sequence[str] = (),
    ) -> SearchResponse:
        normalized_query = query.strip()
        terms = query_terms(normalized_query)
        selected_filters = filters or SearchFilters()
        alternatives = [
            (text, alternative_terms)
            for text in dict.fromkeys(item.strip() for item in alternative_queries)
            if text != normalized_query and (alternative_terms := query_terms(text))
        ][:MAX_ALTERNATIVE_QUERIES]
        if not normalized_query or not (terms or alternatives) or limit < 1:
            return SearchResponse(
                query=normalized_query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="query_has_no_searchable_terms",
                vector_degraded=False,
            )

        searched_terms = (*terms, *_expansion_terms(terms))
        candidates: dict[tuple[str, str, int, str], _Candidate] = {}
        lexical_matches = self._lexical_index.search(
            searched_terms,
            filters=selected_filters,
            limit=self._candidate_limit,
        )
        for rank, match in enumerate(lexical_matches, start=1):
            key = _candidate_key(match.chunk.page_content, match.chunk.metadata)
            candidates[key] = _Candidate(
                page_content=match.chunk.page_content,
                metadata=match.chunk.metadata,
                lexical_raw=match.score,
                lexical_rank=rank,
            )

        profile_matches = self._profile_index.search(
            searched_terms,
            filters=selected_filters,
            limit=self._candidate_limit,
        )
        for rank, match in enumerate(profile_matches, start=1):
            key = _candidate_key(match.chunk.page_content, match.chunk.metadata)
            candidate = candidates.setdefault(
                key,
                _Candidate(page_content=match.chunk.page_content, metadata=match.chunk.metadata),
            )
            candidate.profile_rank = rank

        vector_degraded = False

        def add_vector_ranking(text: str, text_terms: Sequence[str], weight: float | None) -> None:
            nonlocal vector_degraded
            matches, degraded = self._vector_candidates(text, text_terms, selected_filters)
            vector_degraded = vector_degraded or degraded
            vector_rank = 0
            for match in matches:
                if (
                    not match.page_content.strip()
                    or not str(match.metadata.get("scheme_id", "")).strip()
                    or not str(match.metadata.get("name", "")).strip()
                    or not str(match.metadata.get("section", "")).strip()
                ):
                    vector_degraded = True
                    continue
                if not selected_filters.matches(match.metadata):
                    continue
                vector_rank += 1
                key = _candidate_key(match.page_content, match.metadata)
                candidate = candidates.setdefault(
                    key,
                    _Candidate(page_content=match.page_content, metadata=match.metadata),
                )
                candidate.vector_score = max(
                    candidate.vector_score,
                    _bounded_score(match.relevance_score),
                )
                if weight is None:
                    candidate.vector_rank = vector_rank
                else:
                    candidate.alternative_score += weight / (RRF_K + vector_rank)

        if terms:
            add_vector_ranking(normalized_query, terms, None)
        for text, alternative_terms in alternatives:
            lexical = self._lexical_index.search(
                (*alternative_terms, *_expansion_terms(alternative_terms)),
                filters=selected_filters,
                limit=self._candidate_limit,
            )
            for rank, match in enumerate(lexical, start=1):
                key = _candidate_key(match.chunk.page_content, match.chunk.metadata)
                candidate = candidates.setdefault(
                    key,
                    _Candidate(page_content=match.chunk.page_content, metadata=match.chunk.metadata),
                )
                candidate.lexical_raw = max(candidate.lexical_raw, match.score)
                candidate.alternative_score += ALTERNATIVE_QUERY_WEIGHT / (RRF_K + rank)
            add_vector_ranking(text, alternative_terms, ALTERNATIVE_QUERY_WEIGHT)

        requested_section = self._requested_section(set(terms))
        name_scores: dict[str, float] = {}
        name_boosts: dict[str, float] = {}
        name_matches = self._name_index.match(normalized_query)
        if alternatives:
            best_alternative = max(
                (self._name_index.match(text) for text, _ in alternatives),
                key=lambda matches: matches[0].score if matches else 0.0,
            )
            name_matches = tuple(_merged_name_matches(name_matches, best_alternative))
        for rank, match in enumerate(name_matches, start=1):
            representative = self._section_chunk(match.scheme_id, requested_section)
            representative = representative or self._section_chunk(match.scheme_id, "overview")
            if representative is None or not selected_filters.matches(representative.metadata):
                continue
            name_scores[match.scheme_id] = match.score
            name_boosts[match.scheme_id] = NAME_MATCH_WEIGHT * match.score / (RRF_K + rank)
            key = _candidate_key(representative.page_content, representative.metadata)
            candidates.setdefault(
                key,
                _Candidate(
                    page_content=representative.page_content,
                    metadata=representative.metadata,
                ),
            )

        if not candidates:
            return SearchResponse(
                query=normalized_query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="no_candidates",
                vector_degraded=vector_degraded,
            )

        reranker_degraded = self._rerank(normalized_query, terms, candidates.values())
        response = self._ranked_response(
            normalized_query,
            terms,
            candidates.values(),
            name_scores=name_scores,
            name_boosts=name_boosts,
            requested_section=requested_section,
            state_known=bool(selected_filters.states),
            limit=limit,
            vector_degraded=vector_degraded,
            alternative_terms=[alternative_terms for _, alternative_terms in alternatives],
        )
        return replace(response, reranker_degraded=reranker_degraded)

    def _ranked_response(
        self,
        query: str,
        terms: tuple[str, ...],
        candidates: Iterable[_Candidate],
        *,
        name_scores: Mapping[str, float],
        name_boosts: Mapping[str, float],
        requested_section: str,
        state_known: bool,
        limit: int,
        vector_degraded: bool,
        alternative_terms: Sequence[Sequence[str]] = (),
    ) -> SearchResponse:
        term_weights = [self._term_weights(item) for item in (terms, *alternative_terms)]
        by_candidates: dict[str, list[_Candidate]] = defaultdict(list)
        vector_active = self._vector_search is not None and not vector_degraded
        by_scheme: dict[str, list[RetrievalEvidence]] = defaultdict(list)
        scheme_scores: Counter[str] = Counter()
        for candidate in candidates:
            scheme_id = str(candidate.metadata.get("scheme_id", ""))
            by_candidates[scheme_id].append(candidate)
            scheme_scores[scheme_id] += candidate.profile_score
            coverage = max(self._coverage(weights, candidate) for weights in term_weights)
            confidence = coverage
            if vector_active:
                semantic = _bounded_score(
                    (candidate.vector_score - self._vector_noise_floor)
                    / (self._vector_full_match - self._vector_noise_floor)
                )
                confidence = max(coverage * 0.75, (coverage + semantic) / 2)
            name_score = name_scores.get(scheme_id, 0.0)
            if name_score >= CONFIDENT_NAME_SCORE:
                confidence = max(confidence, name_score)
            fused = candidate.fused_score
            if candidate.metadata.get("section") == requested_section:
                fused += 0.25 / RRF_K
            by_scheme[scheme_id].append(
                _evidence(
                    candidate.page_content,
                    candidate.metadata,
                    lexical_score=1 - math.exp(-candidate.lexical_raw / 3.0),
                    vector_score=candidate.vector_score,
                    reranker_score=fused,
                    confidence=confidence,
                )
            )

        for scheme_id, evidence in by_scheme.items():
            evidence.sort(
                key=lambda item: (
                    -item.reranker_score,
                    item.section,
                    item.supporting_text,
                )
            )
            # Several matching sections are stronger support than one lucky chunk.
            support = sum(
                item.reranker_score / (position + 1)
                for position, item in enumerate(evidence[:3])
            )
            scheme_scores[scheme_id] += support + name_boosts.get(scheme_id, 0.0)
            nationwide = "all" in {
                _normalized_text(state) for state in evidence[0].applicable_states
            }
            if nationwide != state_known:
                scheme_scores[scheme_id] += SCOPE_MATCH_BONUS

        ranked_schemes = sorted(
            by_scheme,
            key=lambda scheme_id: (-scheme_scores[scheme_id], scheme_id),
        )
        best_confidence = max(
            item.confidence for evidence in by_scheme.values() for item in evidence
        )
        off_topic = False
        if OFF_TOPIC_KEY_TERM_RULE:
            best_scheme = ranked_schemes[0]
            strong_evidence = name_scores.get(best_scheme, 0.0) >= CONFIDENT_NAME_SCORE or (
                vector_active
                and any(
                    candidate.vector_score >= self._vector_full_match
                    for candidate in by_candidates[best_scheme]
                )
            )
            off_topic = not strong_evidence and all(
                self._lacks_key_term(item, by_candidates[best_scheme])
                for item in (terms, *alternative_terms)
            )
        if off_topic or best_confidence < self._min_confidence:
            return SearchResponse(
                query=query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="low_confidence",
                vector_degraded=vector_degraded,
            )

        selected: list[RetrievalEvidence] = []
        result_floor = self._min_confidence * 0.6
        for scheme_id in ranked_schemes:
            scheme_evidence = [
                item for item in by_scheme[scheme_id] if item.confidence >= result_floor
            ][:MAX_EVIDENCE_PER_SCHEME]
            for item in scheme_evidence:
                selected.append(
                    replace(item, reranker_score=round(scheme_scores[scheme_id], 6))
                )
            if len(selected) >= limit:
                break

        return SearchResponse(
            query=query,
            normalized_terms=terms,
            evidence=tuple(selected[:limit]),
            rejected=False,
            rejection_reason=None,
            vector_degraded=vector_degraded,
        )

    @staticmethod
    def _requested_section(terms: set[str]) -> str:
        if terms.intersection({"eligible", "eligibility", "qualify"}):
            return "eligibility"
        if terms.intersection({"apply", "application", "document"}):
            return "application"
        if terms.intersection({"benefit", "amount"}):
            return "benefits"
        return "overview"


@dataclass(frozen=True)
class RetrievalEvaluationCase:
    query: str
    expected_scheme_ids: frozenset[str]
    filters: SearchFilters = SearchFilters()


@dataclass(frozen=True)
class RetrievalEvaluation:
    recall_at_limit: float
    mean_reciprocal_rank: float
    rejection_accuracy: float


def evaluate_retrieval(
    service: SchemeSearchService,
    cases: Sequence[RetrievalEvaluationCase],
    *,
    limit: int = 10,
) -> RetrievalEvaluation:
    if not cases:
        raise ValueError("retrieval evaluation requires at least one case")

    expected_total = 0
    retrieved_expected = 0
    reciprocal_rank_sum = 0.0
    rejection_cases = 0
    correct_rejections = 0
    for case in cases:
        response = service.search(case.query, filters=case.filters, limit=limit)
        retrieved_ids = [item.scheme_id for item in response.evidence]
        if case.expected_scheme_ids:
            expected_total += len(case.expected_scheme_ids)
            retrieved_expected += len(
                case.expected_scheme_ids.intersection(retrieved_ids)
            )
            first_relevant_rank = next(
                (
                    rank
                    for rank, scheme_id in enumerate(retrieved_ids, start=1)
                    if scheme_id in case.expected_scheme_ids
                ),
                None,
            )
            if first_relevant_rank is not None:
                reciprocal_rank_sum += 1 / first_relevant_rank
        else:
            rejection_cases += 1
            if response.rejected:
                correct_rejections += 1

    positive_cases = sum(bool(case.expected_scheme_ids) for case in cases)
    return RetrievalEvaluation(
        recall_at_limit=(
            retrieved_expected / expected_total if expected_total else 1.0
        ),
        mean_reciprocal_rank=(
            reciprocal_rank_sum / positive_cases if positive_cases else 1.0
        ),
        rejection_accuracy=(
            correct_rejections / rejection_cases if rejection_cases else 1.0
        ),
    )
