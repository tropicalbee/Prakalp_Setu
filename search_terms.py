from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, Mapping

from indic_terms import INDIC_TERM_ALIASES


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


def normalized_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).translate(_INVISIBLE_JOINERS).casefold().strip()


def _normalized_aliases(aliases: Mapping[str, str]) -> dict[str, str]:
    return {normalized_text(term): canonical for term, canonical in aliases.items()}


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
TERM_EXPANSIONS: Mapping[str, tuple[str, ...]] = {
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
# Indian-language writers often space out the letters of "PM".
_SPACED_PM_PATTERN = re.compile(
    "पी\\s+एम|পি\\s+এম|பி\\s+எம்|పీ\\s+ఎం|પી\\s+એમ|പി\\s+എം|ਪੀ\\s+ਐਮ|ପି\\s+ଏମ"
)


# Grammar words, question words and polite verbs of the Indian languages. The dataset is
# English, so these only ever appear in queries.
_INDIC_STOPWORDS = frozenset(
    normalized_text(word)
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
    normalized_text(stem)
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
_KISAN_AS_FARMER = tuple(normalized_text(word) for word in ("किसान", "ਕਿਸਾਨ"))


# Scheme names spell these "Krishak", though in a topic search they mean farmer.
_KRISHAK = tuple(normalized_text(word) for word in ("कृषक", "কৃষক"))


def latin_name_query(query: str) -> str | None:
    """The query as a scheme name would spell it, or None if nothing changes."""

    if query.isascii():
        return None
    terms = query_terms(query, for_name=True)
    latin = [term if term.isascii() else _romanized(term) for term in terms]
    # A bare "farmer" is a topic, so it becomes "kisan" only beside another name word.
    if ("pm" in terms or latin != list(terms)) and any(
        word.startswith(_KISAN_AS_FARMER) for word in unicode_terms(query)
    ):
        latin = ["kisan" if term == "farmer" else term for term in latin]
    elif latin != list(terms) and any(word.startswith(_KRISHAK) for word in unicode_terms(query)):
        latin = ["krishak" if term == "farmer" else term for term in latin]
    if latin == list(terms):
        return None
    return " ".join(latin)


def unicode_terms(value: str) -> tuple[str, ...]:
    terms: list[str] = []
    current: list[str] = []
    for character in normalized_text(value):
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
        for raw_term in unicode_terms(value)
        if raw_term.isascii() or not _is_indic_stopword(raw_term)
    )
    return tuple(
        term for term in terms if len(term) >= 2 and term not in _ENGLISH_STOPWORDS
    )


def query_terms(value: str, *, for_name: bool = False) -> tuple[str, ...]:
    return tuple(dict.fromkeys(index_terms(value, for_name=for_name)))


def expansion_terms(terms: Iterable[str]) -> tuple[str, ...]:
    term_set = set(terms)
    expansions: list[str] = []
    for term in term_set:
        expansions.extend(TERM_EXPANSIONS.get(term, ()))
    for short_name, full_name in _COMMON_SCHEME_NAMES:
        if short_name <= term_set:
            expansions.extend(sorted(full_name))
    return tuple(dict.fromkeys(item for item in expansions if item not in term_set))


@lru_cache(maxsize=200_000)
def word_trigrams(term: str) -> frozenset[str]:
    """Padded so the start and end of a word count, as in PostgreSQL pg_trgm."""

    padded = f" {term} "
    return frozenset(padded[index : index + 3] for index in range(len(padded) - 2))


def word_similarity(first: str, second: str) -> float:
    first_trigrams = word_trigrams(first)
    second_trigrams = word_trigrams(second)
    return len(first_trigrams & second_trigrams) / len(first_trigrams | second_trigrams)
