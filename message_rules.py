"""Word lists and pure rules that read the person's message."""

from __future__ import annotations

import re
import unicodedata
from typing import Mapping, Sequence

from langchain_core.messages import AnyMessage

from eligibility import FactKey, extract_profile_facts
from retrieval import query_terms
from scheme_ingestion import SENTENCE_END


MAX_RETRIEVAL_QUERY_CHARS = 500

# Whole short messages that mean "I will not answer that", in all supported languages.
SKIP_REPLIES = frozenset({
    "no", "no thanks", "no thank you", "skip", "skip it", "skip this", "pass", "leave it",
    "dont know", "don't know", "i dont know", "i don't know", "not sure", "i am not sure",
    "i don't want to say", "i dont want to say", "i don't want to tell", "prefer not to say",
    "i prefer not to say", "rather not say", "i would rather not say",
    "na", "nahi", "pata nahi", "nahi pata", "nahi batana", "chhodo", "rehne do",
    "jani na", "janina", "bolbo na",
    "नहीं", "पता नहीं", "मुझे नहीं पता", "मालूम नहीं", "नहीं बताना", "मैं नहीं बताना चाहता",
    "मैं नहीं बताना चाहती", "रहने दो", "छोड़ो", "छोड़ दो",
    "नाही", "माहीत नाही", "मला माहीत नाही", "सांगायचे नाही", "सांगणार नाही", "राहू द्या", "सोडा",
    "না", "জানি না", "আমি জানি না", "বলতে চাই না", "বলব না", "বাদ দিন", "থাক",
    "নহয়", "নাজানো", "মই নাজানো", "ক'ব নিবিচাৰোঁ", "বাদ দিয়ক",
    "இல்லை", "தெரியாது", "எனக்கு தெரியாது", "சொல்ல விரும்பவில்லை", "சொல்ல மாட்டேன்", "விடுங்கள்",
    "కాదు", "లేదు", "తెలియదు", "నాకు తెలియదు", "చెప్పాలని లేదు", "చెప్పను", "వదిలేయండి",
    "ના", "ખબર નથી", "મને ખબર નથી", "કહેવા નથી માંગતો", "કહેવું નથી", "છોડો", "રહેવા દો",
    "അല്ല", "ഇല്ല", "അറിയില്ല", "എനിക്കറിയില്ല", "പറയാൻ താൽപ്പര്യമില്ല", "പറയുന്നില്ല", "ഒഴിവാക്കൂ",
    "ਨਹੀਂ", "ਪਤਾ ਨਹੀਂ", "ਮੈਨੂੰ ਨਹੀਂ ਪਤਾ", "ਨਹੀਂ ਦੱਸਣਾ", "ਛੱਡੋ", "ਰਹਿਣ ਦਿਓ",
    "ନା", "ଜାଣିନାହିଁ", "ଜାଣି ନାହିଁ", "ମୁଁ ଜାଣେ ନାହିଁ", "କହିବାକୁ ଚାହୁଁନାହିଁ", "କହିବି ନାହିଁ", "ଛାଡନ୍ତୁ",
})


DISCOVERY_TERMS = frozenset(
    {
        "agriculture",
        "benefit",
        "disability",
        "document",
        "education",
        "eligibility",
        "employment",
        "farmer",
        "health",
        "housing",
        "insurance",
        "loan",
        "pension",
        "scholarship",
        "student",
        "subsidy",
        "woman",
        "welfare",
    }
)
APPLICATION_TERMS = frozenset(
    {
        "apply",
        "application",
        "checklist",
        "complete",
        "completed",
        "document",
        "done",
        "form",
        "item",
        "portal",
        "register",
        "step",
    }
)
EXPLANATION_TERMS = frozenset(
    {"benefit", "detail", "explain", "meaning"}
)
ELIGIBILITY_TERMS = frozenset(
    {"eligible", "eligibility", "qualify", "qualification"}
)
FOLLOW_UP_TERMS = frozenset(
    {"detail", "else", "explain", "how", "more", "that", "this", "why"}
)
SUPPORT_TOPICS: Mapping[str, frozenset[str]] = {
    "education": frozenset({"education", "student", "scholarship", "school", "college", "hostel", "tuition"}),
    "agriculture": frozenset({"agriculture", "farmer", "farming", "crop"}),
    "employment": frozenset({"employment", "unemployed", "training", "skill"}),
    "health": frozenset({"health", "medical", "hospital", "treatment", "insurance"}),
    "housing": frozenset({"housing", "house", "shelter"}),
    "pension": frozenset({"pension", "retirement"}),
    "business": frozenset({"business", "enterprise", "entrepreneur", "msme", "textile", "industry", "startup"}),
    "disability": frozenset({"disability"}),
    "women": frozenset({"woman", "maternity"}),
    "loan": frozenset({"loan"}),
}
# Hindi and Bengali typed in Latin letters. Kept out of retrieval's aliases, which also match names.
_ROMANIZED_TOPICS: Mapping[str, str] = {
    word: topic
    for topic, words in {
        "education": "chhatravritti chatravriti chatravritti shiksha padhai porashona britti",
        "agriculture": "kisan krishi kheti krishak",
        "employment": "naukri rozgar rojgar chakri",
        "health": "bima beema ilaj chikitsa",
        "housing": "ghar awas",
        "pension": "vridha vriddha budhapa",
        "women": "vidhwa vidhava bidhoba beti mahila",
        "disability": "viklang divyang protibondhi",
        "loan": "rin karz karza",
    }.items()
    for word in words.split()
}
ROMANIZED_SCHEME_WORDS = frozenset({"yojana", "yojna", "yojanaa", "prakalpa", "prokolpo"})


def romanized_words(message: str) -> list[str]:
    # "PM Kisan" is a name, not a request about farming.
    return re.findall(r"[a-z]+", re.sub(r"\bpm[ -]?kisan\b", " ", message.casefold()))
CONTINUE_REPLIES = frozenset({
    "yes", "yes please", "sure", "ok", "okay", "please continue", "continue",
    "go ahead", "tell me", "haan", "ha", "hya", "hyan", "হ্যাঁ", "হ্যাঁ বলুন",
    "हाँ", "ஆம்", "అవును", "हो", "હા", "അതെ", "ਹਾਂ", "ହଁ", "হয়",
})
DECLINE_REPLIES = frozenset({
    "no", "no thanks", "no thank you", "na", "nahi", "না", "नहीं", "இல்லை",
    "కాదు", "नाही", "ના", "അല്ല", "ਨਹੀਂ", "ନା", "নহয়",
})
BROAD_DISCOVERY = re.compile(
    r"\b(?:which|what|any|all)\s+(?:(?:government|welfare|available|other)\s+)*(?:schemes?|scholarships?)\b|"
    r"\bare there\b.{0,70}\b(?:schemes?|scholarships?|benefits?)\b|"
    r"\b(?:show|find|suggest|recommend)\b.{0,25}\bschemes?\b|\bki ki\b|"
    r"(?:কোন কোন|কী কী|কি কি|कौन सी|कौन कौन)",
    re.I,
)
# "Which schemes" in the Indian languages: a question word, at most one more word, then
# the word for schemes or scholarships.
BROAD_DISCOVERY_INDIC = re.compile(
    unicodedata.normalize(
        "NFKC",
        r"(?<!\S)(?:किन|किस|कौन[ -]?(?:सी|से)|कोणत्या|कोणती|कोणकोणत्या|কোন|কোনবোৰ|কী কী|কি কি|"
        r"என்ன|எந்த|எந்தெந்த|என்னென்ன|ఏ|ఏఏ|ఏయే|કઈ|કઇ|કયી|કયા|ഏത്|ഏതൊക്കെ|ഏതെല്ലാം|എന്തൊക്കെ|"
        r"ਕਿਹੜੀ|ਕਿਹੜੀਆਂ|ਕਿਹੜੇ|କେଉଁ)\s+(?:\S+\s+)?"
        r"(?:योजन|छात्रवृत्ति|शिष्यवृत्ती|প্রকল্প|প্ৰকল্প|যোজনা|বৃত্তি|স্কলারশিপ|আঁচনি|জলপানি|"
        r"திட்ட|உதவித்தொகை|పథక|స్కాలర్|યોજના|શિષ્યવૃત્તિ|പദ്ധതി|സ്കോളർഷിപ്പ|"
        r"ਯੋਜਨਾ|ਸਕੀਮ|ਵਜ਼ੀਫ਼|ਸਕਾਲਰ|ଯୋଜନା|ବୃତ୍ତି)",
    )
)
# A reply this short to an open question is a failed answer, not a change of subject.
MAX_UNREAD_REPLY_WORDS = 3


# Schemes open only to one group: who they are for, and words that show the person belongs to it.
_RESTRICTED_GROUPS = tuple(
    (
        re.compile(rf"\b(?:{group})", re.I),
        re.compile(
            rf"\b(?:child(?:ren)?|sons?|daughters?|wards?|dependa?nts?) of (?:[\w'’-]+ ){{0,4}}?(?:{group})|"
            rf"\b(?:applicant|student|beneficiary)s? (?:must|should|shall) be (?:[\w'’-]+ ){{0,4}}?(?:{group})",
            re.I,
        ),
        re.compile(said, re.I),
    )
    for group, said in (
        (r"(?:construction|building)(?: (?:and|&) (?:other )?construction)? workers?|BOCW",
         r"construction|building work|mason|निर्माण|राजमिस्त्री|নির্মাণ|রাজমিস্ত্রি"),
        (r"transport workers?", r"transport|driver|conductor|परिवहन|ड्राइवर|চালক|পরিবহন|ড্রাইভার"),
        (r"(?:be+di|bidi|mine|cine) (?:\w+ )?workers?", r"be+di|bidi|mine work|miner\b|cine|बीड़ी|বিড়ি"),
        (r"labou?r welfare (?:board|fund)", r"labou?r|worker|मज़दूर|मजदूर|श्रमिक|শ্রমিক"),
        (r"ex[- ]?service|war (?:widow|disabled)|defence personnel|sainik",
         r"ex[- ]?service|army|soldier|veteran|military|navy|air force|defen[cs]e|सैनिक|फौज|সৈনিক|সেনা"),
        (r"journalists?|media persons?", r"journalist|reporter|media|press\b|पत्रकार|সাংবাদিক"),
        (r"fisher(?:m[ae]n|wom[ae]n|s\b|folk|ies)|fishing", r"fish|मछ|মৎস্য|মাছ|জেলে"),
        (r"weavers?|handloom|artisans?", r"weav|handloom|artisan|बुनकर|कारीगर|তাঁত|কারিগর"),
        (r"advocates?\b|lawyers?", r"advocate|lawyer|वकील|উকিল|আইনজীবী"),
        (r"artists?\b|litterateurs?", r"artist|singer|dancer|painter|writer|कलाकार|শিল্পী"),
        (r"sports ?(?:persons?|m[ae]n|wom[ae]n)|athletes?", r"sport|athlete|player|खिलाड़ी|খেলোয়াড়"),
    )
)
# "Preference to children of ex-servicemen" restricts nobody.
_OPEN_TO_OTHERS = re.compile(r"preference|priority|reserv|relaxation|quota|also|either", re.I)


def restricted_to_other_group(scheme_name: str, eligibility_text: str, said: str) -> bool:
    """Whether the scheme is only for a group the person never said they belong to."""

    said = unicodedata.normalize("NFC", said)
    lines = [line for line in SENTENCE_END.split(eligibility_text) if not _OPEN_TO_OTHERS.search(line)]
    return any(
        (name.search(scheme_name) or any(restriction.search(line) for line in lines))
        and not belongs.search(said)
        for name, restriction, belongs in _RESTRICTED_GROUPS
    )


# A question, with or without its mark, in English, Hindi, Bengali or their Latin spelling.
ASKS_SOMETHING = re.compile(
    r"[?？]|\b(?:which|what|how|compare|can|difference|better|kya|kaun\w*|kitn\w*|kon\w*|koto|antar)\b|"
    r"क्या|कौन|कितन|अंतर|কি\b|কী|কোন|কত|পার্থক্য",
    re.I,
)


def latest_human_message(messages: Sequence[AnyMessage]) -> str:
    for message in reversed(messages):
        if getattr(message, "type", None) == "human":
            content = getattr(message, "content", "")
            if isinstance(content, str):
                return content
    return ""


def reply_text(message: str) -> str:
    return " ".join(message.casefold().split()).strip(" .!?।")


def support_topic(message: str) -> str | None:
    terms = set(query_terms(message))
    topic = next((topic for topic, keywords in SUPPORT_TOPICS.items() if terms & keywords), None)
    return topic or next(
        (_ROMANIZED_TOPICS[word] for word in romanized_words(message) if word in _ROMANIZED_TOPICS), None,
    )


def latest_assistant_message(messages: Sequence[AnyMessage]) -> str:
    return next(
        (message_text(message) for message in reversed(messages) if getattr(message, "type", None) == "ai"),
        "",
    )


def recent_human_query(messages: Sequence[AnyMessage]) -> str:
    human_messages = [
        str(message.content)
        for message in messages
        if getattr(message, "type", None) == "human"
        and isinstance(getattr(message, "content", None), str)
    ]
    return " ".join(human_messages[-3:])[-MAX_RETRIEVAL_QUERY_CHARS:]


def message_text(message: AnyMessage) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    return ""


def answers_pending_fact(message: str, pending_fact: FactKey | None) -> bool:
    if pending_fact is None:
        return False
    extracted = extract_profile_facts(
        [message],
        run_id="route-check",
        pending_fact=pending_fact,
    )
    return any(
        fact.key == pending_fact and fact.status == "user_asserted"
        for fact in extracted
    )
