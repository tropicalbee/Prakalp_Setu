"""Checks and quotes text against the evidence."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping, Sequence

from api_contracts import SupportedLocale
from eligibility import _AMOUNT_UNITS, figures_in_text
from scheme_ingestion import SENTENCE_END, plain_scheme_text


# Small numbers count steps, instalments, and schemes unless a unit makes them a claim.
MIN_CHECKED_FIGURE = 13
MAX_QUOTE_CHARS = 350
MAX_QUOTE_SENTENCES = 2
SENTENCE_BREAK = re.compile(r"(?<=[.!?।？])\s+|\n+")
QUESTION_MARKS = "?？؟﹖"
_URL_PATTERN = re.compile(r"https?://[^\s<>\"'()\[\]{}|\\]+", re.I)
_CHUNK_HEADER = re.compile(r"\AScheme Name:[^\n]*\n(?:[^\n]*\n){3}")

_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)*")
# The number with the word after it, so that "2 lakh" is read as 200000.
_AMOUNT_TOKEN = re.compile(r"\d+(?:[.,]\d+)*(?:[ \t]*[^\s\d,.;:()%/|-]+)?")
_WORD_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
# A digit, "six thousand", or a small number word.
_FIGURE_PATTERN = re.compile(
    rf"(?P<scaled>\b[a-z]+(?:[ -]five)?[ -](?:hundred|thousand|lakhs?|lacs?|crores?)\b)|"
    rf"(?P<digits>\d+(?:[.,]\d+)*)|\b(?P<word>{'|'.join(_WORD_VALUES)})\b",
    re.I,
)
_PERCENT_UNITS = (
    r"%|％|percent|per\s?cent|प्रतिशत|फ़ीसद|फीसद|टक्के|শতাংশ|சதவீத|சதவிகித|விழுக்காடு|శాతం|ટકા|ശതമാന|"
    r"ਪ੍ਰਤੀਸ਼ਤ|ਫ਼ੀਸਦੀ|ਫੀਸਦੀ|ପ୍ରତିଶତ"
)
# The unit written after a figure. A unit that is not listed leaves the figure unitless.
_UNIT_AFTER = re.compile(
    rf"(?:[\s-]*(?:{_AMOUNT_UNITS}|k\b))?[\s-]*(?:"
    rf"(?P<percent>(?:(?:-|–|—|to\b|and\b|or\b|से|या|থেকে)\s*\d+(?:[.,]\d+)*\s*)?(?:{_PERCENT_UNITS}))|"
    r"(?P<money>/-|rupees?\b|रुपय|रुपए|রুপি|টাকা|টকা|ரூபாய்|రూపాయ|રૂપિયા|രൂപ|ਰੁਪਏ|ਰੁਪਈ|ଟଙ୍କା)|"
    r"(?P<year>years?\b|yrs?\b|साल|वर्ष|বছর|বছৰ|ஆண்டு|வருட|సంవత్సర|ఏళ్ల|వర్ష|વર્ષ|વરસ|വർഷ|കൊല്ല|ਸਾਲ|ବର୍ଷ)|"
    r"(?P<month>months?\b|महीन|महिन|माह|মাস|মাহ|மாத|నెల|મહિન|માસ|മാസ|ਮਹੀਨ|ମାସ)|"
    r"(?P<day>days?\b|दिन|दिवस|দিন|நாள்|நாட்|రోజు|દિવસ|ദിവസ|ਦਿਨ|ଦିନ))",
    re.I,
)
_MONEY_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr\b|\brupees?\b|रु\.?|ரூ\.?|రూ\.?|રૂ\.?)\s*$", re.I)
_PERCENT_BEFORE = re.compile(r"(?:শতকরা|শতকৰা|ଶତକଡ଼ା|ଶତକଡା)\s*$")
_PERIOD_PATTERNS: Mapping[str, re.Pattern[str]] = {
    period: re.compile(words, re.I)
    for period, words in {
        "year": (
            r"\bper annum\b|\bper year\b|\ba year\b|\byearly\b|\bannual(?:ly)?\b|\bevery year\b|"
            r"\beach year\b|\bp\.a\.|/\s*year\b|प्रति वर्ष|प्रतिवर्ष|हर साल|हर वर्ष|प्रति साल|सालाना|वार्षिक|दरवर्षी|वर्षाला|"
            r"প্রতি বছর|বছরে|বার্ষিক|প্ৰতি বছৰ|বছৰি|বাৰ্ষিক|ஆண்டுக்கு|ஆண்டுதோறும்|வருடத்திற்கு|ప్రతి సంవత్సరం|సంవత్సరానికి|ఏటా|"
            r"દર વર્ષે|વાર્ષિક|પ્રતિ વર્ષ|പ്രതിവർഷം|വർഷം തോറും|ਪ੍ਰਤੀ ਸਾਲ|ਹਰ ਸਾਲ|ਸਾਲਾਨਾ|ପ୍ରତି ବର୍ଷ|ବାର୍ଷିକ|ବର୍ଷକୁ"
        ),
        "month": (
            r"\bper month\b|\ba month\b|\bmonthly\b|\bevery month\b|\beach month\b|\bp\.m\.|/\s*month\b|"
            r"प्रति माह|प्रतिमाह|हर महीने|हर माह|प्रति महीने|मासिक|दरमहा|प्रति महिना|প্রতি মাসে|প্রতিমাসে|মাসিক|প্ৰতি মাহে|"
            r"মাহিলী|மாதந்தோறும்|மாதத்திற்கு|ప్రతి నెల|నెలకు|દર મહિને|માસિક|પ્રતિ માસ|പ്രതിമാസം|മാസം തോറും|"
            r"ਪ੍ਰਤੀ ਮਹੀਨਾ|ਹਰ ਮਹੀਨੇ|ਮਹੀਨਾਵਾਰ|ପ୍ରତି ମାସ|ମାସିକ"
        ),
        "day": (
            r"\bper day\b|\ba day\b|\bdaily\b|\bevery day\b|\beach day\b|/\s*day\b|प्रति दिन|प्रतिदिन|हर दिन|दररोज|"
            r"প্রতিদিন|দৈনিক|প্ৰতিদিন|தினசரி|நாளொன்றுக்கு|రోజుకు|દરરોજ|દૈનિક|പ്രതിദിനം|ਪ੍ਰਤੀ ਦਿਨ|ପ୍ରତିଦିନ|ଦୈନିକ"
        ),
        "instalment": (
            r"\binstal?lments?\b|किस्त|क़िस्त|किश्त|हप्त|কিস্তি|தவணை|వాయిదా|విడత|હપ્તા|હપ્તો|ഗഡു|ਕਿਸ਼ਤ|କିସ୍ତି"
        ),
    }.items()
}
# "three times a year" counts payments; it does not say what the amount covers.
_FREQUENCY_PATTERN = re.compile(
    r"\b(?:\w+ times|twice|thrice) (?:a|per|every|each|in a) (?:year|month|day)\b|"
    # "in three instalments" too, but "instalments of Rs 2000" says what 2000 covers.
    r"\bin \w+ (?:equal )?instal?lments\b(?!\s+of\b)|"
    r"(?:दो|तीन|चार|[2-4]) (?:समान )?(?:किस्तों|क़िस्तों|किश्तों) में|(?:দুই|দুটি|তিন|তিনটি|চার|[2-4]) (?:সমান )?কিস্তিতে",
    re.I,
)
_CLAUSE_BREAK = re.compile(r"[,;()\n।|]|\.\s+(?=[A-Z])")

# Scheme names stay in English, so an answer can be partly Latin and still be correct.
MIN_LOCALE_SCRIPT_SHARE = 0.4
_LOCALE_SCRIPT_BLOCKS: Mapping[SupportedLocale, tuple[int, int]] = {
    SupportedLocale.HINDI: (0x0900, 0x097F),
    SupportedLocale.MARATHI: (0x0900, 0x097F),
    SupportedLocale.BENGALI: (0x0980, 0x09FF),
    SupportedLocale.ASSAMESE: (0x0980, 0x09FF),
    SupportedLocale.PUNJABI: (0x0A00, 0x0A7F),
    SupportedLocale.GUJARATI: (0x0A80, 0x0AFF),
    SupportedLocale.ODIA: (0x0B00, 0x0B7F),
    SupportedLocale.TAMIL: (0x0B80, 0x0BFF),
    SupportedLocale.TELUGU: (0x0C00, 0x0C7F),
    SupportedLocale.MALAYALAM: (0x0D00, 0x0D7F),
}
# What a reply with no evidence behind it must not say.
SCHEME_CLAIM = re.compile(
    rf"₹|\brs\.?\s*\d|\binr\b|\brupees?\b|\blakhs?\b|\bcrores?\b|रुपय|रुपए|रुपये|लाख|करोड़|টাকা|লাখ|"
    rf"ரூபாய்|రూపాయ|રૂપિયા|രൂപ|ਰੁਪਏ|ଟଙ୍କା|\d\s*(?:{_PERCENT_UNITS})|"
    r"https?://|\bwww\.|\b[\w-]+\.(?:gov|nic|org|com|in)\b|"
    r"\beligib|\bqualif(?:y|ies|ied)\b|\byou (?:can|may|will) (?:get|receive|apply)\b|"
    r"पात्र|যোগ্য|தகுதி|అర్హ|પાત્ર|അർഹ|ਯੋਗ ਹੋ|ଯୋଗ୍ୟ",
    re.I,
)

# Words that mark a scheme by name. "Scheme" and its translations alone stay usable.
NAMED_SCHEME_MARK = re.compile(
    r"\b(?:[Yy]oja?na|YOJA?NA|[Pp]rakalpa)\b|\b(?:PM|CM)[ -]?[A-Z]|(?i:\b(?:pradhan|mukhya)[ -]?mantri\b)|"
    r"(?:पीएम|सीएम|পিএম|பிஎம்|పీఎం|પીએમ|പിഎം|ਪੀਐਮ|ପିଏମ)[ -]\S|"
    r"(?:प्रधान ?मंत्री|मुख्य ?मंत्री|প্রধানমন্ত্রী|প্ৰধানমন্ত্ৰী|মুখ্যমন্ত্রী|মুখ্যমন্ত্ৰী|பிரதமர|பிரதம மந்திரி|"
    r"முதலமைச்சர|ప్రధాన ?మంత్రి|ముఖ్యమంత్రి|પ્રધાન ?મંત્રી|મુખ્ય ?મંત્રી|പ്രധാനമന്ത്രി|മുഖ്യമന്ത്രി|ਪ੍ਰਧਾਨ ?ਮੰਤਰੀ|"
    r"ਮੁੱਖ ?ਮੰਤਰੀ|ପ୍ରଧାନ ?ମନ୍ତ୍ରୀ|ମୁଖ୍ୟ ?ମନ୍ତ୍ରୀ)\S*(?: \S+){0,3}? "
    r"(?:योजन|निधि|প্রকল্প|প্ৰকল্প|যোজনা|আঁচনি|திட்ட|పథక|યોજના|പദ്ധതി|ਯੋਜਨਾ|ଯୋଜନା)"
)
# A capitalised word before "scheme" is a name unless it only says what kind.
WORD_BEFORE_SCHEME = re.compile(
    r"\b([A-Z][\w-]+) (?:[Ss]cheme\b|योजना|প্রকল্প|প্ৰকল্প|যোজনা|আঁচনি|திட்ட|పథక|યોજના|പദ്ധതി|ਯੋਜਨਾ|ଯୋଜନା)"
)
KINDS_OF_SCHEME = frozenset({
    "a", "an", "any", "the", "this", "that", "which", "what", "each", "every", "one", "some", "such",
    "your", "our", "government", "welfare", "central", "state", "indian", "india", "farmer", "farmers",
    "pension", "scholarship", "insurance", "housing", "health", "education", "loan", "student", "women",
    "disability", "employment", "business", "savings", "ai",
})


# A reply to the person must not decide whether they get a scheme; only the rules do that.
_ENGLISH_VERDICT = re.compile(
    r"\b(?:you(?:r [a-z]+)?|i think you)\b(?:['’](?:re|ll|d))?(?:\s+[a-z'’]+){0,3}?\s+"
    r"(?:(?:in)?eligible|qualif(?:y|ies|ied)|entitled)\b|"
    r"\byou(?:['’](?:ll|d)| will| would| can| may| could| should| shall|['’]re going to)?"
    r"(?:\s+(?:also|definitely|both|not))?\s+(?:(?:get|receive)(?!\s+(?:(?:the|a|an)\s+)?(?:application|form|help|details|information))|"
    r"be (?:selected|approved|sanctioned|granted)|"
    r"meet (?:the|all|its))\b|"
    r"\byou (?:meet|satisfy) (?:the|all|its)\b|"
    r"\byou (?:cannot|can['’]t|won['’]t|will not|do not|don['’]t) (?:qualify|get|receive)\b(?!\s+(?:both|the two))|"
    r"^\W*(?:yes|no)\b[^.]{0,40}\b(?:eligible|qualify)",
    re.I,
)
# "Check whether you are eligible" asks; it does not decide.
_ASKS_ELIGIBILITY = re.compile(
    r"\b(?:whether|if) you(?:\s+(?:are|will|would|can|could|may)|['’]re)?(?:\s+be)?\s+(?:eligible|qualify|get|receive)\b",
    re.I,
)
# The same hedges and conditions in Hindi, Bengali and Assamese.
_INDIC_ASKS = re.compile(unicodedata.normalize("NFC", (
    r"(?:पात्र|योग्य)(?:\s+(?:हैं|है|हों|हो))?\s+या\s+नहीं|(?:अगर|यदि)\s+आप[^,।]{0,30}?(?:पात्र|योग्य)\s+(?:हैं|हों|हो)|"
    r"(?:যোগ্য|পাবেন)\s*(?:কি[\s-]*না)|যোগ্য\s+নে\s+নহয়|যদি\s+আপনি[^,।]{0,30}?যোগ্য\s+হন"
)))
# For each script: words that address the person, and words that decide. Both must share a sentence.
_INDIC_VERDICTS = tuple(
    (re.compile(unicodedata.normalize("NFC", person)), re.compile(unicodedata.normalize("NFC", verdict)))
    for person, verdict in (
        (r"आप|तुम|तुला|तुझ", r"पात्र(?!त)|अपात्र|योग्य|हकदार|हक़दार|मिलेग|मिलेंग|मिल सकत|पाएंगे|पाएँगे|मिळेल|मिळतील|मिळू शक"),
        (r"আপনি|আপনার|তুমি|তোমার|আপুনি|আপোনা", r"যোগ্য(?!ত)|অযোগ্য|পাবেন|পাবে\b|পেতে পার|পাব পাৰ|পাবলৈ|পাবা"),
        (r"நீங்கள்|உங்கள|உங்களு", r"தகுதியுடை|தகுதியான|தகுதி பெற|தகுதி உள்ள|தகுதியில்லை|கிடைக்கும்|பெறுவீ|பெறலாம்"),
        (r"మీరు|మీకు", r"అర్హులు|అర్హులే|అర్హులవు|అనర్హు|అర్హత పొంద|అర్హత ఉ|అర్హత లేదు|లభిస్తుంది|పొందుతారు|పొందవచ్చు|వస్తుంది"),
        (r"તમે|તમને|તમારા", r"પાત્ર(?!તા)|લાયક|મળશે|મળી શક|મેળવી શક"),
        (r"നിങ്ങ", r"അർഹ(?!ത)|അർഹത(?:യുണ്ട്|യില്ല| ഉണ്ട്| ഇല്ല| നേട)|ലഭിക്കും|ലഭിക്കാം"),
        (r"ਤੁਸੀਂ|ਤੁਹਾ", r"ਯੋਗ(?!ਤਾ|ਦਾਨ)|ਅਯੋਗ|ਹੱਕਦਾਰ|ਮਿਲੇਗ|ਮਿਲਣਗੇ|ਮਿਲ ਸਕਦ"),
        (r"ଆପଣ|ତୁମ", r"ଯୋଗ୍ୟ(?!ତା)|ଅଯୋଗ୍ୟ|ପାଇବେ|ପାଇପାରିବେ|ମିଳିବ"),
    )
)


def claims_eligibility(text: str) -> bool:
    """Whether a reply tells the person that they are or are not eligible, or will get a scheme."""

    for sentence in SENTENCE_BREAK.split(unicodedata.normalize("NFC", text)):
        if _ENGLISH_VERDICT.search(_ASKS_ELIGIBILITY.sub(" ", sentence)):
            return True
        sentence = _INDIC_ASKS.sub(" ", sentence)
        if any(person.search(sentence) and verdict.search(sentence) for person, verdict in _INDIC_VERDICTS):
            return True
    return False


# Words that put two schemes side by side, then the taking of them, then what turns it into a no.
_TOGETHER = re.compile(unicodedata.normalize("NFC", (
    r"\b(?:both|together|simultaneously|at the same time|along with|combined?|ek saa?th|dono|eks[ah]*the|eksonge|duto)\b|"
    r"साथ|दोनों|একসাথে|একসঙ্গে|একত্রে|দুটো|দুটি|উভয়"
)), re.I)
_TAKING = re.compile(unicodedata.normalize("NFC", (
    r"\b(?:can|could|may|cannot|can['’]t)\b[^.]{0,60}?\b(?:take|taken|hold|held|have|avail|apply|keep|join|enrol|combine|get|receive)\w*|"
    r"\b(?:allowed|permitted|possible)\b|\b(?:le|rakh|chala|apply kar|nite|rakhte)\s+(?:sak|par|jab|jay)\w*|"
    r"(?:ले|लेने|रख|लिए|ली|लिया|चल|उठा|आवेदन कर|जुड़)[^।]{0,20}?(?:सक|रोक|मनाही)|अनुमति|"
    r"(?:নেওয়া|নিতে|রাখা|রাখতে|আবেদন করতে|চালাতে|গ্রহণ)[^।]{0,25}?(?:যায়|যাবে|যেতে|পার|সম্ভব|নিষেধ)"
)), re.I)
_NO_BAR = re.compile(unicodedata.normalize("NFC", (
    r"\b(?:no (?:restriction|bar|prohibition)|nothing (?:stops|prevents|bars))\b|(?:रोक|प्रतिबंध|मनाही) नहीं|"
    r"(?:নিষেধাজ্ঞা|বাধা) নেই"
)), re.I)
_REFUSED = re.compile(unicodedata.normalize("NFC", (
    r"\b(?:cannot|can['’]t|may not|not (?:be )?(?:allowed|permitted|possible))\b|\b(?:nahin?|na)\s+(?:le|rakh|sak|par)|"
    r"नहीं[^।]{0,25}?(?:सक|जा)|सक\S* नहीं|रोक है|मनाही है|যাবে না|যায় না|পারবেন না|নিষেধ|সম্ভব নয়"
)), re.I)
# Saying that it is not known is neither a yes nor a no.
_UNDECIDED = re.compile(unicodedata.normalize("NFC", (
    r"\bwhether\b|\b(?:ask|check|confirm)\b[^.]{0,40}\bif\b|\bki na\b|\bya nahin?\b|या नहीं|बारे में[^।]{0,30}?नहीं|"
    r"কি না|কিনা|(?:বিষয়ে|ব্যাপারে|সম্পর্কে)[^।]{0,30}?নেই"
)), re.I)
_LEADING_YES = re.compile(unicodedata.normalize("NFC", r"\W*(?:yes\b|haan\b|hyan\b|हाँ|हां|হ্যাঁ)"), re.I)


def combining_claims(text: str) -> set[str]:
    """Whether a reply says two schemes can ("yes") or cannot ("no") be held together."""

    claims = set()
    for sentence in SENTENCE_BREAK.split(unicodedata.normalize("NFC", text)):
        if not _TOGETHER.search(sentence) or (
            _UNDECIDED.search(sentence) and not _LEADING_YES.match(sentence)
        ):
            continue
        if _NO_BAR.search(sentence):
            claims.add("yes")
        elif _TAKING.search(sentence):
            claims.add("no" if _REFUSED.search(sentence) else "yes")
    return claims


# A Latin letter straight after an Indic one is a broken word; "Yojanaতে" is not.
_BROKEN_WORD = re.compile(r"[\u0900-\u0963\u0966-\u0d7f][A-Za-z]")


def written_in_locale(
    text: str,
    locale: SupportedLocale,
    scheme_names: Sequence[str] = (),
    known_words: frozenset[str] = frozenset(),
) -> bool:
    """Check the script of an answer, leaving out the scheme names kept in English."""

    block = _LOCALE_SCRIPT_BLOCKS.get(locale)
    if block is None:
        return True
    if _BROKEN_WORD.search(text):
        return False
    remaining = text
    for name in scheme_names:
        remaining = remaining.replace(name, " ")
    if known_words:
        # An answer made only of record words is still English.
        if not any(block[0] <= ord(character) <= block[1] for character in remaining):
            return False
        remaining = re.sub(
            r"[A-Za-z]+",
            lambda word: " " if word[0].casefold() in known_words or (word[0].isupper() and len(word[0]) > 1) else word[0],
            remaining,
        )
    letters = [character for character in remaining if character.isalpha()]
    if not letters:
        return True
    in_script = sum(block[0] <= ord(character) <= block[1] for character in letters)
    latin = sum(character.isascii() for character in letters)
    # A letter from a third script is a model glitch, even inside a correct sentence.
    if in_script + latin < len(letters):
        return False
    return in_script / len(letters) >= MIN_LOCALE_SCRIPT_SHARE


def _figure_at(text: str, start: int) -> float | None:
    token = _AMOUNT_TOKEN.match(text, start)
    return max(figures_in_text(token.group(0)), default=None) if token else None


def _amount_periods(text: str) -> dict[float, set[str]]:
    """Map each amount to the periods written next to it in the same clause."""

    text = _FREQUENCY_PATTERN.sub(" ", text)
    amounts = []
    for match in _NUMBER_PATTERN.finditer(text):
        value = _figure_at(text, match.start())
        if value is not None and value >= MIN_CHECKED_FIGURE:
            amounts.append((match.start(), match.end(), value))

    periods: dict[float, set[str]] = {}
    for index, (start, end, value) in enumerate(amounts):
        next_start = amounts[index + 1][0] if index + 1 < len(amounts) else len(text)
        after = _CLAUSE_BREAK.split(text[end:min(next_start, end + 40)], maxsplit=1)[0]
        previous_end = amounts[index - 1][1] if index else 0
        window = text[max(previous_end, start - 50):start]
        pieces = _CLAUSE_BREAK.split(window)
        # A period right after the previous amount describes that amount, not this one.
        follows_amount = len(pieces) == 1 and index > 0 and start - 50 <= previous_end
        found = periods.setdefault(value, set())
        for segment, pick, skip in ((after, min, -1), (pieces[-1], max, 2 if follows_amount else -1)):
            hits = [
                (match.start(), period)
                for period, pattern in _PERIOD_PATTERNS.items()
                for match in pattern.finditer(segment)
                if match.start() > skip
            ]
            if hits:
                found.add(pick(hits)[1])
    return periods


def _typed_figures(text: str) -> list[tuple[float, str | None, bool]]:
    """Each figure with its kind of unit (None if unitless) and whether it is a lone number word."""

    found = []
    for match in _FIGURE_PATTERN.finditer(text):
        word = match.group("word")
        if word:
            value = float(_WORD_VALUES[word.casefold()])
        elif match.group("digits"):
            value = _figure_at(text, match.start())
        else:
            value = max(figures_in_text(match.group(0)), default=None)
        if value is None:
            continue
        before = text[max(0, match.start() - 12):match.start()]
        unit = _UNIT_AFTER.match(text, match.end())
        kind = unit.lastgroup if unit else None
        if kind in ("year", "month", "day") and (
            value >= 1000
            # "500 monthly" says how often an amount is paid, not how long.
            or value >= 100
            and any(pattern.match(text, unit.start(kind)) for pattern in _PERIOD_PATTERNS.values())
        ):
            kind = None
        if _MONEY_BEFORE.search(before):
            kind = "money"
        elif _PERCENT_BEFORE.search(before):
            kind = "percent"
        found.append((value, kind, bool(word)))
    return found


def unsupported_figures(
    response_text: str,
    supporting_texts: Sequence[str],
) -> frozenset[float]:
    """Return amounts in an answer that the trusted texts do not contain or contradict."""

    support = "\n".join(supporting_texts)
    supported: dict[float, set[str | None]] = {}
    for value, kind, _ in _typed_figures(support):
        supported.setdefault(value, set()).add(kind)
    unsupported = set()
    for value, kind, is_word in _typed_figures(response_text):
        # "one day you may" is not a figure.
        if (is_word and (kind is None or value == 1)) or (kind is None and value < MIN_CHECKED_FIGURE):
            continue
        kinds = supported.get(value)
        # A unitless figure matches by number, but a percentage must be one in the evidence.
        if not kinds or not (
            kind is None or kind in kinds or (kind != "percent" and None in kinds)
        ):
            unsupported.add(value)
    known_periods = _amount_periods(support)
    wrong_period = {
        value
        for value, periods in _amount_periods(response_text).items()
        if periods and known_periods.get(value) and not periods & known_periods[value]
    }
    return frozenset(unsupported | wrong_period)


def urls(text: str) -> set[str]:
    return {url.rstrip(".,;:!?।*_/").casefold() for url in _URL_PATTERN.findall(text)}


def grounding_texts(state: Mapping[str, Any]) -> list[str]:
    """Trusted text an answer may quote; the raw conversation is deliberately left out."""

    texts = [
        str(item.get(key) or "")
        for item in state.get("evidence", [])
        for key in ("scheme_name", "supporting_text", "source_url")
    ]
    intent = state.get("intent")
    if intent in {"eligibility_navigation", "scheme_discovery"}:
        for criterion in state.get("eligibility_assessment", {}).get("criteria", []):
            texts.extend(str(criterion.get(key) or "") for key in ("evidence", "explanation", "expected"))
    if intent == "application_help":
        checklist = state.get("application_assistance", {}).get("checklist", {})
        texts.append(str(checklist.get("source_url") or ""))
        for item in checklist.get("items", []):
            texts.extend(str(item.get(key) or "") for key in ("title", "evidence"))
    texts.extend(
        str(fact.get("value"))
        for fact in state.get("profile_facts", [])
        if fact.get("status") == "user_asserted"
    )
    return texts


def single_question(text: str) -> str:
    """Drop everything after the first question when the text asks more than one."""

    # A "?" inside a web address is not a question.
    masked = _URL_PATTERN.sub(lambda match: "_" * len(match.group(0)), text)
    positions = [index for index, character in enumerate(masked) if character in QUESTION_MARKS]
    return text[:positions[0] + 1] if len(positions) > 1 else text


def trim_chat_questions(text: str, *, before_question: bool) -> str:
    """Drop a surplus closing question; an earlier one may be a joke's setup."""

    sentences = [part for part in SENTENCE_BREAK.split(text) if part]
    asks = [part.rstrip().endswith(tuple(QUESTION_MARKS)) for part in sentences]
    if before_question:
        return " ".join(sentences[:-1]) if asks and asks[-1] else text
    if sum(asks) < 2 or not asks[-1]:
        return text
    return sentences[0] if all(asks) else text[:text.rindex(sentences[-1])].rstrip()


def quoted_sentences(supporting_text: str) -> str:
    """Up to two whole sentences of a passage, never cut inside a sentence or number."""

    body = plain_scheme_text(_CHUNK_HEADER.sub("", supporting_text, count=1))
    lines = [line.strip() for line in body.split("\n") if line.strip()]
    sentences: list[str] = []
    for line_index, line in enumerate(lines):
        line = re.sub(r"^(?:[-*•]|\d{1,2}[.)])\s+", "", line)
        parts = SENTENCE_END.split(line)
        for part_index, part in enumerate(parts):
            # A list line without a full stop is complete only if another item follows it.
            whole_line = (
                part_index == len(parts) - 1
                and line_index < len(lines) - 1
                and len(part) >= 20
                and not part.endswith((":", ",", "-"))
                and not lines[line_index + 1][:1].islower()
            )
            if (part[:1].isupper() or part[:1].isdigit() or part.startswith("₹")) and (
                part.endswith((".", "!", "?")) or whole_line
            ):
                sentences.append(part if part.endswith((".", "!", "?")) else f"{part}.")

    quoted = ""
    count = 0
    for sentence in sentences:
        candidate = f"{quoted} {sentence}".strip()
        if len(candidate) > MAX_QUOTE_CHARS:
            if quoted:
                break
            continue
        quoted = candidate
        count += 1
        if count == MAX_QUOTE_SENTENCES:
            break
    return quoted
