from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, replace
from typing import Literal, Mapping, Sequence

from api_contracts import SupportedLocale
from scheme_ingestion import plain_scheme_text


ChecklistKind = Literal["eligibility", "document", "application_step", "verification"]
ChecklistStatus = Literal["pending", "completed", "needs_review"]


@dataclass(frozen=True)
class ChecklistItem:
    item_id: str
    kind: ChecklistKind
    title: str
    status: ChecklistStatus
    can_complete: bool
    evidence: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ApplicationChecklist:
    scheme_id: str
    scheme_name: str
    source_url: str | None
    source_status: str
    items: tuple[ChecklistItem, ...]
    completed_count: int
    total_completable: int
    submission_mode: Literal["guidance_only"] = "guidance_only"

    def to_dict(self) -> dict[str, object]:
        return {
            "scheme_id": self.scheme_id,
            "scheme_name": self.scheme_name,
            "source_url": self.source_url,
            "source_status": self.source_status,
            "items": [item.to_dict() for item in self.items],
            "completed_count": self.completed_count,
            "total_completable": self.total_completable,
            "submission_mode": self.submission_mode,
        }


@dataclass(frozen=True)
class ApplicationAssistanceResult:
    checklist: ApplicationChecklist
    progress_updated: bool
    update_error: str | None
    action_blocked: bool
    safety_boundary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "checklist": self.checklist.to_dict(),
            "progress_updated": self.progress_updated,
            "update_error": self.update_error,
            "action_blocked": self.action_blocked,
            "safety_boundary": self.safety_boundary,
        }


_PROHIBITED_ACTION = re.compile(
    r"\b(?:submit|file|send)\b.{0,30}\b(?:application|form)\b|"
    r"\bapply\b.{0,20}\bfor me\b|"
    r"\b(?:handle|enter|read|bypass)\b.{0,20}\b(?:otp|captcha)\b|"
    r"\b(?:make|send|complete|pay)\b.{0,20}\b(?:payment|fee)\b|"
    r"\bupload\b",
    re.I,
)
_COMPLETE_STEP = re.compile(
    r"\b(?:mark\s+)?(?:step|item)\s*#?\s*(\d{1,2})\s*(?:as\s+)?(?:done|complete|completed)\b|"
    r"\b(?:completed|complete|done with)\s+(?:step|item)\s*#?\s*(\d{1,2})\b",
    re.I,
)
_REOPEN_STEP = re.compile(
    r"\b(?:reopen|undo|mark)\s+(?:step|item)\s*#?\s*(\d{1,2})\s*(?:as\s+)?(?:pending|incomplete)?\b",
    re.I,
)
_HEADER_PREFIXES = (
    "scheme name:",
    "ministry:",
    "applicable states:",
    "section:",
)


_TEXT: Mapping[SupportedLocale, Mapping[str, str]] = {
    SupportedLocale.ENGLISH: {
        "confirm": "Confirm eligibility condition: {text}",
        "resolve": "Resolve eligibility concern: {text}",
        "verify_all": "Verify every eligibility condition with the official authority",
        "prepare": "Prepare: {text}",
        "confirm_process": "Confirm the current process and deadline with the official department",
        "bad_number": "The checklist item number was not understood.",
        "no_item": "That checklist item number does not exist.",
        "official": "That condition requires official review and cannot be self-completed.",
        "boundary": "Guidance only: no submission, OTP, CAPTCHA, payment, or file upload is performed.",
    },
    SupportedLocale.HINDI: {
        "confirm": "पात्रता की इस शर्त की पुष्टि करें: {text}",
        "resolve": "पात्रता की इस समस्या को सुलझाएँ: {text}",
        "verify_all": "पात्रता की हर शर्त की पुष्टि आधिकारिक प्राधिकरण से करें",
        "prepare": "तैयार रखें: {text}",
        "confirm_process": "मौजूदा प्रक्रिया और अंतिम तिथि की पुष्टि आधिकारिक विभाग से करें",
        "bad_number": "सूची के आइटम का क्रमांक समझ नहीं आया।",
        "no_item": "सूची में इस क्रमांक का कोई आइटम नहीं है।",
        "official": "इस शर्त की आधिकारिक जाँच ज़रूरी है, आप इसे खुद पूरा नहीं कर सकते।",
        "boundary": "केवल मार्गदर्शन: कोई आवेदन जमा, OTP, CAPTCHA, भुगतान या फ़ाइल अपलोड नहीं किया जाता।",
    },
    SupportedLocale.BENGALI: {
        "confirm": "যোগ্যতার এই শর্তটি নিশ্চিত করুন: {text}",
        "resolve": "যোগ্যতার এই সমস্যাটি মেটান: {text}",
        "verify_all": "যোগ্যতার প্রতিটি শর্ত সরকারি কর্তৃপক্ষের কাছে যাচাই করুন",
        "prepare": "প্রস্তুত রাখুন: {text}",
        "confirm_process": "বর্তমান প্রক্রিয়া ও শেষ তারিখ সরকারি দপ্তর থেকে নিশ্চিত করুন",
        "bad_number": "তালিকার আইটেম নম্বরটি বোঝা যায়নি।",
        "no_item": "তালিকায় এই নম্বরের কোনো আইটেম নেই।",
        "official": "এই শর্তটির সরকারি যাচাই দরকার, আপনি নিজে এটি সম্পূর্ণ করতে পারবেন না।",
        "boundary": "শুধু নির্দেশনা: কোনো আবেদন জমা, OTP, CAPTCHA, অর্থপ্রদান বা ফাইল আপলোড করা হয় না।",
    },
    SupportedLocale.TAMIL: {
        "confirm": "இந்தத் தகுதி நிபந்தனையை உறுதிப்படுத்தவும்: {text}",
        "resolve": "இந்தத் தகுதிச் சிக்கலைத் தீர்க்கவும்: {text}",
        "verify_all": "ஒவ்வொரு தகுதி நிபந்தனையையும் அதிகாரப்பூர்வ அமைப்பிடம் சரிபார்க்கவும்",
        "prepare": "தயாராக வைக்கவும்: {text}",
        "confirm_process": "தற்போதைய நடைமுறையையும் கடைசி தேதியையும் அதிகாரப்பூர்வத் துறையிடம் உறுதிப்படுத்தவும்",
        "bad_number": "பட்டியல் உருப்படி எண் புரியவில்லை.",
        "no_item": "அந்த எண்ணில் பட்டியல் உருப்படி இல்லை.",
        "official": "இந்த நிபந்தனைக்கு அதிகாரப்பூர்வ ஆய்வு தேவை; நீங்களே முடித்ததாகக் குறிக்க முடியாது.",
        "boundary": "வழிகாட்டுதல் மட்டுமே: சமர்ப்பிப்பு, OTP, CAPTCHA, பணம் செலுத்துதல் அல்லது கோப்புப் பதிவேற்றம் எதுவும் செய்யப்படாது.",
    },
    SupportedLocale.TELUGU: {
        "confirm": "ఈ అర్హత షరతును నిర్ధారించండి: {text}",
        "resolve": "ఈ అర్హత సమస్యను పరిష్కరించండి: {text}",
        "verify_all": "ప్రతి అర్హత షరతును అధికారిక సంస్థతో ధృవీకరించండి",
        "prepare": "సిద్ధం చేసుకోండి: {text}",
        "confirm_process": "ప్రస్తుత విధానం, చివరి తేదీని అధికారిక శాఖతో నిర్ధారించండి",
        "bad_number": "జాబితా అంశం సంఖ్య అర్థం కాలేదు.",
        "no_item": "ఆ సంఖ్యతో జాబితాలో అంశం లేదు.",
        "official": "ఆ షరతుకు అధికారిక పరిశీలన అవసరం; మీరే పూర్తి చేసినట్లు గుర్తించలేరు.",
        "boundary": "మార్గదర్శకం మాత్రమే: దరఖాస్తు సమర్పణ, OTP, CAPTCHA, చెల్లింపు లేదా ఫైల్ అప్‌లోడ్ చేయబడదు.",
    },
    SupportedLocale.MARATHI: {
        "confirm": "पात्रतेच्या या अटीची खात्री करा: {text}",
        "resolve": "पात्रतेची ही अडचण सोडवा: {text}",
        "verify_all": "पात्रतेची प्रत्येक अट अधिकृत प्राधिकरणाकडून तपासा",
        "prepare": "तयार ठेवा: {text}",
        "confirm_process": "सध्याची प्रक्रिया आणि अंतिम तारीख अधिकृत विभागाकडून निश्चित करा",
        "bad_number": "यादीतील बाबीचा क्रमांक समजला नाही.",
        "no_item": "यादीत त्या क्रमांकाची बाब नाही.",
        "official": "त्या अटीसाठी अधिकृत तपासणी आवश्यक आहे; ती तुम्ही स्वतः पूर्ण करू शकत नाही.",
        "boundary": "केवळ मार्गदर्शन: अर्ज सादर करणे, OTP, CAPTCHA, पेमेंट किंवा फाइल अपलोड केले जात नाही.",
    },
    SupportedLocale.GUJARATI: {
        "confirm": "પાત્રતાની આ શરતની ખાતરી કરો: {text}",
        "resolve": "પાત્રતાની આ સમસ્યા ઉકેલો: {text}",
        "verify_all": "પાત્રતાની દરેક શરત સત્તાવાર સત્તામંડળ પાસે ચકાસો",
        "prepare": "તૈયાર રાખો: {text}",
        "confirm_process": "હાલની પ્રક્રિયા અને છેલ્લી તારીખ સત્તાવાર વિભાગ પાસે ખાતરી કરો",
        "bad_number": "યાદીની આઇટમનો નંબર સમજાયો નહીં.",
        "no_item": "યાદીમાં તે નંબરની કોઈ આઇટમ નથી.",
        "official": "તે શરત માટે સત્તાવાર તપાસ જરૂરી છે; તમે જાતે તેને પૂર્ણ કરી શકતા નથી.",
        "boundary": "માત્ર માર્ગદર્શન: કોઈ અરજી જમા, OTP, CAPTCHA, ચુકવણી અથવા ફાઇલ અપલોડ કરવામાં આવતી નથી.",
    },
    SupportedLocale.MALAYALAM: {
        "confirm": "ഈ അർഹതാ വ്യവസ്ഥ ഉറപ്പാക്കുക: {text}",
        "resolve": "ഈ അർഹതാ പ്രശ്നം പരിഹരിക്കുക: {text}",
        "verify_all": "എല്ലാ അർഹതാ വ്യവസ്ഥകളും ഔദ്യോഗിക അധികാരിയോട് സ്ഥിരീകരിക്കുക",
        "prepare": "തയ്യാറാക്കി വെക്കുക: {text}",
        "confirm_process": "നിലവിലെ നടപടിക്രമവും അവസാന തീയതിയും ഔദ്യോഗിക വകുപ്പിൽ നിന്ന് ഉറപ്പാക്കുക",
        "bad_number": "പട്ടികയിലെ ഇനത്തിന്റെ നമ്പർ മനസ്സിലായില്ല.",
        "no_item": "ആ നമ്പറിൽ പട്ടികയിൽ ഇനമില്ല.",
        "official": "ആ വ്യവസ്ഥയ്ക്ക് ഔദ്യോഗിക പരിശോധന ആവശ്യമാണ്; നിങ്ങൾക്ക് അത് സ്വയം പൂർത്തിയാക്കാനാവില്ല.",
        "boundary": "മാർഗനിർദേശം മാത്രം: അപേക്ഷ സമർപ്പണം, OTP, CAPTCHA, പണമടയ്ക്കൽ, ഫയൽ അപ്‌ലോഡ് എന്നിവ ചെയ്യുന്നില്ല.",
    },
    SupportedLocale.PUNJABI: {
        "confirm": "ਯੋਗਤਾ ਦੀ ਇਸ ਸ਼ਰਤ ਦੀ ਪੁਸ਼ਟੀ ਕਰੋ: {text}",
        "resolve": "ਯੋਗਤਾ ਦੀ ਇਹ ਸਮੱਸਿਆ ਹੱਲ ਕਰੋ: {text}",
        "verify_all": "ਯੋਗਤਾ ਦੀ ਹਰ ਸ਼ਰਤ ਸਰਕਾਰੀ ਅਥਾਰਟੀ ਤੋਂ ਤਸਦੀਕ ਕਰੋ",
        "prepare": "ਤਿਆਰ ਰੱਖੋ: {text}",
        "confirm_process": "ਮੌਜੂਦਾ ਪ੍ਰਕਿਰਿਆ ਅਤੇ ਆਖ਼ਰੀ ਤਾਰੀਖ ਸਰਕਾਰੀ ਵਿਭਾਗ ਤੋਂ ਪੱਕੀ ਕਰੋ",
        "bad_number": "ਸੂਚੀ ਦੀ ਆਈਟਮ ਦਾ ਨੰਬਰ ਸਮਝ ਨਹੀਂ ਆਇਆ।",
        "no_item": "ਸੂਚੀ ਵਿੱਚ ਉਸ ਨੰਬਰ ਦੀ ਕੋਈ ਆਈਟਮ ਨਹੀਂ ਹੈ।",
        "official": "ਉਸ ਸ਼ਰਤ ਲਈ ਸਰਕਾਰੀ ਜਾਂਚ ਜ਼ਰੂਰੀ ਹੈ; ਤੁਸੀਂ ਇਸਨੂੰ ਖੁਦ ਪੂਰਾ ਨਹੀਂ ਕਰ ਸਕਦੇ।",
        "boundary": "ਸਿਰਫ਼ ਮਾਰਗਦਰਸ਼ਨ: ਕੋਈ ਅਰਜ਼ੀ ਜਮ੍ਹਾਂ, OTP, CAPTCHA, ਭੁਗਤਾਨ ਜਾਂ ਫ਼ਾਈਲ ਅੱਪਲੋਡ ਨਹੀਂ ਕੀਤੀ ਜਾਂਦੀ।",
    },
    SupportedLocale.ODIA: {
        "confirm": "ଯୋଗ୍ୟତାର ଏହି ସର୍ତ୍ତ ନିଶ୍ଚିତ କରନ୍ତୁ: {text}",
        "resolve": "ଯୋଗ୍ୟତାର ଏହି ସମସ୍ୟା ସମାଧାନ କରନ୍ତୁ: {text}",
        "verify_all": "ଯୋଗ୍ୟତାର ପ୍ରତ୍ୟେକ ସର୍ତ୍ତ ସରକାରୀ କର୍ତ୍ତୃପକ୍ଷଙ୍କଠାରୁ ଯାଞ୍ଚ କରନ୍ତୁ",
        "prepare": "ପ୍ରସ୍ତୁତ ରଖନ୍ତୁ: {text}",
        "confirm_process": "ବର୍ତ୍ତମାନର ପ୍ରକ୍ରିୟା ଓ ଶେଷ ତାରିଖ ସରକାରୀ ବିଭାଗରୁ ନିଶ୍ଚିତ କରନ୍ତୁ",
        "bad_number": "ତାଲିକା ଆଇଟମ୍ ନମ୍ବର ବୁଝି ହେଲା ନାହିଁ।",
        "no_item": "ତାଲିକାରେ ସେହି ନମ୍ବରର କୌଣସି ଆଇଟମ୍ ନାହିଁ।",
        "official": "ସେହି ସର୍ତ୍ତ ପାଇଁ ସରକାରୀ ଯାଞ୍ଚ ଆବଶ୍ୟକ; ଆପଣ ନିଜେ ଏହାକୁ ସମ୍ପୂର୍ଣ୍ଣ କରିପାରିବେ ନାହିଁ।",
        "boundary": "କେବଳ ମାର୍ଗଦର୍ଶନ: କୌଣସି ଆବେଦନ ଦାଖଲ, OTP, CAPTCHA, ଦେୟ କିମ୍ବା ଫାଇଲ୍ ଅପଲୋଡ୍ କରାଯାଏ ନାହିଁ।",
    },
    SupportedLocale.ASSAMESE: {
        "confirm": "যোগ্যতাৰ এই চৰ্তটো নিশ্চিত কৰক: {text}",
        "resolve": "যোগ্যতাৰ এই সমস্যাটো সমাধান কৰক: {text}",
        "verify_all": "যোগ্যতাৰ প্ৰতিটো চৰ্ত চৰকাৰী কৰ্তৃপক্ষৰ পৰা পৰীক্ষা কৰক",
        "prepare": "সাজু কৰি ৰাখক: {text}",
        "confirm_process": "বৰ্তমানৰ প্ৰক্ৰিয়া আৰু শেষ তাৰিখ চৰকাৰী বিভাগৰ পৰা নিশ্চিত কৰক",
        "bad_number": "তালিকাৰ আইটেম নম্বৰটো বুজা নগ'ল।",
        "no_item": "তালিকাত সেই নম্বৰৰ কোনো আইটেম নাই।",
        "official": "সেই চৰ্তটোৰ বাবে চৰকাৰী পৰীক্ষা লাগিব; আপুনি নিজে ইয়াক সম্পূৰ্ণ কৰিব নোৱাৰে।",
        "boundary": "কেৱল নিৰ্দেশনা: কোনো আবেদন দাখিল, OTP, CAPTCHA, পৰিশোধ বা ফাইল আপল'ড কৰা নহয়।",
    },
}


def is_progress_message(message: str) -> bool:
    return bool(_COMPLETE_STEP.search(message) or _REOPEN_STEP.search(message))


def _item_id(scheme_id: str, kind: ChecklistKind, title: str) -> str:
    payload = f"{scheme_id}\0{kind}\0{title.casefold()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _item(
    scheme_id: str,
    kind: ChecklistKind,
    title: str,
    *,
    can_complete: bool = True,
    status: ChecklistStatus = "pending",
    evidence: str | None = None,
    key: str | None = None,
) -> ChecklistItem:
    def clean(value: str) -> str:
        return " ".join(value.split()).strip(" -*.")[:240]

    clean_title = clean(title)
    return ChecklistItem(
        # The key is the same in every language, so progress survives a language change.
        item_id=_item_id(scheme_id, kind, clean(key or title)),
        kind=kind,
        title=clean_title,
        status=status,
        can_complete=can_complete,
        evidence=evidence[:1_000] if evidence else None,
    )


def _application_steps(text: str) -> tuple[str, ...]:
    lines = []
    for raw_line in plain_scheme_text(text).splitlines():
        line = " ".join(re.sub(r"<[^>]+>", " ", raw_line).split()).strip()
        if not line or line.casefold().startswith(_HEADER_PREFIXES):
            continue
        line = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line).strip()
        if len(line) >= 8:
            lines.append(line)
    if len(lines) <= 1 and lines:
        sentence_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", lines[0])
        lines = [part.strip() for part in sentence_parts if len(part.strip()) >= 8]
    unique: list[str] = []
    seen: set[str] = set()
    for line in lines:
        normalized = line.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append(line)
        if len(unique) >= 12:
            break
    return tuple(unique)


def _restore_items(existing: Mapping[str, object] | None) -> dict[str, ChecklistStatus]:
    if not isinstance(existing, Mapping):
        return {}
    raw_items = existing.get("items")
    if not isinstance(raw_items, list):
        return {}
    statuses: dict[str, ChecklistStatus] = {}
    for raw_item in raw_items:
        if not isinstance(raw_item, Mapping):
            continue
        item_id = raw_item.get("item_id")
        status = raw_item.get("status")
        if isinstance(item_id, str) and status in {"pending", "completed", "needs_review"}:
            statuses[item_id] = status  # type: ignore[assignment]
    return statuses


def build_application_checklist(
    evidence: Sequence[Mapping[str, object]],
    *,
    existing: Mapping[str, object] | None = None,
    eligibility: Mapping[str, object] | None = None,
    locale: SupportedLocale = SupportedLocale.ENGLISH,
) -> ApplicationChecklist:
    text_for = _TEXT[locale]
    english = _TEXT[SupportedLocale.ENGLISH]
    if not evidence:
        raise ValueError("application checklist requires scheme evidence")
    selected = evidence[0]
    scheme_id = str(selected.get("scheme_id", "")).strip()
    scheme_name = str(selected.get("scheme_name", "")).strip()
    if not scheme_id or not scheme_name:
        raise ValueError("application evidence requires scheme identity")

    existing_statuses = _restore_items(existing)
    items: list[ChecklistItem] = []
    eligibility_criteria = eligibility.get("criteria") if isinstance(eligibility, Mapping) else None
    if isinstance(eligibility_criteria, list):
        for criterion in eligibility_criteria:
            if not isinstance(criterion, Mapping) or criterion.get("status") == "met":
                continue
            explanation = criterion.get("explanation")
            if not isinstance(explanation, str) or not explanation.strip():
                continue
            concern = "resolve" if criterion.get("status") == "not_met" else "confirm"
            title = text_for[concern].format(text=explanation)
            condition = (
                f"{criterion.get('fact_key')} {criterion['operator']} {criterion.get('expected')}"
                if criterion.get("operator")
                else str(criterion.get("evidence") or explanation)
            )
            items.append(
                _item(
                    scheme_id,
                    "eligibility",
                    title,
                    key=f"{concern} {condition}",
                    can_complete=False,
                    status="needs_review",
                    evidence=(
                        str(criterion["evidence"])
                        if isinstance(criterion.get("evidence"), str)
                        else None
                    ),
                )
            )
            if len(items) >= 8:
                break
    if not items:
        items.append(
            _item(
                scheme_id,
                "eligibility",
                text_for["verify_all"],
                key=english["verify_all"],
                can_complete=False,
                status="needs_review",
            )
        )

    documents: list[str] = []
    for source in evidence:
        if str(source.get("scheme_id", "")) != scheme_id:
            continue
        raw_documents = source.get("required_documents")
        if isinstance(raw_documents, list):
            for document in raw_documents:
                if isinstance(document, str) and document.strip() and document.casefold() not in {
                    item.casefold() for item in documents
                }:
                    documents.append(document.strip())
                if len(documents) >= 25:
                    break
    for document in documents:
        items.append(_item(
            scheme_id,
            "document",
            text_for["prepare"].format(text=document),
            key=english["prepare"].format(text=document),
        ))

    application_sources = [
        source
        for source in evidence
        if str(source.get("scheme_id", "")) == scheme_id
        and source.get("section") == "application"
    ]
    for source in application_sources:
        text = source.get("supporting_text")
        if not isinstance(text, str):
            continue
        for step in _application_steps(text):
            items.append(
                _item(
                    scheme_id,
                    "application_step",
                    step,
                    evidence=step,
                )
            )

    source_url = next(
        (
            str(source["source_url"])
            for source in evidence
            if str(source.get("scheme_id", "")) == scheme_id
            and isinstance(source.get("source_url"), str)
            and source.get("source_url")
        ),
        None,
    )
    source_status = str(selected.get("source_status", "unverified"))
    if source_status != "verified" or not source_url:
        items.append(
            _item(
                scheme_id,
                "verification",
                text_for["confirm_process"],
                key=english["confirm_process"],
                can_complete=False,
                status="needs_review",
            )
        )

    deduplicated: list[ChecklistItem] = []
    seen_ids: set[str] = set()
    for item in items:
        if not item.title or item.item_id in seen_ids:
            continue
        seen_ids.add(item.item_id)
        previous_status = existing_statuses.get(item.item_id)
        if item.can_complete and previous_status in {"pending", "completed"}:
            item = replace(item, status=previous_status)
        deduplicated.append(item)

    completed = sum(item.status == "completed" for item in deduplicated)
    total_completable = sum(item.can_complete for item in deduplicated)
    return ApplicationChecklist(
        scheme_id=scheme_id,
        scheme_name=scheme_name,
        source_url=source_url,
        source_status=source_status,
        items=tuple(deduplicated),
        completed_count=completed,
        total_completable=total_completable,
    )


def update_application_progress(
    checklist: ApplicationChecklist,
    message: str,
    *,
    locale: SupportedLocale = SupportedLocale.ENGLISH,
) -> tuple[ApplicationChecklist, bool, str | None]:
    complete_match = _COMPLETE_STEP.search(message)
    reopen_match = _REOPEN_STEP.search(message)
    match = complete_match or reopen_match
    if not match:
        return checklist, False, None
    index_text = next((group for group in match.groups() if group), None)
    if index_text is None:
        return checklist, False, _TEXT[locale]["bad_number"]
    index = int(index_text) - 1
    if not 0 <= index < len(checklist.items):
        return checklist, False, _TEXT[locale]["no_item"]
    selected = checklist.items[index]
    if not selected.can_complete:
        return checklist, False, _TEXT[locale]["official"]
    new_status: ChecklistStatus = "completed" if complete_match else "pending"
    if selected.status == new_status:
        return checklist, False, None
    return _with_status(checklist, index, new_status), True, None


def _with_status(
    checklist: ApplicationChecklist,
    index: int,
    status: ChecklistStatus,
) -> ApplicationChecklist:
    items = list(checklist.items)
    items[index] = replace(items[index], status=status)
    completed = sum(item.status == "completed" for item in items)
    return replace(checklist, items=tuple(items), completed_count=completed)


def restore_application_checklist(
    value: Mapping[str, object],
) -> ApplicationChecklist:
    scheme_id = value.get("scheme_id")
    scheme_name = value.get("scheme_name")
    raw_items = value.get("items")
    if not isinstance(scheme_id, str) or not scheme_id:
        raise ValueError("saved checklist has no scheme ID")
    if not isinstance(scheme_name, str) or not scheme_name:
        raise ValueError("saved checklist has no scheme name")
    if not isinstance(raw_items, list) or len(raw_items) > 50:
        raise ValueError("saved checklist items are invalid")
    items: list[ChecklistItem] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, Mapping):
            raise ValueError("saved checklist item is invalid")
        item_id = raw_item.get("item_id")
        kind = raw_item.get("kind")
        title = raw_item.get("title")
        status = raw_item.get("status")
        can_complete = raw_item.get("can_complete")
        if (
            not isinstance(item_id, str)
            or kind not in {"eligibility", "document", "application_step", "verification"}
            or not isinstance(title, str)
            or status not in {"pending", "completed", "needs_review"}
            or not isinstance(can_complete, bool)
        ):
            raise ValueError("saved checklist item fields are invalid")
        evidence = raw_item.get("evidence")
        items.append(
            ChecklistItem(
                item_id=item_id,
                kind=kind,  # type: ignore[arg-type]
                title=title,
                status=status,  # type: ignore[arg-type]
                can_complete=can_complete,
                evidence=evidence if isinstance(evidence, str) else None,
            )
        )
    completed = sum(item.status == "completed" for item in items)
    total_completable = sum(item.can_complete for item in items)
    source_url = value.get("source_url")
    return ApplicationChecklist(
        scheme_id=scheme_id,
        scheme_name=scheme_name,
        source_url=source_url if isinstance(source_url, str) else None,
        source_status=str(value.get("source_status", "unverified")),
        items=tuple(items),
        completed_count=completed,
        total_completable=total_completable,
    )


def set_item_completed(
    saved_checklist: Mapping[str, object],
    item_id: str,
    completed: bool,
    *,
    locale: SupportedLocale,
) -> ApplicationAssistanceResult:
    checklist = restore_application_checklist(saved_checklist)
    index = next(
        (position for position, item in enumerate(checklist.items) if item.item_id == item_id),
        None,
    )
    if index is None:
        raise ValueError(_TEXT[locale]["no_item"])
    if not checklist.items[index].can_complete:
        raise ValueError(_TEXT[locale]["official"])
    status: ChecklistStatus = "completed" if completed else "pending"
    changed = checklist.items[index].status != status
    return ApplicationAssistanceResult(
        checklist=_with_status(checklist, index, status),
        progress_updated=changed,
        update_error=None,
        action_blocked=False,
        safety_boundary=_TEXT[locale]["boundary"],
    )


def resume_application_assistance(
    saved_checklist: Mapping[str, object],
    message: str,
    *,
    locale: SupportedLocale = SupportedLocale.ENGLISH,
) -> ApplicationAssistanceResult:
    checklist = restore_application_checklist(saved_checklist)
    checklist, progress_updated, update_error = update_application_progress(
        checklist,
        message,
        locale=locale,
    )
    return ApplicationAssistanceResult(
        checklist=checklist,
        progress_updated=progress_updated,
        update_error=update_error,
        action_blocked=bool(_PROHIBITED_ACTION.search(message)),
        safety_boundary=_TEXT[locale]["boundary"],
    )


def prepare_application_assistance(
    evidence: Sequence[Mapping[str, object]],
    message: str,
    *,
    existing: Mapping[str, object] | None = None,
    eligibility: Mapping[str, object] | None = None,
    locale: SupportedLocale = SupportedLocale.ENGLISH,
) -> ApplicationAssistanceResult:
    checklist = build_application_checklist(
        evidence,
        existing=existing,
        eligibility=eligibility,
        locale=locale,
    )
    checklist, progress_updated, update_error = update_application_progress(
        checklist,
        message,
        locale=locale,
    )
    return ApplicationAssistanceResult(
        checklist=checklist,
        progress_updated=progress_updated,
        update_error=update_error,
        action_blocked=bool(_PROHIBITED_ACTION.search(message)),
        safety_boundary=_TEXT[locale]["boundary"],
    )
