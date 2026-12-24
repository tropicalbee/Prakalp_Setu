"""Hand-written replies in every supported language."""

from __future__ import annotations

from typing import Mapping

from api_contracts import SupportedLocale


SUPPORT_NEED_QUESTIONS: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "What kind of help do you need, such as education, work, healthcare, farming, or housing?",
    SupportedLocale.HINDI: "आपको किस तरह की मदद चाहिए, जैसे पढ़ाई, नौकरी, स्वास्थ्य, खेती या आवास?",
    SupportedLocale.BENGALI: "আপনার কী ধরনের সাহায্য দরকার, যেমন পড়াশোনা, চাকরি, চিকিৎসা, কৃষিকাজ বা বাসস্থান?",
    SupportedLocale.TAMIL: "கல்வி, வேலை, மருத்துவம், விவசாயம் அல்லது வீடு போன்ற எந்த வகை உதவி தேவை?",
    SupportedLocale.TELUGU: "విద్య, ఉద్యోగం, వైద్యం, వ్యవసాయం లేదా గృహం వంటి ఏ రకమైన సహాయం కావాలి?",
    SupportedLocale.MARATHI: "तुम्हाला कोणत्या प्रकारची मदत हवी आहे, जसे शिक्षण, नोकरी, आरोग्य, शेती किंवा घर?",
    SupportedLocale.GUJARATI: "તમને કેવા પ્રકારની મદદ જોઈએ છે, જેમ કે શિક્ષણ, નોકરી, આરોગ્ય, ખેતી કે રહેઠાણ?",
    SupportedLocale.MALAYALAM: "വിദ്യാഭ്യാസം, ജോലി, ചികിത്സ, കൃഷി അല്ലെങ്കിൽ വീട് തുടങ്ങിയ ഏത് തരത്തിലുള്ള സഹായമാണ് വേണ്ടത്?",
    SupportedLocale.PUNJABI: "ਤੁਹਾਨੂੰ ਕਿਸ ਕਿਸਮ ਦੀ ਮਦਦ ਚਾਹੀਦੀ ਹੈ, ਜਿਵੇਂ ਪੜ੍ਹਾਈ, ਨੌਕਰੀ, ਸਿਹਤ, ਖੇਤੀ ਜਾਂ ਘਰ?",
    SupportedLocale.ODIA: "ଆପଣଙ୍କୁ କେଉଁ ପ୍ରକାର ସାହାଯ୍ୟ ଦରକାର, ଯେପରିକି ଶିକ୍ଷା, ଚାକିରି, ଚିକିତ୍ସା, କୃଷି କିମ୍ବା ଘର?",
    SupportedLocale.ASSAMESE: "আপোনাক কেনেধৰণৰ সহায় লাগে, যেনে পঢ়া-শুনা, চাকৰি, চিকিৎসা, কৃষি বা বাসস্থান?",
}

NO_MATCH_RESPONSES: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "I could not find a reliable scheme match yet. What kind of help do you need?",
    SupportedLocale.HINDI: "अभी कोई भरोसेमंद योजना नहीं मिली। आपको किस तरह की मदद चाहिए?",
    SupportedLocale.BENGALI: "এখনও নির্ভরযোগ্য প্রকল্প মেলেনি। আপনার কী ধরনের সাহায্য দরকার?",
    SupportedLocale.TAMIL: "இன்னும் நம்பகமான திட்டம் கிடைக்கவில்லை. உங்களுக்கு எந்த வகை உதவி வேண்டும்?",
    SupportedLocale.TELUGU: "ఇంకా నమ్మదగిన పథకం దొరకలేదు. మీకు ఏ రకమైన సహాయం కావాలి?",
    SupportedLocale.MARATHI: "अजून विश्वासार्ह योजना सापडली नाही. तुम्हाला कोणत्या प्रकारची मदत हवी आहे?",
    SupportedLocale.GUJARATI: "હજુ વિશ્વસનીય યોજના મળી નથી. તમને કયા પ્રકારની મદદ જોઈએ છે?",
    SupportedLocale.MALAYALAM: "വിശ്വസനീയമായ പദ്ധതി ഇതുവരെ കണ്ടെത്താനായില്ല. ഏത് തരത്തിലുള്ള സഹായമാണ് വേണ്ടത്?",
    SupportedLocale.PUNJABI: "ਹਾਲੇ ਕੋਈ ਭਰੋਸੇਯੋਗ ਯੋਜਨਾ ਨਹੀਂ ਮਿਲੀ। ਤੁਹਾਨੂੰ ਕਿਸ ਤਰ੍ਹਾਂ ਦੀ ਮਦਦ ਚਾਹੀਦੀ ਹੈ?",
    SupportedLocale.ODIA: "ଏପର୍ଯ୍ୟନ୍ତ ଭରସାଯୋଗ୍ୟ ଯୋଜନା ମିଳିଲା ନାହିଁ। ଆପଣଙ୍କୁ କେଉଁ ପ୍ରକାର ସାହାଯ୍ୟ ଦରକାର?",
    SupportedLocale.ASSAMESE: "এতিয়াও বিশ্বাসযোগ্য আঁচনি পোৱা নগ'ল। আপোনাক কেনেধৰণৰ সহায় লাগে?",
}

EVIDENCE_ONLY_RESPONSES: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "I found {scheme}, but I could not write a checked summary right now. Please read the source details below.",
    SupportedLocale.HINDI: "मुझे {scheme} मिली, लेकिन अभी जाँचा हुआ सारांश नहीं बना सका। कृपया नीचे स्रोत का विवरण पढ़ें।",
    SupportedLocale.BENGALI: "আমি {scheme} পেয়েছি, কিন্তু এখন যাচাই করা সারাংশ দিতে পারছি না। নিচের উৎসের বিবরণ পড়ুন।",
    SupportedLocale.TAMIL: "{scheme} கிடைத்தது, ஆனால் இப்போது சரிபார்க்கப்பட்ட சுருக்கத்தை தர முடியவில்லை. கீழே உள்ள மூல விவரங்களைப் படியுங்கள்.",
    SupportedLocale.TELUGU: "{scheme} దొరికింది, కానీ ఇప్పుడు ధృవీకరించిన సారాంశం ఇవ్వలేకపోతున్నాను. దయచేసి కింద ఉన్న మూల వివరాలు చదవండి.",
    SupportedLocale.MARATHI: "मला {scheme} सापडली, पण आत्ता तपासलेला सारांश देता आला नाही. कृपया खालील स्रोताचा तपशील वाचा.",
    SupportedLocale.GUJARATI: "મને {scheme} મળી, પણ અત્યારે ચકાસાયેલ સારાંશ આપી શકતો નથી. કૃપા કરીને નીચેની સ્રોત વિગતો વાંચો.",
    SupportedLocale.MALAYALAM: "{scheme} കണ്ടെത്തി, പക്ഷേ ഇപ്പോൾ പരിശോധിച്ച സംഗ്രഹം നൽകാനായില്ല. താഴെയുള്ള ഉറവിട വിവരങ്ങൾ വായിക്കുക.",
    SupportedLocale.PUNJABI: "ਮੈਨੂੰ {scheme} ਮਿਲੀ, ਪਰ ਹੁਣੇ ਜਾਂਚਿਆ ਹੋਇਆ ਸਾਰ ਨਹੀਂ ਦੇ ਸਕਿਆ। ਕਿਰਪਾ ਕਰਕੇ ਹੇਠਾਂ ਸਰੋਤ ਦੇ ਵੇਰਵੇ ਪੜ੍ਹੋ।",
    SupportedLocale.ODIA: "ମୁଁ {scheme} ପାଇଲି, କିନ୍ତୁ ବର୍ତ୍ତମାନ ଯାଞ୍ଚ ହୋଇଥିବା ସାରାଂଶ ଦେଇପାରୁନାହିଁ। ଦୟାକରି ତଳେ ଥିବା ଉତ୍ସ ବିବରଣୀ ପଢ଼ନ୍ତୁ।",
    SupportedLocale.ASSAMESE: "মই {scheme} পালোঁ, কিন্তু এতিয়া পৰীক্ষিত সাৰাংশ দিব পৰা নাই। অনুগ্ৰহ কৰি তলৰ উৎসৰ বিৱৰণ পঢ়ক।",
}

# Each keeps the marker phrase that tests/evaluate_end_to_end.py counts as a fallback.
RECORD_TEXT_RESPONSES: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "{scheme}: this is text from the scheme record, in English, and must be verified. Please read the source details below.",
    SupportedLocale.HINDI: "{scheme}: यह योजना के रिकॉर्ड से लिया गया अंग्रेज़ी पाठ है, इसकी पुष्टि ज़रूर करें। कृपया नीचे स्रोत का विवरण पढ़ें।",
    SupportedLocale.BENGALI: "{scheme}: এটি প্রকল্পের রেকর্ড থেকে নেওয়া ইংরেজি লেখা, অবশ্যই যাচাই করে নিন। নিচের উৎসের বিবরণ পড়ুন।",
    SupportedLocale.TAMIL: "{scheme}: இது திட்டப் பதிவிலிருந்து எடுக்கப்பட்ட ஆங்கில உரை, சரிபார்க்க வேண்டும். கீழே உள்ள மூல விவரங்களைப் படியுங்கள்.",
    SupportedLocale.TELUGU: "{scheme}: ఇది పథకం రికార్డు నుండి తీసుకున్న ఆంగ్ల పాఠ్యం, దీన్ని ధృవీకరించుకోవాలి. దయచేసి కింద ఉన్న మూల వివరాలు చదవండి.",
    SupportedLocale.MARATHI: "{scheme}: हा योजनेच्या नोंदीतील इंग्रजी मजकूर आहे, त्याची खात्री करून घ्या. कृपया खालील स्रोताचा तपशील वाचा.",
    SupportedLocale.GUJARATI: "{scheme}: આ યોજનાના રેકોર્ડમાંથી લીધેલું અંગ્રેજી લખાણ છે, તેની ખાતરી કરી લો. કૃપા કરીને નીચેની સ્રોત વિગતો વાંચો.",
    SupportedLocale.MALAYALAM: "{scheme}: ഇത് പദ്ധതി രേഖയിൽ നിന്നുള്ള ഇംഗ്ലീഷ് വാചകമാണ്, ഇത് സ്ഥിരീകരിക്കണം. താഴെയുള്ള ഉറവിട വിവരങ്ങൾ വായിക്കുക.",
    SupportedLocale.PUNJABI: "{scheme}: ਇਹ ਯੋਜਨਾ ਦੇ ਰਿਕਾਰਡ ਤੋਂ ਲਈ ਗਈ ਅੰਗਰੇਜ਼ੀ ਲਿਖਤ ਹੈ, ਇਸ ਦੀ ਪੁਸ਼ਟੀ ਜ਼ਰੂਰ ਕਰੋ। ਕਿਰਪਾ ਕਰਕੇ ਹੇਠਾਂ ਸਰੋਤ ਦੇ ਵੇਰਵੇ ਪੜ੍ਹੋ।",
    SupportedLocale.ODIA: "{scheme}: ଏହା ଯୋଜନା ରେକର୍ଡରୁ ନିଆଯାଇଥିବା ଇଂରାଜୀ ପାଠ୍ୟ, ଏହାକୁ ଯାଞ୍ଚ କରନ୍ତୁ। ଦୟାକରି ତଳେ ଥିବା ଉତ୍ସ ବିବରଣୀ ପଢ଼ନ୍ତୁ।",
    SupportedLocale.ASSAMESE: "{scheme}: এইটো আঁচনিৰ ৰেকৰ্ডৰ পৰা লোৱা ইংৰাজী পাঠ, ইয়াক যাচাই কৰি লওক। অনুগ্ৰহ কৰি তলৰ উৎসৰ বিৱৰণ পঢ়ক।",
}

NAME_A_NEED_RESPONSES: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "That is fine. Tell me the name of a scheme or the kind of help you need, and I will search for it.",
    SupportedLocale.HINDI: "कोई बात नहीं। किसी योजना का नाम या आपको जैसी मदद चाहिए वह बताइए, मैं खोजूँगा।",
    SupportedLocale.BENGALI: "ঠিক আছে। কোনো প্রকল্পের নাম বা আপনার কী ধরনের সাহায্য দরকার তা বলুন, আমি খুঁজে দেখব।",
    SupportedLocale.TAMIL: "பரவாயில்லை. ஒரு திட்டத்தின் பெயரையோ உங்களுக்குத் தேவையான உதவியையோ சொல்லுங்கள், நான் தேடுகிறேன்.",
    SupportedLocale.TELUGU: "పర్వాలేదు. ఏదైనా పథకం పేరు లేదా మీకు కావాల్సిన సహాయం చెప్పండి, నేను వెతుకుతాను.",
    SupportedLocale.MARATHI: "हरकत नाही. एखाद्या योजनेचे नाव किंवा तुम्हाला हवी असलेली मदत सांगा, मी शोधतो.",
    SupportedLocale.GUJARATI: "વાંધો નહીં. કોઈ યોજનાનું નામ અથવા તમને કેવી મદદ જોઈએ છે તે કહો, હું શોધીશ.",
    SupportedLocale.MALAYALAM: "സാരമില്ല. ഒരു പദ്ധതിയുടെ പേരോ നിങ്ങൾക്ക് ആവശ്യമായ സഹായമോ പറയൂ, ഞാൻ തിരയാം.",
    SupportedLocale.PUNJABI: "ਕੋਈ ਗੱਲ ਨਹੀਂ। ਕਿਸੇ ਯੋਜਨਾ ਦਾ ਨਾਂ ਜਾਂ ਤੁਹਾਨੂੰ ਚਾਹੀਦੀ ਮਦਦ ਦੱਸੋ, ਮੈਂ ਲੱਭਾਂਗਾ।",
    SupportedLocale.ODIA: "ଠିକ୍ ଅଛି। କୌଣସି ଯୋଜନାର ନାମ କିମ୍ବା ଆପଣଙ୍କୁ ଦରକାରୀ ସାହାଯ୍ୟ କୁହନ୍ତୁ, ମୁଁ ଖୋଜିବି।",
    SupportedLocale.ASSAMESE: "ঠিক আছে। কোনো আঁচনিৰ নাম বা আপোনাক কেনে সহায় লাগে কওক, মই বিচাৰি চাম।",
}

PROGRESS_RESPONSES: Mapping[SupportedLocale, str] = {
    SupportedLocale.ENGLISH: "Your checklist is updated. {done} of {total} items are complete.",
    SupportedLocale.HINDI: "आपकी चेकलिस्ट अपडेट हो गई। {total} में से {done} काम पूरे हैं।",
    SupportedLocale.BENGALI: "আপনার চেকলিস্ট আপডেট হয়েছে। {total}টির মধ্যে {done}টি সম্পূর্ণ।",
    SupportedLocale.TAMIL: "உங்கள் பட்டியல் புதுப்பிக்கப்பட்டது. {total} இல் {done} முடிந்தது.",
    SupportedLocale.TELUGU: "మీ చెక్‌లిస్ట్ నవీకరించబడింది. {total}లో {done} పూర్తయ్యాయి.",
    SupportedLocale.MARATHI: "तुमची यादी अद्ययावत झाली. {total} पैकी {done} कामे पूर्ण झाली.",
    SupportedLocale.GUJARATI: "તમારી ચેકલિસ્ટ અપડેટ થઈ. {total} માંથી {done} કામ પૂર્ણ થયાં.",
    SupportedLocale.MALAYALAM: "നിങ്ങളുടെ ചെക്ക്‌ലിസ്റ്റ് പുതുക്കി. {total}-ൽ {done} പൂർത്തിയായി.",
    SupportedLocale.PUNJABI: "ਤੁਹਾਡੀ ਚੈੱਕਲਿਸਟ ਅੱਪਡੇਟ ਹੋ ਗਈ। {total} ਵਿੱਚੋਂ {done} ਪੂਰੇ ਹੋਏ।",
    SupportedLocale.ODIA: "ଆପଣଙ୍କ ଚେକଲିଷ୍ଟ ଅପଡେଟ୍ ହେଲା। {total} ମଧ୍ୟରୁ {done}ଟି ସମ୍ପୂର୍ଣ୍ଣ।",
    SupportedLocale.ASSAMESE: "আপোনাৰ চেকলিষ্ট আপডেট হ'ল। {total}টাৰ ভিতৰত {done}টা সম্পূৰ্ণ।",
}
