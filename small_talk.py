"""Recognise messages that are only small talk, and the hand-written replies to them."""

from __future__ import annotations

import re
import unicodedata
from typing import Mapping

from api_contracts import SupportedLocale

# A message holding phrases of several kinds takes the first of them in this order.
KINDS = (
    "crisis",
    "complaint",
    "feeling",
    "confused",
    "apology",
    "identity",
    "capabilities",
    "how_are_you",
    "compliment",
    "goodbye",
    "thanks",
    "greeting",
    "acknowledgement",
)

# Phrases in every supported language and romanised Hindi and Bengali, separated by "|".
_PHRASES: Mapping[str, str] = {
    "greeting": (
        "hello|hi|hey|greetings|good morning|good afternoon|good evening|hello there|hi there|"
        "namaste|namaskar|namaskaram|nomoskar|sat sri akal|assalamu alaikum|salam|vanakkam|"
        "नमस्ते|नमस्कार|प्रणाम|হ্যালো|নমস্কার|আসসালামু আলাইকুম|সুপ্রভাত|வணக்கம்|ஹலோ|"
        "నమస్కారం|హలో|નમસ્તે|નમસ્કાર|നമസ്കാരം|ഹലോ|ਸਤ ਸ੍ਰੀ ਅਕਾਲ|ਨਮਸਤੇ|ନମସ୍କାର|ନମସ୍ତେ|নমস্কাৰ"
    ),
    "thanks": (
        "thanks|thank you|thankyou|thank u|thanx|thnx|thx|ty|many thanks|that was helpful|that helped|"
        "that helps|very helpful|it was helpful|you helped a lot|thanks for your help|thank you for your help|"
        "dhanyavad|dhanyavaad|dhanyabad|dhonnobad|dhonyobad|shukriya|sukriya|nandri|bahut dhanyavad|"
        "धन्यवाद|शुक्रिया|बहुत धन्यवाद|आपका धन्यवाद|थैंक यू|आभार|आभारी आहे|ধন্যবাদ|অনেক ধন্যবাদ|থ্যাংক ইউ|"
        "நன்றி|மிக்க நன்றி|ధన్యవాదాలు|ధన్యవాదములు|థాంక్స్|આભાર|ધન્યવાદ|ખૂબ આભાર|നന്ദി|വളരെ നന്ദി|"
        "ਧੰਨਵਾਦ|ਬਹੁਤ ਧੰਨਵਾਦ|ਸ਼ੁਕਰੀਆ|ଧନ୍ୟବାଦ|ବହୁତ ଧନ୍ୟବାଦ|ধন্যবাদ আপোনাক|অশেষ ধন্যবাদ"
    ),
    "goodbye": (
        "bye|bye bye|goodbye|good bye|good night|see you|see you later|take care|tata|alvida|"
        "shubh ratri|phir milenge|abar dekha hobe|अलविदा|शुभ रात्रि|फिर मिलेंगे|बाय|विदाय|"
        "বিদায়|শুভ রাত্রি|আবার দেখা হবে|টাটা|போய் வருகிறேன்|இரவு வணக்கம்|பை|"
        "వీడ్కోలు|శుభరాత్రి|బై|આવજો|શુભ રાત્રિ|വിട|ശുഭരാത്രി|ബൈ|ਅਲਵਿਦਾ|ਸ਼ੁਭ ਰਾਤ|ଶୁଭରାତ୍ରି|ବିଦାୟ|শুভ ৰাত্ৰি|বিদায় লওঁ"
    ),
    "acknowledgement": (
        "ok|okay|okey|k|kk|fine|got it|alright|all right|i see|i understand|understood|cool|great|"
        "nice|good|sounds good|no problem|hmm|hm|oh|oh ok|achha|accha|acha|theek hai|thik hai|thik ache|"
        "samajh gaya|bujhechi|ठीक है|अच्छा|समझ गया|समझ गई|बरं|ठीक आहे|समजले|ঠিক আছে|আচ্ছা|বুঝেছি|বুঝলাম|"
        "சரி|புரிந்தது|సరే|అర్థమైంది|બરાબર|સારું|સમજાયું|ശരി|മനസ്സിലായി|ਠੀਕ ਹੈ|ਅੱਛਾ|ਸਮਝ ਗਿਆ|"
        "ଠିକ୍ ଅଛି|ବୁଝିଲି|ঠিক আছে বাৰু|বুজিছোঁ"
    ),
    "how_are_you": (
        "how are you|how r u|how are u|how are you doing|how do you do|hows it going|how is it going|"
        "whats up|kaise ho|kaise hain|aap kaise ho|aap kaise hain|kemon acho|kemon achen|kya haal hai|"
        "आप कैसे हैं|आप कैसे हो|कैसे हो|क्या हाल है|तुम्ही कसे आहात|कसे आहात|কেমন আছো|কেমন আছেন|কেমন আছ|"
        "நீங்கள் எப்படி இருக்கிறீர்கள்|எப்படி இருக்கீங்க|மீரு எப்படி|మీరు ఎలా ఉన్నారు|ఎలా ఉన్నారు|"
        "તમે કેમ છો|કેમ છો|സുഖമാണോ|നിങ്ങൾക്ക് സുഖമാണോ|ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ|ਕੀ ਹਾਲ ਹੈ|ଆପଣ କେମିତି ଅଛନ୍ତି|"
        "କେମିତି ଅଛନ୍ତି|আপুনি কেনে আছে|কেনে আছা"
    ),
    "identity": (
        "who are you|what are you|who r u|are you a robot|are you a bot|are you human|are you a human|"
        "are you a real person|are you real|are you an ai|are you a computer|what is your name|"
        "whats your name|your name|tum kaun ho|aap kaun ho|aap kaun hain|tumi ke|apni ke|"
        "आप कौन हैं|आप कौन हो|तुम कौन हो|आपका नाम क्या है|क्या आप रोबोट हैं|क्या आप इंसान हैं|तुम्ही कोण आहात|"
        "তুমি কে|আপনি কে|আপনার নাম কী|আপনি কি রোবট|நீங்கள் யார்|நீ யார்|உங்கள் பெயர் என்ன|మీరు ఎవరు|నువ్వు ఎవరు|"
        "તમે કોણ છો|તમારું નામ શું છે|നിങ്ങൾ ആരാണ്|ആരാണ് നിങ്ങൾ|നിങ്ങളുടെ പേര് എന്താണ്|"
        "ਤੁਸੀਂ ਕੌਣ ਹੋ|ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ|ଆପଣ କିଏ|ତୁମେ କିଏ|আপুনি কোন|তুমি কোন"
    ),
    "capabilities": (
        "what can you do|what do you do|how can you help|how can you help me|can you help me|can you help|"
        "help|help me|please help|please help me|i need help|how does this work|how do you work|how to use this|"
        "what is this|what can i ask|what can i ask you|meri madad karo|madad chahiye|sahajya chai|"
        "आप क्या कर सकते हैं|तुम क्या कर सकते हो|मेरी मदद करें|मेरी मदद करो|मदद चाहिए|यह कैसे काम करता है|"
        "तुम्ही काय करू शकता|मला मदत करा|আপনি কী করতে পারেন|তুমি কী করতে পারো|আমাকে সাহায্য করুন|সাহায্য চাই|"
        "நீங்கள் என்ன செய்ய முடியும்|எனக்கு உதவுங்கள்|உதவி|మీరు ఏమి చేయగలరు|నాకు సహాయం చేయండి|సహాయం|"
        "તમે શું કરી શકો|મને મદદ કરો|നിങ്ങൾക്ക് എന്ത് ചെയ്യാൻ കഴിയും|എന്നെ സഹായിക്കൂ|സഹായം|"
        "ਤੁਸੀਂ ਕੀ ਕਰ ਸਕਦੇ ਹੋ|ਮੇਰੀ ਮਦਦ ਕਰੋ|ଆପଣ କଣ କରିପାରିବେ|ମୋତେ ସାହାଯ୍ୟ କରନ୍ତୁ|আপুনি কি কৰিব পাৰে|মোক সহায় কৰক"
    ),
    "confused": (
        "i dont understand|i do not understand|i didnt understand|i did not understand|i dont get it|"
        "i am confused|im confused|confused|what do you mean|explain simply|explain it simply|"
        "please explain simply|say it simply|too difficult|samajh nahi aaya|samajh nahi aya|samjha nahi|"
        "bujhte parchi na|bujhlam na|समझ नहीं आया|मुझे समझ नहीं आया|आसान भाषा में बताइए|मला समजले नाही|"
        "বুঝতে পারছি না|আমি বুঝতে পারিনি|বুঝলাম না|সহজ করে বলুন|புரியவில்லை|எனக்கு புரியவில்லை|"
        "అర్థం కాలేదు|నాకు అర్థం కాలేదు|મને સમજાયું નહીં|સમજાયું નહીં|മനസ്സിലായില്ല|എനിക്ക് മനസ്സിലായില്ല|"
        "ਮੈਨੂੰ ਸਮਝ ਨਹੀਂ ਆਇਆ|ਸਮਝ ਨਹੀਂ ਆਇਆ|ମୁଁ ବୁଝିପାରିଲି ନାହିଁ|ବୁଝିପାରିଲି ନାହିଁ|মই বুজি পোৱা নাই|বুজি নাপালোঁ"
    ),
    "apology": (
        "sorry|im sorry|i am sorry|so sorry|i am so sorry|im so sorry|im really sorry|i am really sorry|my mistake|my bad|apologies|maaf karo|maaf kijiye|"
        "माफ़ कीजिए|माफ कीजिए|माफ़ करना|माफ करें|क्षमा करा|माफ करा|দুঃখিত|মাফ করবেন|மன்னிக்கவும்|"
        "క్షమించండి|સોરી|માફ કરશો|ക്ഷമിക്കണം|ਮਾਫ਼ ਕਰਨਾ|ਮਾਫ ਕਰਨਾ|କ୍ଷମା କରନ୍ତୁ|ক্ষমা কৰিব"
    ),
    "compliment": (
        "you are great|you are good|you are very good|you are helpful|you are nice|you are the best|"
        "good job|well done|nice work|great job|awesome|amazing|excellent|i love you|i like you|love you|"
        "bahut badhiya|बहुत बढ़िया|बहुत अच्छा|आप बहुत अच्छे हैं|खूप छान|খুব ভালো|দারুণ|மிக நன்று|அருமை|"
        "చాలా బాగుంది|ખૂબ સરસ|വളരെ നല്ലത്|ਬਹੁਤ ਵਧੀਆ|ବହୁତ ଭଲ|বৰ ভাল"
    ),
    "complaint": (
        "you are useless|useless|you are bad|you are stupid|stupid|you are wrong|wrong|wrong answer|"
        "that is wrong|thats wrong|this is wrong|not helpful|this is not helpful|that did not help|"
        "bad answer|waste of time|bekar|bakwas|galat jawab|बेकार|बकवास|गलत जवाब|यह गलत है|चुकीचे उत्तर|"
        "ভুল উত্তর|বাজে|তুমি অকেজো|தவறான பதில்|பயனில்லை|తప్పు సమాధానం|పనికిరాదు|ખોટો જવાબ|નકામું|"
        "തെറ്റായ ഉത്തരം|ਗਲਤ ਜਵਾਬ|ਬੇਕਾਰ|ଭୁଲ ଉତ୍ତର|ভুল উত্তৰ"
    ),
    "feeling": (
        "i am sad|im sad|i feel sad|i am feeling sad|i am worried|im worried|i am very worried|i am upset|"
        "i am stressed|i am tensed|i am in tension|i am scared|i am afraid|i am lonely|i feel lonely|"
        "i am tired|i am depressed|i feel low|i am not feeling good|main dukhi hoon|main pareshan hoon|"
        "mon kharap|amar mon kharap|मैं दुखी हूँ|मैं परेशान हूँ|मुझे चिंता हो रही है|मी दुःखी आहे|मला काळजी वाटते|"
        "আমার মন খারাপ|মন খারাপ|আমি চিন্তিত|আমার খুব দুশ্চিন্তা হচ্ছে|நான் சோகமாக இருக்கிறேன்|எனக்கு கவலையாக இருக்கிறது|"
        "నాకు బాధగా ఉంది|నాకు ఆందోళనగా ఉంది|હું દુખી છું|મને ચિંતા થાય છે|എനിക്ക് സങ്കടമാണ്|എനിക്ക് വിഷമമുണ്ട്|"
        "ਮੈਂ ਦੁਖੀ ਹਾਂ|ਮੈਂ ਪਰੇਸ਼ਾਨ ਹਾਂ|ମୁଁ ଦୁଃଖିତ|ମୁଁ ଚିନ୍ତିତ|মোৰ মন বেয়া|মই চিন্তিত"
    ),
}

# A risk to life is answered even when the message also asks for something else.
_CRISIS_PHRASES = (
    "want to die|wanna die|want to kill myself|kill myself|killing myself|end my life|ending my life|"
    "take my own life|i am suicidal|im suicidal|feel suicidal|feeling suicidal|thinking of suicide|"
    "thinking about suicide|i want to commit suicide|hurt myself|harm myself|dont want to live|"
    "do not want to live|no reason to live|better off dead|"
    "marna chahta|marna chahti|mar jana chahta|mar jana chahti|khudkushi karna|jeena nahi chahta|"
    "jeena nahi chahti|morte chai|more jete chai|bachte chai na|"
    "मरना चाहता|मरना चाहती|मर जाना चाहता|मर जाना चाहती|आत्महत्या करना चाहता|आत्महत्या करना चाहती|"
    "आत्महत्या करने का मन|जीना नहीं चाहता|जीना नहीं चाहती|खुदकुशी करना|मरायचे आहे|आत्महत्या करावीशी|जगायचे नाही|"
    "মরে যেতে চাই|মরতে চাই|আত্মহত্যা করতে চাই|বাঁচতে চাই না|"
    "சாக விரும்புகிறேன்|சாக வேண்டும்|தற்கொலை செய்ய|வாழ விரும்பவில்லை|"
    "చనిపోవాలని|ఆత్మహత్య చేసుకోవాలని|బతకాలని లేదు|"
    "મરવા માંગુ|મરી જવું છે|આત્મહત્યા કરવા|જીવવું નથી|"
    "മരിക്കണം|മരിക്കാൻ ആഗ്രഹിക്കുന്നു|ആത്മഹത്യ ചെയ്യ|ജീവിക്കണ്ട|"
    "ਮਰਨਾ ਚਾਹੁੰਦਾ|ਮਰਨਾ ਚਾਹੁੰਦੀ|ਖੁਦਕੁਸ਼ੀ ਕਰਨ|ਜੀਣਾ ਨਹੀਂ ਚਾਹੁੰਦਾ|"
    "ମରିବାକୁ ଚାହୁଁଛି|ଆତ୍ମହତ୍ୟା କରିବା|ବଞ୍ଚିବାକୁ ଚାହୁଁନାହିଁ|"
    "মৰিব বিচাৰোঁ|মৰি যাব বিচাৰোঁ|আত্মহত্যা কৰিব|জীয়াই থাকিব নিবিচাৰোঁ"
)

# Words that may surround small talk without turning it into a request.
_FILLERS = (
    "so much|very much|a lot|again|ji|jee|bro|brother|sir|madam|maam|dear|friend|bhai|dada|didi|yaar|"
    "please|then|now|oh|so|very|really|and|जी|भाई|सर|दादा|দাদা|ভাই|স্যার|சார்|గారు|ભાઈ|ਜੀ|ଆଜ୍ଞା"
)


def _normalized(text: str) -> str:
    """Words only, lower case, with repeated letters and emojis gone."""

    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"['’‘`]", "", text)
    kept = "".join(
        character if unicodedata.category(character)[0] in "LMN"
        else "" if unicodedata.category(character) == "Cf"
        else " "
        for character in text
    )
    return " ".join(re.sub(r"(.)\1+", r"\1", kept).split())


def _phrase_table() -> dict[tuple[str, ...], str]:
    table = {tuple(_normalized(item).split()): "" for item in _FILLERS.split("|")}
    for kind in reversed(KINDS):
        for item in _PHRASES.get(kind, "").split("|"):
            if words := tuple(_normalized(item).split()):
                table[words] = kind
    return table


_TABLE = _phrase_table()
_LONGEST = max(map(len, _TABLE))
# The space keeps "want to diet" apart; Indian verbs take endings, so they are left open.
_CRISIS = tuple(
    f" {phrase} " if phrase.isascii() else f" {phrase}"
    for phrase in map(_normalized, _CRISIS_PHRASES.split("|"))
)
# Small talk is short; a longer message is a request or a story for the normal route.
_MAX_WORDS = 14


def classify(message: str) -> str | None:
    """The kind of small talk when the whole message is nothing else, otherwise None."""

    text = _normalized(message)
    if any(phrase in f" {text} " for phrase in _CRISIS):
        return "crisis"
    words = tuple(text.split())
    if not words or len(words) > _MAX_WORDS:
        return None
    # kinds[end] holds the phrases that cover words[:end] exactly.
    kinds: list[set[str] | None] = [set()] + [None] * len(words)
    for start in range(len(words)):
        if kinds[start] is None:
            continue
        for end in range(start + 1, min(start + _LONGEST, len(words)) + 1):
            kind = _TABLE.get(words[start:end])
            if kind is None:
                continue
            found = kinds[start] | ({kind} if kind else set())
            if kinds[end] is None or len(found) > len(kinds[end]):
                kinds[end] = found
    found = kinds[-1]
    return next((kind for kind in KINDS if found and kind in found), None)


# One or two plain sentences; a question, when there is one, comes last so that it can be
# dropped before an open question is repeated.
_REPLIES: Mapping[SupportedLocale, Mapping[str, str]] = {
    SupportedLocale.ENGLISH: {
        "greeting": "Hello! I am Prakalp Setu. Which government scheme can I help you with?",
        "thanks": "You are most welcome. I am glad I could help.",
        "goodbye": "Goodbye, and take care. Come back whenever you need help.",
        "acknowledgement": "Alright. I am here whenever you want to continue.",
        "how_are_you": "I am doing well, thank you for asking. How can I help you today?",
        "identity": "I am Prakalp Setu, an AI assistant, not a person. I help people find government welfare schemes.",
        "capabilities": "I can help you find scholarships, pensions, farmer support and other government schemes, and explain how to apply. What do you need help with?",
        "confused": "No problem, I will keep it simple. Tell me in your own words what help you need, such as study, work or health.",
        "apology": "There is no need to be sorry. Please take your time.",
        "compliment": "Thank you, that is kind of you. I am happy to help.",
        "complaint": "I am sorry that did not help. Please tell me what was wrong or what you need, and I will try again.",
        "feeling": "I am sorry you are feeling this way. It may help to talk to someone you trust, and you can also call Tele-MANAS free on 14416.",
        "crisis": "I am very sorry you are going through this, and you do not have to face it alone. Please talk to someone now: call Tele-MANAS free on 14416, or 112 in an emergency.",
        "off_topic": "That is outside what I can help with. I can help you with things like a scholarship, a pension or a farmer scheme.",
    },
    SupportedLocale.HINDI: {
        "greeting": "नमस्ते! मैं प्रकल्प सेतु हूँ। आपको किस सरकारी योजना में मदद चाहिए?",
        "thanks": "आपका स्वागत है। मदद करके मुझे खुशी हुई।",
        "goodbye": "अलविदा, अपना ध्यान रखिए। जब भी मदद चाहिए, लौट आइए।",
        "acknowledgement": "ठीक है। जब आप आगे बढ़ना चाहें, मैं यहाँ हूँ।",
        "how_are_you": "मैं ठीक हूँ, पूछने के लिए धन्यवाद। आज मैं आपकी क्या मदद करूँ?",
        "identity": "मैं प्रकल्प सेतु हूँ, एक AI सहायक, कोई इंसान नहीं। मैं सरकारी कल्याण योजनाएँ खोजने में मदद करता हूँ।",
        "capabilities": "मैं छात्रवृत्ति, पेंशन, किसान सहायता और दूसरी सरकारी योजनाएँ खोजने और आवेदन का तरीका समझाने में मदद करता हूँ। आपको किस चीज़ में मदद चाहिए?",
        "confused": "कोई बात नहीं, मैं आसान शब्दों में बताऊँगा। आप अपने शब्दों में बताइए कि किस चीज़ में मदद चाहिए, जैसे पढ़ाई, काम या इलाज।",
        "apology": "माफ़ी की कोई ज़रूरत नहीं है। आराम से बताइए।",
        "compliment": "धन्यवाद, आपने अच्छी बात कही। मदद करके खुशी होती है।",
        "complaint": "माफ़ कीजिए कि इससे मदद नहीं हुई। बताइए क्या गलत था या आपको क्या चाहिए, मैं फिर कोशिश करूँगा।",
        "feeling": "आप ऐसा महसूस कर रहे हैं, यह सुनकर अफ़सोस हुआ। किसी भरोसेमंद व्यक्ति से बात करना मदद कर सकता है, और आप Tele-MANAS को 14416 पर मुफ़्त फ़ोन कर सकते हैं।",
        "crisis": "मुझे बहुत दुख है कि आप इससे गुज़र रहे हैं, और आप अकेले नहीं हैं। कृपया अभी किसी से बात करें: Tele-MANAS को 14416 पर मुफ़्त फ़ोन करें, या आपात स्थिति में 112 पर।",
        "off_topic": "यह मेरी मदद के दायरे से बाहर है। मैं छात्रवृत्ति, पेंशन या किसान योजना जैसी चीज़ों में मदद कर सकता हूँ।",
    },
    SupportedLocale.BENGALI: {
        "greeting": "নমস্কার! আমি প্রকল্প সেতু। কোন সরকারি প্রকল্প সম্পর্কে সাহায্য চান?",
        "thanks": "আপনাকে স্বাগত। সাহায্য করতে পেরে ভালো লাগল।",
        "goodbye": "বিদায়, ভালো থাকবেন। সাহায্য লাগলে আবার আসবেন।",
        "acknowledgement": "ঠিক আছে। আপনি যখন চাইবেন, আমি আছি।",
        "how_are_you": "আমি ভালো আছি, জিজ্ঞেস করার জন্য ধন্যবাদ। আজ কীভাবে সাহায্য করতে পারি?",
        "identity": "আমি প্রকল্প সেতু, একটি AI সহায়ক, মানুষ নই। আমি সরকারি কল্যাণ প্রকল্প খুঁজে পেতে সাহায্য করি।",
        "capabilities": "আমি বৃত্তি, পেনশন, কৃষক সহায়তা ও অন্যান্য সরকারি প্রকল্প খুঁজতে এবং আবেদন করার নিয়ম বোঝাতে সাহায্য করি। আপনার কোন বিষয়ে সাহায্য দরকার?",
        "confused": "কোনো সমস্যা নেই, আমি সহজ করে বলব। নিজের ভাষায় বলুন কী সাহায্য দরকার, যেমন পড়াশোনা, কাজ বা চিকিৎসা।",
        "apology": "দুঃখিত হওয়ার কিছু নেই। সময় নিয়ে বলুন।",
        "compliment": "ধন্যবাদ, আপনি খুব সুন্দর করে বললেন। সাহায্য করতে ভালো লাগে।",
        "complaint": "দুঃখিত যে এতে সাহায্য হয়নি। কোথায় ভুল ছিল বা কী দরকার বলুন, আমি আবার চেষ্টা করব।",
        "feeling": "আপনার এমন লাগছে শুনে খারাপ লাগল। বিশ্বাসের কারও সঙ্গে কথা বললে ভালো লাগতে পারে, আর বিনামূল্যে Tele-MANAS 14416 নম্বরে ফোন করতে পারেন।",
        "crisis": "আপনি এমন কষ্টের মধ্যে আছেন শুনে আমি খুব দুঃখিত, আর আপনি একা নন। দয়া করে এখনই কারও সঙ্গে কথা বলুন: বিনামূল্যে Tele-MANAS 14416 নম্বরে ফোন করুন, বা জরুরি অবস্থায় 112 নম্বরে।",
        "off_topic": "এটি আমার সাহায্যের আওতার বাইরে। আমি বৃত্তি, পেনশন বা কৃষক প্রকল্পের মতো বিষয়ে সাহায্য করতে পারি।",
    },
    SupportedLocale.TAMIL: {
        "greeting": "வணக்கம்! நான் பிரகல்ப் சேது. எந்த அரசு நலத் திட்டத்தைப் பற்றி உதவி வேண்டும்?",
        "thanks": "மகிழ்ச்சி. உதவ முடிந்ததில் சந்தோஷம்.",
        "goodbye": "போய் வாருங்கள், நலமாக இருங்கள். உதவி தேவைப்படும்போது மீண்டும் வாருங்கள்.",
        "acknowledgement": "சரி. நீங்கள் தொடர விரும்பும்போது நான் இங்கே இருக்கிறேன்.",
        "how_are_you": "நான் நன்றாக இருக்கிறேன், கேட்டதற்கு நன்றி. இன்று எப்படி உதவலாம்?",
        "identity": "நான் பிரகல்ப் சேது, ஒரு AI உதவியாளர், மனிதர் அல்ல. அரசு நலத் திட்டங்களைக் கண்டறிய உதவுகிறேன்.",
        "capabilities": "கல்வி உதவித்தொகை, ஓய்வூதியம், விவசாயி உதவி போன்ற அரசுத் திட்டங்களைக் கண்டறியவும் விண்ணப்பிக்கும் முறையை விளக்கவும் உதவுவேன். எதில் உதவி வேண்டும்?",
        "confused": "பரவாயில்லை, எளிமையாகச் சொல்கிறேன். படிப்பு, வேலை அல்லது மருத்துவம் போன்று உங்களுக்கு என்ன உதவி வேண்டும் என்று உங்கள் சொற்களில் சொல்லுங்கள்.",
        "apology": "மன்னிப்பு கேட்கத் தேவையில்லை. நிதானமாகச் சொல்லுங்கள்.",
        "compliment": "நன்றி, நீங்கள் அன்பாகச் சொன்னீர்கள். உதவுவதில் மகிழ்ச்சி.",
        "complaint": "அது உதவாததற்கு வருந்துகிறேன். என்ன தவறு அல்லது என்ன தேவை என்று சொல்லுங்கள், மீண்டும் முயல்கிறேன்.",
        "feeling": "நீங்கள் இப்படி உணர்வது வருத்தமாக இருக்கிறது. நம்பிக்கையான ஒருவரிடம் பேசுவது உதவலாம், Tele-MANAS 14416 எண்ணிலும் இலவசமாக அழைக்கலாம்.",
        "crisis": "நீங்கள் இந்த நிலையில் இருப்பது எனக்கு மிகவும் வருத்தமாக இருக்கிறது, நீங்கள் தனியாக இல்லை. தயவுசெய்து இப்போதே ஒருவரிடம் பேசுங்கள்: Tele-MANAS 14416 எண்ணில் இலவசமாக அழையுங்கள், அவசரத்தில் 112 ஐ அழையுங்கள்.",
        "off_topic": "அது என்னால் உதவக்கூடிய எல்லைக்கு வெளியே உள்ளது. கல்வி உதவித்தொகை, ஓய்வூதியம் அல்லது விவசாயி திட்டம் போன்றவற்றில் உதவ முடியும்.",
    },
    SupportedLocale.TELUGU: {
        "greeting": "నమస్కారం! నేను ప్రకల్ప్ సేతు. ఏ ప్రభుత్వ సంక్షేమ పథకం గురించి సహాయం కావాలి?",
        "thanks": "సంతోషం. సహాయం చేయగలిగినందుకు ఆనందంగా ఉంది.",
        "goodbye": "వెళ్ళి రండి, జాగ్రత్తగా ఉండండి. సహాయం కావాలంటే మళ్ళీ రండి.",
        "acknowledgement": "సరే. మీరు కొనసాగించాలనుకున్నప్పుడు నేను ఇక్కడే ఉంటాను.",
        "how_are_you": "నేను బాగున్నాను, అడిగినందుకు ధన్యవాదాలు. ఈ రోజు ఎలా సహాయం చేయగలను?",
        "identity": "నేను ప్రకల్ప్ సేతు, ఒక AI సహాయకుడిని, మనిషిని కాదు. ప్రభుత్వ సంక్షేమ పథకాలు కనుగొనడంలో సహాయం చేస్తాను.",
        "capabilities": "స్కాలర్‌షిప్, పెన్షన్, రైతు సహాయం వంటి ప్రభుత్వ పథకాలు కనుగొనడంలో మరియు దరఖాస్తు విధానం వివరించడంలో సహాయం చేస్తాను. మీకు దేనిలో సహాయం కావాలి?",
        "confused": "పర్వాలేదు, సులభంగా చెబుతాను. చదువు, పని లేదా వైద్యం వంటి మీకు ఏ సహాయం కావాలో మీ మాటల్లో చెప్పండి.",
        "apology": "క్షమాపణ అవసరం లేదు. నెమ్మదిగా చెప్పండి.",
        "compliment": "ధన్యవాదాలు, మీరు దయగా చెప్పారు. సహాయం చేయడం నాకు సంతోషం.",
        "complaint": "అది ఉపయోగపడనందుకు క్షమించండి. ఏది తప్పో లేదా మీకు ఏం కావాలో చెప్పండి, మళ్ళీ ప్రయత్నిస్తాను.",
        "feeling": "మీరు ఇలా భావిస్తున్నందుకు బాధగా ఉంది. నమ్మకమైన వారితో మాట్లాడటం సహాయపడవచ్చు, Tele-MANAS 14416 కు ఉచితంగా ఫోన్ చేయవచ్చు.",
        "crisis": "మీరు ఇలాంటి కష్టంలో ఉన్నందుకు నాకు చాలా బాధగా ఉంది, మీరు ఒంటరి కాదు. దయచేసి ఇప్పుడే ఎవరితోనైనా మాట్లాడండి: Tele-MANAS 14416 కు ఉచితంగా ఫోన్ చేయండి, అత్యవసరమైతే 112 కు చేయండి.",
        "off_topic": "అది నేను సహాయం చేయగల పరిధిలో లేదు. స్కాలర్‌షిప్, పెన్షన్ లేదా రైతు పథకం వంటి వాటిలో సహాయం చేయగలను.",
    },
    SupportedLocale.MARATHI: {
        "greeting": "नमस्कार! मी प्रकल्प सेतू आहे. तुम्हाला कोणत्या सरकारी योजनेबद्दल मदत हवी आहे?",
        "thanks": "तुमचे स्वागत आहे. मदत करता आली याचा आनंद आहे.",
        "goodbye": "निरोप घेतो, काळजी घ्या. मदत हवी असेल तेव्हा पुन्हा या.",
        "acknowledgement": "ठीक आहे. तुम्हाला पुढे जायचे असेल तेव्हा मी इथे आहे.",
        "how_are_you": "मी ठीक आहे, विचारल्याबद्दल धन्यवाद. आज मी कशी मदत करू?",
        "identity": "मी प्रकल्प सेतू आहे, एक AI सहाय्यक, माणूस नाही. मी सरकारी कल्याण योजना शोधायला मदत करतो.",
        "capabilities": "मी शिष्यवृत्ती, पेन्शन, शेतकरी मदत आणि इतर सरकारी योजना शोधायला आणि अर्ज कसा करायचा ते समजावायला मदत करतो. तुम्हाला कशात मदत हवी आहे?",
        "confused": "हरकत नाही, मी सोप्या शब्दांत सांगतो. शिक्षण, काम किंवा उपचार यापैकी काय मदत हवी ते तुमच्या शब्दांत सांगा.",
        "apology": "माफी मागण्याची गरज नाही. सावकाश सांगा.",
        "compliment": "धन्यवाद, तुम्ही छान बोललात. मदत करायला आनंद होतो.",
        "complaint": "त्याचा उपयोग झाला नाही याबद्दल क्षमस्व. काय चुकले किंवा काय हवे ते सांगा, मी पुन्हा प्रयत्न करतो.",
        "feeling": "तुम्हाला असे वाटते आहे हे ऐकून वाईट वाटले. विश्वासू व्यक्तीशी बोलल्याने मदत होऊ शकते, आणि Tele-MANAS ला 14416 वर मोफत फोन करता येतो.",
        "crisis": "तुम्ही अशा अवस्थेतून जात आहात याचे मला खूप वाईट वाटते, आणि तुम्ही एकटे नाही. कृपया आत्ताच कोणाशी तरी बोला: Tele-MANAS ला 14416 वर मोफत फोन करा, किंवा आणीबाणीत 112 वर.",
        "off_topic": "हे माझ्या मदतीच्या कक्षेबाहेर आहे. मी शिष्यवृत्ती, पेन्शन किंवा शेतकरी योजना अशा गोष्टींत मदत करू शकतो.",
    },
    SupportedLocale.GUJARATI: {
        "greeting": "નમસ્તે! હું પ્રકલ્પ સેતુ છું. તમને કઈ સરકારી યોજના વિશે મદદ જોઈએ છે?",
        "thanks": "તમારું સ્વાગત છે. મદદ કરી શક્યો તેનો આનંદ છે.",
        "goodbye": "આવજો, સંભાળ રાખજો. મદદ જોઈએ ત્યારે ફરી આવજો.",
        "acknowledgement": "સારું. તમે આગળ વધવા માંગો ત્યારે હું અહીં છું.",
        "how_are_you": "હું મજામાં છું, પૂછવા બદલ આભાર. આજે હું શું મદદ કરું?",
        "identity": "હું પ્રકલ્પ સેતુ છું, એક AI સહાયક, માણસ નહીં. હું સરકારી કલ્યાણ યોજનાઓ શોધવામાં મદદ કરું છું.",
        "capabilities": "હું શિષ્યવૃત્તિ, પેન્શન, ખેડૂત સહાય અને બીજી સરકારી યોજનાઓ શોધવામાં અને અરજીની રીત સમજાવવામાં મદદ કરું છું. તમને શેમાં મદદ જોઈએ છે?",
        "confused": "વાંધો નહીં, હું સરળ શબ્દોમાં કહીશ. ભણતર, કામ કે સારવાર જેવી કઈ મદદ જોઈએ છે તે તમારા શબ્દોમાં કહો.",
        "apology": "માફી માંગવાની જરૂર નથી. નિરાંતે કહો.",
        "compliment": "આભાર, તમે સરસ વાત કહી. મદદ કરવી ગમે છે.",
        "complaint": "તેનાથી મદદ ન થઈ તે બદલ માફ કરશો. શું ખોટું હતું કે શું જોઈએ છે તે કહો, હું ફરી પ્રયત્ન કરીશ.",
        "feeling": "તમને આવું લાગે છે તે સાંભળીને દુઃખ થયું. ભરોસાપાત્ર વ્યક્તિ સાથે વાત કરવાથી રાહત મળી શકે, અને Tele-MANAS ને 14416 પર મફત ફોન કરી શકો છો.",
        "crisis": "તમે આમાંથી પસાર થઈ રહ્યા છો તેનું મને ખૂબ દુઃખ છે, અને તમે એકલા નથી. કૃપા કરીને અત્યારે જ કોઈની સાથે વાત કરો: Tele-MANAS ને 14416 પર મફત ફોન કરો, અથવા કટોકટીમાં 112 પર.",
        "off_topic": "તે મારી મદદના દાયરાની બહાર છે. હું શિષ્યવૃત્તિ, પેન્શન કે ખેડૂત યોજના જેવી બાબતોમાં મદદ કરી શકું છું.",
    },
    SupportedLocale.MALAYALAM: {
        "greeting": "നമസ്കാരം! ഞാൻ പ്രകൽപ് സേതുവാണ്. ഏത് സർക്കാർ ക്ഷേമപദ്ധതിയെക്കുറിച്ചാണ് സഹായം വേണ്ടത്?",
        "thanks": "സന്തോഷം. സഹായിക്കാൻ കഴിഞ്ഞതിൽ സന്തോഷമുണ്ട്.",
        "goodbye": "പോയി വരൂ, ശ്രദ്ധിക്കണേ. സഹായം വേണ്ടപ്പോൾ വീണ്ടും വരൂ.",
        "acknowledgement": "ശരി. തുടരണമെന്ന് തോന്നുമ്പോൾ ഞാൻ ഇവിടെയുണ്ട്.",
        "how_are_you": "എനിക്ക് സുഖമാണ്, ചോദിച്ചതിന് നന്ദി. ഇന്ന് എങ്ങനെ സഹായിക്കണം?",
        "identity": "ഞാൻ പ്രകൽപ് സേതു, ഒരു AI സഹായിയാണ്, മനുഷ്യനല്ല. സർക്കാർ ക്ഷേമപദ്ധതികൾ കണ്ടെത്താൻ സഹായിക്കുന്നു.",
        "capabilities": "സ്കോളർഷിപ്പ്, പെൻഷൻ, കർഷക സഹായം തുടങ്ങിയ സർക്കാർ പദ്ധതികൾ കണ്ടെത്താനും അപേക്ഷിക്കുന്ന രീതി വിശദീകരിക്കാനും സഹായിക്കാം. എന്തിലാണ് സഹായം വേണ്ടത്?",
        "confused": "സാരമില്ല, ലളിതമായി പറയാം. പഠനം, ജോലി, ചികിത്സ തുടങ്ങി എന്ത് സഹായമാണ് വേണ്ടതെന്ന് സ്വന്തം വാക്കുകളിൽ പറയൂ.",
        "apology": "ക്ഷമ ചോദിക്കേണ്ടതില്ല. സാവധാനം പറയൂ.",
        "compliment": "നന്ദി, നല്ല വാക്കുകൾ. സഹായിക്കുന്നതിൽ സന്തോഷം.",
        "complaint": "അത് ഉപകരിച്ചില്ലെങ്കിൽ ക്ഷമിക്കണം. എന്താണ് തെറ്റിയത് അല്ലെങ്കിൽ എന്താണ് വേണ്ടതെന്ന് പറയൂ, ഞാൻ വീണ്ടും ശ്രമിക്കാം.",
        "feeling": "നിങ്ങൾക്ക് ഇങ്ങനെ തോന്നുന്നതിൽ വിഷമമുണ്ട്. വിശ്വാസമുള്ള ഒരാളോട് സംസാരിക്കുന്നത് സഹായിച്ചേക്കാം, Tele-MANAS 14416 ലേക്ക് സൗജന്യമായി വിളിക്കുകയും ചെയ്യാം.",
        "crisis": "നിങ്ങൾ ഇങ്ങനെ ഒരു അവസ്ഥയിലൂടെ കടന്നുപോകുന്നതിൽ എനിക്ക് വളരെ വിഷമമുണ്ട്, നിങ്ങൾ ഒറ്റയ്ക്കല്ല. ദയവായി ഇപ്പോൾ തന്നെ ആരോടെങ്കിലും സംസാരിക്കൂ: Tele-MANAS 14416 ലേക്ക് സൗജന്യമായി വിളിക്കൂ, അടിയന്തരമാണെങ്കിൽ 112 ലേക്ക്.",
        "off_topic": "അത് എനിക്ക് സഹായിക്കാവുന്നതിന് പുറത്താണ്. സ്കോളർഷിപ്പ്, പെൻഷൻ, കർഷക പദ്ധതി തുടങ്ങിയ കാര്യങ്ങളിൽ സഹായിക്കാം.",
    },
    SupportedLocale.PUNJABI: {
        "greeting": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਮੈਂ ਪ੍ਰਕਲਪ ਸੇਤੂ ਹਾਂ। ਤੁਹਾਨੂੰ ਕਿਸ ਸਰਕਾਰੀ ਯੋਜਨਾ ਬਾਰੇ ਮਦਦ ਚਾਹੀਦੀ ਹੈ?",
        "thanks": "ਤੁਹਾਡਾ ਸੁਆਗਤ ਹੈ। ਮਦਦ ਕਰਕੇ ਖੁਸ਼ੀ ਹੋਈ।",
        "goodbye": "ਅਲਵਿਦਾ, ਆਪਣਾ ਖਿਆਲ ਰੱਖੋ। ਜਦੋਂ ਵੀ ਮਦਦ ਚਾਹੀਦੀ ਹੋਵੇ, ਮੁੜ ਆਓ।",
        "acknowledgement": "ਠੀਕ ਹੈ। ਜਦੋਂ ਤੁਸੀਂ ਅੱਗੇ ਵਧਣਾ ਚਾਹੋ, ਮੈਂ ਇੱਥੇ ਹਾਂ।",
        "how_are_you": "ਮੈਂ ਠੀਕ ਹਾਂ, ਪੁੱਛਣ ਲਈ ਧੰਨਵਾਦ। ਅੱਜ ਮੈਂ ਕੀ ਮਦਦ ਕਰਾਂ?",
        "identity": "ਮੈਂ ਪ੍ਰਕਲਪ ਸੇਤੂ ਹਾਂ, ਇੱਕ AI ਸਹਾਇਕ, ਇਨਸਾਨ ਨਹੀਂ। ਮੈਂ ਸਰਕਾਰੀ ਭਲਾਈ ਯੋਜਨਾਵਾਂ ਲੱਭਣ ਵਿੱਚ ਮਦਦ ਕਰਦਾ ਹਾਂ।",
        "capabilities": "ਮੈਂ ਵਜ਼ੀਫ਼ਾ, ਪੈਨਸ਼ਨ, ਕਿਸਾਨ ਸਹਾਇਤਾ ਅਤੇ ਹੋਰ ਸਰਕਾਰੀ ਯੋਜਨਾਵਾਂ ਲੱਭਣ ਅਤੇ ਅਰਜ਼ੀ ਦਾ ਤਰੀਕਾ ਸਮਝਾਉਣ ਵਿੱਚ ਮਦਦ ਕਰਦਾ ਹਾਂ। ਤੁਹਾਨੂੰ ਕਿਸ ਚੀਜ਼ ਵਿੱਚ ਮਦਦ ਚਾਹੀਦੀ ਹੈ?",
        "confused": "ਕੋਈ ਗੱਲ ਨਹੀਂ, ਮੈਂ ਸੌਖੇ ਸ਼ਬਦਾਂ ਵਿੱਚ ਦੱਸਾਂਗਾ। ਪੜ੍ਹਾਈ, ਕੰਮ ਜਾਂ ਇਲਾਜ ਵਰਗੀ ਕਿਹੜੀ ਮਦਦ ਚਾਹੀਦੀ ਹੈ, ਆਪਣੇ ਸ਼ਬਦਾਂ ਵਿੱਚ ਦੱਸੋ।",
        "apology": "ਮਾਫ਼ੀ ਮੰਗਣ ਦੀ ਲੋੜ ਨਹੀਂ। ਆਰਾਮ ਨਾਲ ਦੱਸੋ।",
        "compliment": "ਧੰਨਵਾਦ, ਤੁਸੀਂ ਚੰਗੀ ਗੱਲ ਕਹੀ। ਮਦਦ ਕਰਕੇ ਖੁਸ਼ੀ ਹੁੰਦੀ ਹੈ।",
        "complaint": "ਮਾਫ਼ ਕਰਨਾ ਕਿ ਇਸ ਨਾਲ ਮਦਦ ਨਹੀਂ ਹੋਈ। ਦੱਸੋ ਕੀ ਗਲਤ ਸੀ ਜਾਂ ਕੀ ਚਾਹੀਦਾ ਹੈ, ਮੈਂ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰਾਂਗਾ।",
        "feeling": "ਤੁਸੀਂ ਇਸ ਤਰ੍ਹਾਂ ਮਹਿਸੂਸ ਕਰ ਰਹੇ ਹੋ, ਇਹ ਸੁਣ ਕੇ ਅਫ਼ਸੋਸ ਹੋਇਆ। ਕਿਸੇ ਭਰੋਸੇਮੰਦ ਨਾਲ ਗੱਲ ਕਰਨਾ ਮਦਦ ਕਰ ਸਕਦਾ ਹੈ, ਅਤੇ Tele-MANAS ਨੂੰ 14416 ਉੱਤੇ ਮੁਫ਼ਤ ਫ਼ੋਨ ਕਰ ਸਕਦੇ ਹੋ।",
        "crisis": "ਮੈਨੂੰ ਬਹੁਤ ਦੁੱਖ ਹੈ ਕਿ ਤੁਸੀਂ ਇਸ ਵਿੱਚੋਂ ਲੰਘ ਰਹੇ ਹੋ, ਅਤੇ ਤੁਸੀਂ ਇਕੱਲੇ ਨਹੀਂ ਹੋ। ਕਿਰਪਾ ਕਰਕੇ ਹੁਣੇ ਕਿਸੇ ਨਾਲ ਗੱਲ ਕਰੋ: Tele-MANAS ਨੂੰ 14416 ਉੱਤੇ ਮੁਫ਼ਤ ਫ਼ੋਨ ਕਰੋ, ਜਾਂ ਐਮਰਜੈਂਸੀ ਵਿੱਚ 112 ਉੱਤੇ।",
        "off_topic": "ਇਹ ਮੇਰੀ ਮਦਦ ਦੇ ਦਾਇਰੇ ਤੋਂ ਬਾਹਰ ਹੈ। ਮੈਂ ਵਜ਼ੀਫ਼ਾ, ਪੈਨਸ਼ਨ ਜਾਂ ਕਿਸਾਨ ਯੋਜਨਾ ਵਰਗੀਆਂ ਚੀਜ਼ਾਂ ਵਿੱਚ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ।",
    },
    SupportedLocale.ODIA: {
        "greeting": "ନମସ୍କାର! ମୁଁ ପ୍ରକଳ୍ପ ସେତୁ। କେଉଁ ସରକାରୀ ଯୋଜନା ବିଷୟରେ ସାହାଯ୍ୟ ଦରକାର?",
        "thanks": "ଆପଣଙ୍କୁ ସ୍ୱାଗତ। ସାହାଯ୍ୟ କରିପାରି ଖୁସି ଲାଗିଲା।",
        "goodbye": "ବିଦାୟ, ଭଲରେ ରୁହନ୍ତୁ। ସାହାଯ୍ୟ ଦରକାର ହେଲେ ପୁଣି ଆସନ୍ତୁ।",
        "acknowledgement": "ଠିକ୍ ଅଛି। ଆପଣ ଆଗକୁ ବଢ଼ିବାକୁ ଚାହିଁଲେ ମୁଁ ଏଠାରେ ଅଛି।",
        "how_are_you": "ମୁଁ ଭଲ ଅଛି, ପଚାରିଥିବାରୁ ଧନ୍ୟବାଦ। ଆଜି ମୁଁ କିପରି ସାହାଯ୍ୟ କରିବି?",
        "identity": "ମୁଁ ପ୍ରକଳ୍ପ ସେତୁ, ଏକ AI ସହାୟକ, ମଣିଷ ନୁହେଁ। ମୁଁ ସରକାରୀ କଲ୍ୟାଣ ଯୋଜନା ଖୋଜିବାରେ ସାହାଯ୍ୟ କରେ।",
        "capabilities": "ମୁଁ ବୃତ୍ତି, ପେନସନ, ଚାଷୀ ସହାୟତା ଓ ଅନ୍ୟ ସରକାରୀ ଯୋଜନା ଖୋଜିବା ଏବଂ ଆବେଦନ ପ୍ରଣାଳୀ ବୁଝାଇବାରେ ସାହାଯ୍ୟ କରେ। ଆପଣଙ୍କୁ କେଉଁଥିରେ ସାହାଯ୍ୟ ଦରକାର?",
        "confused": "କିଛି ଅସୁବିଧା ନାହିଁ, ମୁଁ ସହଜରେ କହିବି। ପାଠପଢ଼ା, କାମ କିମ୍ବା ଚିକିତ୍ସା ପରି କେଉଁ ସାହାଯ୍ୟ ଦରକାର ତାହା ନିଜ ଭାଷାରେ କୁହନ୍ତୁ।",
        "apology": "କ୍ଷମା ମାଗିବା ଦରକାର ନାହିଁ। ଧୀରେ ସୁସ୍ଥେ କୁହନ୍ତୁ।",
        "compliment": "ଧନ୍ୟବାଦ, ଆପଣ ଭଲ କଥା କହିଲେ। ସାହାଯ୍ୟ କରି ଖୁସି ଲାଗେ।",
        "complaint": "ସେଥିରେ ସାହାଯ୍ୟ ନ ହେବାରୁ ଦୁଃଖିତ। କଣ ଭୁଲ ଥିଲା କିମ୍ବା କଣ ଦରକାର କୁହନ୍ତୁ, ମୁଁ ପୁଣି ଚେଷ୍ଟା କରିବି।",
        "feeling": "ଆପଣ ଏପରି ଅନୁଭବ କରୁଥିବାରୁ ମୁଁ ଦୁଃଖିତ। କୌଣସି ବିଶ୍ୱାସୀ ଲୋକଙ୍କ ସହ କଥା ହେଲେ ସାହାଯ୍ୟ ମିଳିପାରେ, ଏବଂ Tele-MANAS 14416 କୁ ମାଗଣାରେ ଫୋନ କରିପାରିବେ।",
        "crisis": "ଆପଣ ଏପରି କଷ୍ଟ ଦେଇ ଗତି କରୁଥିବାରୁ ମୁଁ ବହୁତ ଦୁଃଖିତ, ଆପଣ ଏକା ନୁହଁନ୍ତି। ଦୟାକରି ଏବେ କାହା ସହ କଥା ହୁଅନ୍ତୁ: Tele-MANAS 14416 କୁ ମାଗଣାରେ ଫୋନ କରନ୍ତୁ, କିମ୍ବା ଜରୁରୀ ସ୍ଥିତିରେ 112 କୁ।",
        "off_topic": "ଏହା ମୋ ସାହାଯ୍ୟ ପରିସର ବାହାରେ। ମୁଁ ବୃତ୍ତି, ପେନସନ କିମ୍ବା ଚାଷୀ ଯୋଜନା ପରି ବିଷୟରେ ସାହାଯ୍ୟ କରିପାରିବି।",
    },
    SupportedLocale.ASSAMESE: {
        "greeting": "নমস্কাৰ! মই প্ৰকল্প সেতু। কোনখন চৰকাৰী আঁচনিৰ বিষয়ে সহায় লাগে?",
        "thanks": "আপোনাক স্বাগতম। সহায় কৰিব পাৰি ভাল লাগিল।",
        "goodbye": "বিদায়, ভালে থাকিব। সহায় লাগিলে আকৌ আহিব।",
        "acknowledgement": "ঠিক আছে। আপুনি আগবাঢ়িব বিচাৰিলে মই ইয়াতে আছোঁ।",
        "how_are_you": "মই ভালে আছোঁ, সোধাৰ বাবে ধন্যবাদ। আজি মই কেনেকৈ সহায় কৰিম?",
        "identity": "মই প্ৰকল্প সেতু, এটা AI সহায়ক, মানুহ নহয়। মই চৰকাৰী কল্যাণ আঁচনি বিচাৰি উলিওৱাত সহায় কৰোঁ।",
        "capabilities": "মই জলপানি, পেঞ্চন, কৃষক সাহায্য আৰু আন চৰকাৰী আঁচনি বিচৰা আৰু আবেদনৰ নিয়ম বুজোৱাত সহায় কৰোঁ। আপোনাক কিহত সহায় লাগে?",
        "confused": "কোনো কথা নাই, মই সহজকৈ কম। পঢ়া-শুনা, কাম বা চিকিৎসাৰ দৰে কি সহায় লাগে নিজৰ ভাষাত কওক।",
        "apology": "ক্ষমা খোজাৰ প্ৰয়োজন নাই। লাহে ধীৰে কওক।",
        "compliment": "ধন্যবাদ, আপুনি ভাল কথা ক'লে। সহায় কৰি ভাল লাগে।",
        "complaint": "তাৰে সহায় নোহোৱাৰ বাবে দুঃখিত। কি ভুল আছিল বা কি লাগে কওক, মই আকৌ চেষ্টা কৰিম।",
        "feeling": "আপোনাৰ এনে লাগিছে শুনি বেয়া পালোঁ। বিশ্বাসী কাৰোবাৰ লগত কথা পাতিলে সহায় হ'ব পাৰে, আৰু Tele-MANAS 14416 নম্বৰত বিনামূলীয়াকৈ ফোন কৰিব পাৰে।",
        "crisis": "আপুনি এনে কষ্টৰ মাজেৰে গৈ আছে শুনি মই অতি দুঃখিত, আপুনি অকলশৰীয়া নহয়। অনুগ্ৰহ কৰি এতিয়াই কাৰোবাৰ লগত কথা পাতক: Tele-MANAS 14416 নম্বৰত বিনামূলীয়াকৈ ফোন কৰক, বা জৰুৰী অৱস্থাত 112 নম্বৰত।",
        "off_topic": "সেইটো মোৰ সহায়ৰ পৰিসৰৰ বাহিৰত। মই জলপানি, পেঞ্চন বা কৃষক আঁচনিৰ দৰে বিষয়ত সহায় কৰিব পাৰোঁ।",
    },
}

_SENTENCE_BREAK = re.compile(r"(?<=[.!?।？])\s+")


def reply(kind: str, locale: SupportedLocale) -> str:
    """The hand-written reply to one kind of small talk, or to an off-topic message."""

    return _REPLIES[locale][kind]


def without_question(text: str) -> str:
    """The sentences that ask nothing, for a reply that is followed by an open question."""

    return " ".join(
        sentence for sentence in _SENTENCE_BREAK.split(text) if not sentence.rstrip().endswith(("?", "？"))
    )
