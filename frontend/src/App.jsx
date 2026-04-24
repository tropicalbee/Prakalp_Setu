import React, { useState, useRef, useEffect } from 'react';
import { ArrowUp, Mic, Square, Globe, Volume2, VolumeX, RefreshCw } from 'lucide-react';
import './App.css'; 

// --- Reusable SVG Hourglass Icon ---
const HourglassIcon = ({ className = "w-4 h-4" }) => (
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640" className={className} fill="currentColor">
    <path d="M160 64C142.3 64 128 78.3 128 96C128 113.7 142.3 128 160 128L160 139C160 181.4 176.9 222.1 206.9 252.1L274.8 320L206.9 387.9C176.9 417.9 160 458.6 160 501L160 512C142.3 512 128 526.3 128 544C128 561.7 142.3 576 160 576L480 576C497.7 576 512 561.7 512 544C512 526.3 497.7 512 480 512L480 501C480 458.6 463.1 417.9 433.1 387.9L365.2 320L433.1 252.1C463.1 222.1 480 181.4 480 139L480 128C497.7 128 512 113.7 512 96C512 78.3 497.7 64 480 64L160 64zM416 501L416 512L224 512L224 501C224 475.5 234.1 451.1 252.1 433.1L320 365.2L387.9 433.1C405.9 451.1 416 475.5 416 501z"/>
  </svg>
);

// 1. UI TRANSLATION DICTIONARY (11 Languages)
const translations = {
  "English": {
    welcome: "How can I help you today?",
    placeholder: "Ask Prakalp Setu anything...",
    listening: "Listening... (Speak now)",
    translating: "Listening & translating...",
    examples: ["What scholarships am I eligible for?", "Explain the benefits of PM Kisan.", "Documents needed for Old-Age Pension?"],
    disclaimer: "Prakalp Setu is an AI and can make mistakes. Please verify important details."
  },
  "Hindi": {
    welcome: "आज मैं आपकी कैसे मदद कर सकता हूँ?",
    placeholder: "प्रकल्प सेतु से कुछ भी पूछें...",
    listening: "सुन रहा हूँ... (अब बोलें)",
    translating: "सुन रहा हूँ और अनुवाद कर रहा हूँ...",
    examples: ["मैं किन छात्रवृत्तियों के लिए पात्र हूँ?", "पीएम किसान के लाभों की व्याख्या करें।", "वृद्धावस्था पेंशन के लिए आवश्यक दस्तावेज?"],
    disclaimer: "प्रकल्प सेतु एक एआई है। कृपया महत्वपूर्ण जानकारी सत्यापित करें।"
  },
  "Bengali": {
    welcome: "আজ আমি আপনাকে কীভাবে সাহায্য করতে পারি?",
    placeholder: "প্রকল্প সেতুকে যেকোনো কিছু জিজ্ঞাসা করুন...",
    listening: "শুনছি... (এখন কথা বলুন)",
    translating: "শুনছি এবং অনুবাদ করছি...",
    examples: ["আমি কোন স্কলারশিপের যোগ্য?", "পিএম কিষাণ যোজনার সুবিধাগুলো কী?", "বার্ধক্য ভাতার জন্য কী কী নথিপত্র প্রয়োজন?"],
    disclaimer: "প্রকল্প সেতু একটি এআই। অনুগ্রহ করে গুরুত্বপূর্ণ বিবরণ যাচাই করুন।"
  },
  "Tamil": {
    welcome: "இன்று நான் உங்களுக்கு எப்படி உதவ முடியும்?",
    placeholder: "பிரகால்ப் சேதுவிடம் எதையும் கேளுங்கள்...",
    listening: "கேட்கிறது... (இப்போது பேசுங்கள்)",
    translating: "கேட்கிறது & மொழிபெயர்க்கிறது...",
    examples: ["நான் என்ன உதவித்தொகை பெற தகுதியானவன்?", "பிஎம் கிசான் நன்மைகளை விளக்குக.", "முதியோர் ஓய்வூதியத்திற்கு தேவையான ஆவணங்கள்?"],
    disclaimer: "பிரகால்ப் சேது ஒரு AI. முக்கிய விவரங்களை சரிபார்க்கவும்."
  },
  "Telugu": {
    welcome: "ఈ రోజు నేను మీకు ఎలా సహాయపడగలను?",
    placeholder: "ప్రకల్ప్ సేతును ఏదైనా అడగండి...",
    listening: "వింటున్నాను... (ఇప్పుడు మాట్లాడండి)",
    translating: "వింటున్నాను & అనువదిస్తున్నాను...",
    examples: ["నేను ఏ స్కాలర్‌షిప్‌లకు అర్హుడిని?", "పీఎం కిసాన్ ప్రయోజనాలను వివరించండి.", "వృద్ధాప్య పింఛను కోసం అవసరమైన పత్రాలు?"],
    disclaimer: "ప్రకల్ప్ సేతు ఒక AI. దయచేసి ముఖ్యమైన వివరాలను ధృవీకరించండి."
  },
  "Marathi": {
    welcome: "आज मी तुम्हाला कशी मदत करू शकतो?",
    placeholder: "प्रकल्प सेतूला काहीही विचारा...",
    listening: "ऐकत आहे... (आता बोला)",
    translating: "ऐकत आहे आणि भाषांतर करत आहे...",
    examples: ["मी कोणत्या शिष्यवृत्तीसाठी पात्र आहे?", "पीएम किसानचे फायदे स्पष्ट करा.", "वृद्धापकाळ पेन्शनसाठी आवश्यक कागदपत्रे?"],
    disclaimer: "प्रकल्प सेतू एक AI आहे. कृपया महत्त्वाचे तपशील तपासा."
  },
  "Gujarati": {
    welcome: "આજે હું તમારી કેવી રીતે મદદ કરી શકું?",
    placeholder: "પ્રકલ્પ સેતુને કંઈપણ પૂછો...",
    listening: "સાંભળી રહ્યો છું... (હવે બોલો)",
    translating: "સાંભળી રહ્યો છું અને અનુવાદ કરી રહ્યો છું...",
    examples: ["હું કઈ શિષ્યવૃત્તિ માટે પાત્ર છું?", "પીએમ કિસાનના ફાયદા સમજાવો.", "વૃદ્ધાવસ્થા પેન્શન માટે જરૂરી દસ્તાવેજો?"],
    disclaimer: "પ્રકલ્પ સેતુ એક AI છે. કૃપા કરીને મહત્વપૂર્ણ વિગતો ચકાસો."
  },
  "Malayalam": {
    welcome: "ഇന്ന് എനിക്ക് നിങ്ങളെ എങ്ങനെ സഹായിക്കാനാകും?",
    placeholder: "പ്രകൽപ് സേതുവിനോട് എന്തും ചോദിക്കുക...",
    listening: "കേൾക്കുന്നു... (ഇപ്പോൾ സംസാരിക്കുക)",
    translating: "കേൾക്കുകയും വിവർത്തനം ചെയ്യുകയും ചെയ്യുന്നു...",
    examples: ["എനിക്ക് ഏതെല്ലാം സ്കോളർഷിപ്പുകൾക്ക് അർഹതയുണ്ട്?", "പിഎം കിസാന്റെ ഗുണങ്ങൾ വിശദീകരിക്കുക.", "വാർദ്ധക്യകാല പെൻഷന് ആവശ്യമായ രേഖകൾ?"],
    disclaimer: "പ്രകൽപ് സേതു ഒരു AI ആണ്. പ്രധാനപ്പെട്ട വിവരങ്ങൾ പരിശോധിക്കുക."
  },
  "Punjabi": {
    welcome: "ਅੱਜ ਮੈਂ ਤੁਹਾਡੀ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ?",
    placeholder: "ਪ੍ਰਕਲਪ ਸੇਤੂ ਨੂੰ ਕੁਝ ਵੀ ਪੁੱਛੋ...",
    listening: "ਸੁਣ ਰਿਹਾ ਹਾਂ... (ਹੁਣ ਬੋਲੋ)",
    translating: "ਸੁਣ ਰਿਹਾ ਹਾਂ ਅਤੇ ਅਨੁਵਾਦ ਕਰ ਰਿਹਾ ਹਾਂ...",
    examples: ["ਮੈਂ ਕਿਹੜੀਆਂ ਸਕਾਲਰਸ਼ਿਪਾਂ ਲਈ ਯੋਗ ਹਾਂ?", "ਪੀਐਮ ਕਿਸਾਨ ਦੇ ਲਾਭਾਂ ਦੀ ਵਿਆਖ्या ਕਰੋ।", "ਬੁਢਾਪਾ ਪੈਨਸ਼ਨ ਲਈ ਲੋੜੀਂਦੇ ਦਸਤਾਵੇਜ਼?"],
    disclaimer: "ਪ੍ਰਕਲਪ ਸੇਤੂ ਇੱਕ AI ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਮਹੱਤਵਪੂਰਨ ਵੇਰਵਿਆਂ ਦੀ ਪੁਸ਼ਟੀ ਕਰੋ।"
  },
  "Odia": {
    welcome: "ଆଜି ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
    placeholder: "ପ୍ରକଳ୍ପ ସେତୁକୁ କିଛି ବି ପଚାରନ୍ତୁ...",
    listening: "ଶୁଣୁଛି... (ବର୍ତ୍ତମାନ କୁହନ୍ତୁ)",
    translating: "ଶୁଣୁଛି ଏବଂ ଅନୁବାଦ କରୁଛି...",
    examples: ["ମୁଁ କେଉଁ ଛାତ୍ରବୃତ୍ତି ପାଇଁ ଯୋଗ୍ୟ?", "ପିଏମ କିଷାନର ଲାଭ ବର୍ଣ୍ଣନା କରନ୍ତୁ।", "ବାର୍ଦ୍ଧକ୍ୟ ଭତ୍ତା ପାଇଁ ଆବଶ୍ୟକ କାଗଜପତ୍ର?"],
    disclaimer: "ପ୍ରକଳ୍ପ ସେତୁ ଏକ AI ଅଟେ। ଦୟାକରି ଗୁରୁତ୍ୱପୂର୍ଣ୍ଣ ବିବରଣୀ ଯାଞ୍ଚ କରନ୍ତୁ।"
  },
  "Assamese": {
    welcome: "আজি মই আপোনাক কেনেকৈ সহায় কৰিব পাৰোঁ?",
    placeholder: "প্ৰকল্প সেতুক যিকোনো কথা সোধক...",
    listening: "শুনি আছোঁ... (এতিয়া কওক)",
    translating: "শুনি আছোঁ আৰু অনুবাদ কৰি আছোঁ...",
    examples: ["মই কি কি জলপানীৰ বাবে যোগ্য?", "পি এম কিষাণৰ সুবিধাৱলী বৰ্ণনা কৰক।", "বৃদ্ধাৱস্থা পেঞ্চনৰ বাবে প্ৰয়োজনীয় নথিপত্ৰ?"],
    disclaimer: "প্ৰকল্প সেতু এটা AI। অনুগ্ৰহ কৰি গুৰুত্বপূৰ্ণ বিৱৰণসমূহ প্ৰমাণিত কৰক।"
  }
};

export default function App() {
  const [uiLanguage, setUiLanguage] = useState('English');
  const [apiLanguageCode, setApiLanguageCode] = useState('en-IN');
  const [isAudioEnabled, setIsAudioEnabled] = useState(true); 
  
  const [sessionId, setSessionId] = useState(Date.now().toString());
  
  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [cooldown, setCooldown] = useState(0);
  
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const chatEndRef = useRef(null);

  const t = translations[uiLanguage]; 

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping]);

  useEffect(() => {
    let timer;
    if (cooldown > 0) {
      timer = setInterval(() => {
        setCooldown(prev => prev - 1);
      }, 1000);
    }
    return () => clearInterval(timer);
  }, [cooldown]);

  const handleLanguageChange = (e) => {
    const selectedCode = e.target.value;
    setApiLanguageCode(selectedCode);

    const langMap = {
      'en-IN': 'English', 'hi-IN': 'Hindi', 'bn-IN': 'Bengali', 'ta-IN': 'Tamil',
      'te-IN': 'Telugu', 'mr-IN': 'Marathi', 'gu-IN': 'Gujarati', 
      'ml-IN': 'Malayalam', 'pa-IN': 'Punjabi', 'od-IN': 'Odia', 'as-IN': 'Assamese'
    };
    setUiLanguage(langMap[selectedCode] || 'English');
    
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  };

  const handleReset = () => {
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    
    setMessages([]);
    setInputValue('');
    setCooldown(0);
    setIsTyping(false);
    
    setUiLanguage('English');
    setApiLanguageCode('en-IN');
    setSessionId(Date.now().toString());
  };

  const speakText = (text) => {
    if (isAudioEnabled && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel(); 
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = apiLanguageCode; 
      utterance.rate = 1.0; 
      window.speechSynthesis.speak(utterance);
    }
  };

  const handleSend = async (textToSend = inputValue) => {
    if (!textToSend.trim() || cooldown > 0) return;
    
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    
    const userMsg = textToSend;
    setMessages(prev => [...prev, { role: 'user', content: userMsg }]);
    setInputValue('');
    setIsTyping(true);

    try {
      const response = await fetch('http://localhost:8000/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: userMsg, thread_id: sessionId, language: apiLanguageCode }),
      });

      if (response.status === 429) {
        setIsTyping(false);
        setCooldown(60); 
        setInputValue(userMsg); 
        
        setMessages(prev => {
          const removedFailedUserMsg = prev.slice(0, -1);
          return [...removedFailedUserMsg, { 
            role: 'bot', 
            content: (
              <div className="flex items-center gap-2">
                <HourglassIcon className="w-4 h-4 text-gray-500 animate-pulse" />
                <span>{uiLanguage === "English" ? "You are sending messages too fast." : "कृपया प्रतीक्षा करें। (Please wait)."}</span>
              </div>
            )
          }];
        });
        return;
      }

      if (!response.ok) throw new Error("Network response was not ok");

      setIsTyping(false);
      setMessages(prev => [...prev, { role: 'bot', content: '' }]);

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let botReply = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        
        const chunk = decoder.decode(value, { stream: true });
        botReply += chunk;
        
        setMessages(prev => {
          const newMessages = [...prev];
          newMessages[newMessages.length - 1].content = botReply;
          return newMessages;
        });
      }
      
      speakText(botReply);
      
    } catch (error) {
      setIsTyping(false);
      setMessages(prev => [...prev, { role: 'bot', content: "Error: Could not reach the backend server." }]);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend(inputValue);
    }
  };

  const startRecording = async () => {
    if (cooldown > 0) return;
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorderRef.current = new MediaRecorder(stream);
      audioChunksRef.current = []; 

      mediaRecorderRef.current.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data);
      };

      mediaRecorderRef.current.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/wav' });
        stream.getTracks().forEach(track => track.stop());
        await sendAudioToBackend(audioBlob);
      };

      mediaRecorderRef.current.start();
      setIsRecording(true);
    } catch (err) {
      console.error("Microphone access denied:", err);
      alert("Please allow microphone access in your browser to use voice search.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === "recording") {
      mediaRecorderRef.current.stop(); 
      setIsRecording(false);
    }
  };

  const sendAudioToBackend = async (audioBlob) => {
    setMessages(prev => [...prev, { 
      role: 'user', 
      content: (
        <div className="flex items-center gap-2 text-gray-500">
          <Mic className="w-4 h-4 animate-pulse text-blue-500" />
          <span>{t.translating}</span>
        </div>
      )
    }]);
    setIsTyping(true);

    try {
      const formData = new FormData();
      formData.append("file", audioBlob, "user_voice.wav");
      formData.append("language_code", apiLanguageCode); 

      const sttResponse = await fetch('http://localhost:8000/transcribe', {
        method: 'POST',
        body: formData,
      });

      if (sttResponse.status === 429) {
        setIsTyping(false);
        setCooldown(60); 
        setMessages(prev => {
          const newMsgs = prev.slice(0, -1); 
          return [...newMsgs, { 
            role: 'bot', 
            content: (
              <div className="flex items-center gap-2">
                <HourglassIcon className="w-4 h-4 text-gray-500 animate-pulse" />
                <span>Slow Mode Active. Please wait.</span>
              </div>
            )
          }];
        });
        return;
      }

      if (!sttResponse.ok) throw new Error("Transcription failed");
      const sttData = await sttResponse.json();
      if (sttData.error) throw new Error(sttData.error);
      
      const transcript = sttData.transcript;

      setMessages(prev => prev.slice(0, -1)); 
      await handleSend(transcript);

    } catch (error) {
      setIsTyping(false);
      setMessages(prev => {
         const newMsgs = prev.slice(0, -1);
         return [...newMsgs, { role: 'bot', content: "Sorry, I couldn't hear that clearly. Could you try speaking again?" }];
      });
    }
  };

  return (
    <div className="flex flex-col h-screen bg-[#FFFFFF] text-[#0F172A] font-sans selection:bg-gray-100">
      
      {/* HEADER */}
      <header className="sticky top-0 z-10 bg-white border-b border-gray-100">
        <div className="flex items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-full overflow-hidden flex items-center justify-center border border-gray-100 bg-white">
              <img src="/logo.png" alt="Prakalp Setu Logo" className="w-full h-full object-cover" />
            </div>
            <span className="font-semibold text-lg tracking-tight text-gray-800">Prakalp Setu</span>
          </div>
          
          <div className="flex items-center gap-3">
            <button 
              onClick={handleReset}
              className="p-2 text-gray-400 hover:text-red-600 hover:bg-red-50 rounded-full transition-all"
              title="Clear Chat & Reset Settings"
            >
              <RefreshCw size={18} />
            </button>

            <button 
              onClick={() => {
                setIsAudioEnabled(!isAudioEnabled);
                if ('speechSynthesis' in window) window.speechSynthesis.cancel();
              }}
              className={`p-2 rounded-full transition-colors ${isAudioEnabled ? 'text-gray-600 bg-gray-50 hover:bg-gray-100' : 'text-red-500 bg-red-50 hover:bg-red-100'}`}
              title={isAudioEnabled ? "Mute Bot Voice" : "Unmute Bot Voice"}
            >
              {isAudioEnabled ? <Volume2 size={18} /> : <VolumeX size={18} />}
            </button>

            <div className="flex items-center gap-2 text-sm text-gray-500 bg-gray-50 px-3 py-1.5 rounded-full border border-gray-100 hover:bg-gray-100 transition-colors cursor-pointer">
              <Globe size={16} />
              <select 
                value={apiLanguageCode} 
                onChange={handleLanguageChange}
                className="bg-transparent outline-none cursor-pointer text-gray-700 font-medium appearance-none pr-1"
              >
                <option value="en-IN">English</option>
                <option value="hi-IN">Hindi (हिंदी)</option>
                <option value="bn-IN">Bengali (বাংলা)</option>
                <option value="ta-IN">Tamil (தமிழ்)</option>
                <option value="te-IN">Telugu (తెలుగు)</option>
                <option value="mr-IN">Marathi (मराठी)</option>
                <option value="gu-IN">Gujarati (ગુજરાતી)</option>
                <option value="ml-IN">Malayalam (മലയാളം)</option>
                <option value="pa-IN">Punjabi (ਪੰਜਾਬੀ)</option>
                <option value="od-IN">Odia (ଓଡ଼ିଆ)</option>
                <option value="as-IN">Assamese (অসমীয়া)</option>
              </select>
            </div>
          </div>
        </div>
      </header>

      {/* CHAT AREA */}
      <main className="flex-1 overflow-y-auto w-full scroll-smooth">
        <div className="max-w-3xl mx-auto w-full pb-40 px-6 mt-6">
          
          {messages.length === 0 && (
             <div className="mb-12 mt-12 text-center fade-in">
                <div className="w-16 h-16 rounded-full overflow-hidden mx-auto mb-6 border border-gray-100 shadow-sm">
                   <img src="/logo.png" alt="Prakalp Setu Logo" className="w-full h-full object-cover" />
                </div>
                <h1 className="text-3xl text-gray-800 tracking-tight mb-3 font-medium transition-all">
                  {t.welcome}
                </h1>
                <div className="flex flex-wrap justify-center gap-2 mt-8 max-w-2xl mx-auto">
                  {t.examples.map((example, idx) => (
                    <button 
                      key={idx} 
                      onClick={() => handleSend(example)} 
                      disabled={cooldown > 0}
                      className="text-sm px-4 py-2.5 rounded-full border border-gray-200 text-gray-600 hover:bg-gray-50 hover:text-gray-900 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      {example}
                    </button>
                  ))}
                </div>
             </div>
          )}

          <div className="space-y-8">
            {messages.map((msg, idx) => (
              <div key={idx} className={`flex gap-4 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                {msg.role === 'bot' && (
                  <div className="flex-shrink-0 mt-1 w-8 h-8 rounded-full overflow-hidden flex items-center justify-center border border-gray-100 bg-white">
                    <img src="/logo.png" alt="Prakalp Setu Logo" className="w-full h-full object-cover" />
                  </div>
                )}
                
                <div className={`max-w-[80%] ${msg.role === 'user' ? 'bg-gray-100 px-5 py-3.5 rounded-2xl rounded-tr-sm text-gray-800' : 'text-gray-800 pt-1.5'}`}>
                  <div className="text-[16px] leading-relaxed whitespace-pre-wrap">
                    {msg.content}
                  </div>
                </div>
              </div>
            ))}
            
            {isTyping && (
              <div className="flex gap-4 justify-start">
                <div className="flex-shrink-0 mt-1 w-8 h-8 rounded-full overflow-hidden flex items-center justify-center border border-gray-100 bg-white">
                  <img src="/logo.png" alt="Prakalp Setu Logo" className="w-full h-full object-cover" />
                </div>
                <div className="pt-3 flex items-center gap-1.5 h-6">
                  <div className="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }}></div>
                  <div className="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }}></div>
                  <div className="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }}></div>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>
        </div>
      </main>

      {/* INPUT AREA */}
      <div className="fixed bottom-0 left-0 right-0 bg-gradient-to-t from-white via-white to-transparent pt-10 pb-6 px-6">
        <div className="max-w-3xl mx-auto w-full relative">
          
          {/* FLOATING TIMER BADGE WITH SVG HOURGLASS */}
          {cooldown > 0 && (
            <div className="absolute -top-12 left-1/2 transform -translate-x-1/2 bg-red-100 text-red-600 px-4 py-1.5 rounded-full text-sm font-medium border border-red-200 shadow-sm flex items-center gap-2">
              <HourglassIcon className="w-3.5 h-3.5 animate-[spin_3s_linear_infinite]" />
              Slow mode active: {cooldown}s remaining
            </div>
          )}

          <div className={`relative flex items-end w-full bg-gray-50 border ${cooldown > 0 ? 'border-red-300 bg-red-50' : 'border-gray-200 focus-within:border-gray-300 focus-within:bg-white focus-within:shadow-sm'} rounded-3xl transition-all duration-300 overflow-hidden`}>
            
            {isRecording ? (
              <div className="w-full flex items-center justify-between h-[56px] px-6 bg-red-50">
                <div className="flex items-center gap-3">
                  <div className="w-2.5 h-2.5 bg-red-500 rounded-full animate-pulse" />
                  <span className="text-red-600 font-medium animate-pulse text-sm">{t.listening}</span>
                </div>
                <button onClick={stopRecording} className="p-1.5 text-red-500 hover:bg-red-100 rounded-lg transition-colors">
                  <Square className="w-5 h-5 fill-current" strokeWidth={2} />
                </button>
              </div>
            ) : (
              <>
                <textarea
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyDown={handleKeyDown}
                  disabled={cooldown > 0}
                  placeholder={cooldown > 0 ? `Please wait ${cooldown} seconds...` : t.placeholder}
                  className={`w-full max-h-[200px] min-h-[56px] py-4 pl-5 pr-[100px] bg-transparent border-none focus:ring-0 resize-none outline-none text-[16px] ${cooldown > 0 ? 'placeholder:text-red-400 text-red-600 cursor-not-allowed' : 'placeholder:text-gray-400'}`}
                  rows={1}
                />
                <div className="absolute right-2 bottom-2 flex items-center gap-1">
                  <button 
                    onClick={startRecording} 
                    disabled={cooldown > 0}
                    className="p-2 text-gray-400 hover:text-gray-700 hover:bg-gray-100 disabled:opacity-50 disabled:cursor-not-allowed rounded-full transition-colors"
                  >
                    <Mic className="w-5 h-5" strokeWidth={2} />
                  </button>
                  <button 
                    onClick={() => handleSend(inputValue)}
                    disabled={!inputValue.trim() || cooldown > 0}
                    className="p-2 bg-black text-white rounded-full hover:bg-gray-800 disabled:bg-gray-200 disabled:text-gray-400 transition-colors"
                  >
                    <ArrowUp className="w-5 h-5" strokeWidth={2.5} />
                  </button>
                </div>
              </>
            )}
          </div>
          
          <div className="text-center mt-3">
            <span className="text-xs text-gray-400">{t.disclaimer}</span>
          </div>

        </div>
      </div>
    </div>
  );
}