import { useEffect, useRef, useState } from 'react';
import { LANGUAGE_BY_LOCALE, browserLocale, detectInputLocale } from './language.js';
import { fillTemplate, stringsFor, translations } from './i18n.js';
import { clearSavedSession, messagesFromHistory, saveSessionReference } from './session.js';
import { consumeSseStream } from './sse.js';
import { useChecklist } from './hooks/useChecklist.js';
import { useRecorder } from './hooks/useRecorder.js';
import { useSession } from './hooks/useSession.js';
import { useSpeech } from './hooks/useSpeech.js';
import { useTranscription } from './hooks/useTranscription.js';
import Composer from './components/Composer.jsx';
import Header from './components/Header.jsx';
import MessageList from './components/MessageList.jsx';
import RecoveryBanner from './components/RecoveryBanner.jsx';
import { Examples, WelcomeHeading } from './components/Welcome.jsx';

const DEFAULT_COOLDOWN_SECONDS = 60;

// crypto.randomUUID only exists on secure origins, which excludes phones testing over LAN.
const newRequestId = () => {
  if (crypto.randomUUID) return crypto.randomUUID();
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => (
    byte.toString(16).padStart(2, '0')
  )).join('');
};

export default function App() {
  const [uiLanguage, setUiLanguage] = useState('English');
  const [apiLanguageCode, setApiLanguageCode] = useState('en-IN');
  const [isAudioEnabled, setIsAudioEnabled] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const [persistChat, setPersistChat] = useState(false);

  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [steps, setSteps] = useState([]);
  const [cooldown, setCooldown] = useState(0);
  const [notice, setNotice] = useState('');

  const pendingRequestRef = useRef(null);
  const chatAbortControllerRef = useRef(null);

  const t = translations[uiLanguage];

  const applyLocale = (locale) => {
    setApiLanguageCode(locale);
    setUiLanguage(LANGUAGE_BY_LOCALE[locale] || 'English');
  };

  const showRestored = ({ issuedSession, saved, turns = [] }) => {
    const locale = saved?.locale || turns.at(-1)?.locale || 'en-IN';
    setPersistChat(issuedSession.storageConsent === 'persistent');
    setMessages(messagesFromHistory(turns, stringsFor(locale).interrupted));
    applyLocale(locale);
    setIsAudioEnabled(saved?.audioEnabled ?? false);
    const interrupted = turns.at(-1);
    if (interrupted && interrupted.status !== 'completed') {
      pendingRequestRef.current = { message: interrupted.user_message, requestId: interrupted.request_id, locale: interrupted.locale };
    }
  };

  const {
    session, sessionRef, sessionError, recoveryError,
    adoptSession, startSession, retrySavedSession, fetchWithSession,
  } = useSession(showRestored);
  const { speak, stop: stopSpeaking } = useSpeech(
    isAudioEnabled,
    // An English voice reading Indic script produces noise or silence.
    (locale) => setNotice(stringsFor(locale).voiceUnavailable),
  );

  const { isTranscribing, transcribe, cancelTranscription } = useTranscription({
    locale: apiLanguageCode, t, fetchWithSession, setNotice, setCooldown,
    onTranscript: setInputValue, defaultCooldown: DEFAULT_COOLDOWN_SECONDS,
  });
  const { isSavingItem, toggleChecklistItem } = useChecklist({
    conversationId: session?.conversationId, locale: apiLanguageCode, t,
    fetchWithSession, setMessages, setNotice,
  });
  const isBusy = isTyping || isTranscribing;

  useEffect(() => {
    document.documentElement.lang = browserLocale(apiLanguageCode).split('-')[0];
  }, [apiLanguageCode]);

  useEffect(() => {
    if (!session) return;
    try {
      saveSessionReference(session, {
        locale: apiLanguageCode, audioEnabled: isAudioEnabled,
      }, window.sessionStorage, window.localStorage);
    } catch {
      // The active chat still works when the browser disallows storage.
    }
  }, [session, apiLanguageCode, isAudioEnabled]);

  const cooldownActive = cooldown > 0;
  useEffect(() => {
    if (!cooldownActive) return undefined;
    const timer = setInterval(() => {
      setCooldown(prev => Math.max(prev - 1, 0));
    }, 1000);
    return () => clearInterval(timer);
  }, [cooldownActive]);

  const {
    isRecording, start: startMicrophone, stop: stopRecording, discard: discardRecording,
  } = useRecorder({ onAudio: transcribe, onError: () => setNotice(t.micDenied) });

  const startRecording = () => {
    if (cooldown > 0 || !session || isBusy) return;
    stopSpeaking();
    setNotice('');
    startMicrophone();
  };

  const handleLanguageChange = (locale) => {
    applyLocale(locale);
    stopSpeaking();
  };

  const toggleAudio = () => {
    setIsAudioEnabled(!isAudioEnabled);
    stopSpeaking();
  };

  const deleteActiveConversation = async () => {
    const response = await fetchWithSession(`/conversations/${sessionRef.current.conversationId}`, {
      method: 'DELETE',
    });
    if (!response.ok && response.status !== 404) throw new Error('Delete failed');
  };

  const resetToNewSession = (storageConsent = persistChat ? 'persistent' : 'session_only') => {
    adoptSession(null);
    try {
      clearSavedSession(window.sessionStorage, window.localStorage);
    } catch {
      // Storage may be blocked; the deleted conversation simply cannot be resumed.
    }
    startSession(storageConsent);
  };

  const clearChat = () => {
    setMessages([]);
    pendingRequestRef.current = null;
  };

  const handleReset = async () => {
    stopSpeaking();
    discardRecording();
    chatAbortControllerRef.current?.abort();
    cancelTranscription();

    if (session) {
      try {
        await deleteActiveConversation();
      } catch {
        setNotice(t.deleteFailed);
        return;
      }
    }

    clearChat();
    setInputValue('');
    setNotice('');
    setCooldown(0);
    setIsTyping(false);
    resetToNewSession();
  };

  const startNewChat = () => {
    clearChat();
    resetToNewSession();
  };

  const handlePersistenceChange = async (shouldPersist) => {
    if (messages.length > 0 || isBusy) return;

    // The box answers the click at once; the session swap happens behind it.
    setPersistChat(shouldPersist);
    setNotice('');
    if (session) {
      try {
        await deleteActiveConversation();
      } catch {
        setPersistChat(!shouldPersist);
        setNotice(t.saveChangeFailed);
        return;
      }
    }
    resetToNewSession(shouldPersist ? 'persistent' : 'session_only');
  };

  const handleExport = async () => {
    if (!session) return;
    try {
      const response = await fetchWithSession(`/conversations/${session.conversationId}/export`);
      if (!response.ok) throw new Error('Export failed');
      const blobUrl = URL.createObjectURL(await response.blob());
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = `prakalp-setu-${session.conversationId}.json`;
      link.click();
      URL.revokeObjectURL(blobUrl);
    } catch {
      setNotice(t.exportFailed);
    }
  };

  const cancelActiveRequest = () => {
    chatAbortControllerRef.current?.abort();
    cancelTranscription();
  };

  const handleSend = async (textToSend = inputValue) => {
    const userMsg = textToSend.trim();
    if (!userMsg || cooldown > 0 || !session || isBusy || isRecording) return;

    stopSpeaking();
    setNotice('');

    const existingRequest = pendingRequestRef.current;
    const isRetry = existingRequest?.message === userMsg;
    const requestLocale = isRetry && existingRequest.locale
      ? existingRequest.locale : detectInputLocale(userMsg, apiLanguageCode);
    if (requestLocale !== apiLanguageCode) applyLocale(requestLocale);
    const requestT = stringsFor(requestLocale);
    const requestId = isRetry ? existingRequest.requestId : newRequestId();
    const botId = newRequestId();
    pendingRequestRef.current = { message: userMsg, requestId, locale: requestLocale };

    const patchBot = (patch) => setMessages(prev => (
      prev.some(message => message.id === botId)
        ? prev.map(message => (message.id === botId ? { ...message, ...patch } : message))
        : [...prev, { id: botId, role: 'bot', content: '', ...patch }]
    ));
    const withdrawUserMessage = (replacement) => setMessages(prev => [
      ...prev.filter(message => message.requestId !== requestId || message.role !== 'user'),
      replacement,
    ]);

    setMessages(prev => {
      const previousAttempt = prev.findIndex(message => message.role === 'user' && message.requestId === requestId);
      return previousAttempt >= 0
        ? prev.slice(0, previousAttempt + 1)
        : [...prev, { id: requestId, role: 'user', content: userMsg, requestId }];
    });
    setInputValue('');
    setIsTyping(true);
    setSteps([]);
    let requestSteps = [];
    const controller = new AbortController();
    chatAbortControllerRef.current = controller;

    try {
      const response = await fetchWithSession('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: userMsg,
          conversation_id: session.conversationId,
          request_id: requestId,
          locale: requestLocale,
        }),
        signal: controller.signal,
      });

      if (response.status === 429) {
        const retryAfter = Number(response.headers.get('Retry-After')) || DEFAULT_COOLDOWN_SECONDS;
        setCooldown(retryAfter);
        setInputValue(userMsg);
        withdrawUserMessage({ id: botId, role: 'bot', content: requestT.tooFast });
        return;
      }

      if (response.status === 409) {
        setInputValue(userMsg);
        withdrawUserMessage({ id: botId, role: 'bot', content: requestT.busy, retryText: userMsg, requestId, locale: requestLocale });
        return;
      }

      if (response.status === 422) {
        // The same text would be refused again, so there is nothing to retry.
        pendingRequestRef.current = null;
        setInputValue(userMsg);
        withdrawUserMessage({ id: botId, role: 'bot', content: requestT.rejected });
        return;
      }

      if (!response.ok) throw new Error('Network response was not ok');

      const streamResult = await consumeSseStream(
        response,
        (eventName, payload, currentResult) => {
          if (eventName === 'status') {
            const step = payload.message;
            if (typeof step === 'string' && step && step !== requestSteps.at(-1)) {
              requestSteps = [...requestSteps, step];
              setSteps(requestSteps);
            }
          } else if (eventName === 'token') {
            setIsTyping(false);
            patchBot({ content: currentResult.text, steps: requestSteps });
          } else if (eventName === 'sources') {
            patchBot({ sources: currentResult.sources });
          } else if (eventName === 'result') {
            patchBot({
              eligibility: currentResult.eligibility,
              application: currentResult.application,
              beforeYouApply: currentResult.beforeYouApply,
              comparison: currentResult.comparison,
              redacted: currentResult.redacted,
            });
          } else if (eventName === 'error') {
            setIsTyping(false);
            patchBot({
              content: payload.message || requestT.requestFailed,
              retryText: userMsg,
              requestId,
              locale: requestLocale,
            });
          } else if (eventName === 'done') {
            setIsTyping(false);
          }
        },
      );

      if (!streamResult.error) {
        pendingRequestRef.current = null;
        speak(streamResult.text, requestLocale);
      }
    } catch (error) {
      setInputValue(userMsg);
      patchBot({
        content: error.name === 'AbortError' ? requestT.requestCancelled : requestT.backendError,
        retryText: userMsg,
        requestId,
        locale: requestLocale,
      });
    } finally {
      setIsTyping(false);
      setSteps([]);
      if (chatAbortControllerRef.current === controller) {
        chatAbortControllerRef.current = null;
      }
    }
  };

  const retryMessage = (message) => {
    if (message.requestId) {
      pendingRequestRef.current = { message: message.retryText, requestId: message.requestId, locale: message.locale };
    }
    handleSend(message.retryText);
  };

  const storageChoice = persistChat ? 'persistent' : 'session_only';
  const actionsBlocked = !session || isBusy || isRecording;
  const inputPlaceholder = !session && sessionError
    ? t.reconnecting
    : cooldown > 0
      ? fillTemplate(t.cooldownPlaceholder, { seconds: cooldown })
      : !session ? t.startingSession : t.placeholder;

  const isEmpty = messages.length === 0;

  return (
    <div className="flex h-dvh flex-col overflow-clip" data-busy={isBusy}>

      <Header
        t={t}
        locale={apiLanguageCode}
        scrolled={scrolled && !isEmpty}
        hasMessages={messages.length > 0}
        persistChat={persistChat}
        persistLocked={messages.length > 0 || isBusy || isRecording || !session}
        isAudioEnabled={isAudioEnabled}
        onPersistenceChange={handlePersistenceChange}
        onExport={handleExport}
        onDelete={handleReset}
        onToggleAudio={toggleAudio}
        onLocaleChange={handleLanguageChange}
      />

      {/* Empty: one centred block (bottom on phones). Only classes change, so the message box never remounts. */}
      <div className={`flex min-h-0 flex-1 flex-col ${isEmpty ? 'overflow-y-auto' : ''}`}>
        <div className={isEmpty ? 'flex flex-col max-sm:mt-auto sm:my-auto' : 'contents'}>
          {/* relative: hidden absolute text would otherwise escape and make the whole page scroll. */}
          <main
            className={isEmpty ? 'relative w-full' : 'relative min-h-0 w-full flex-1 overflow-y-auto'}
            onScroll={(event) => setScrolled(event.currentTarget.scrollTop > 0)}
          >
            <div className={`mx-auto w-full max-w-2xl px-4 sm:px-6 ${isEmpty ? '' : 'pt-4 pb-6'}`}>
              {recoveryError && (
                <RecoveryBanner
                  t={t}
                  message={t[recoveryError]}
                  onRetry={() => retrySavedSession(storageChoice)}
                  onNewChat={startNewChat}
                />
              )}

              {isEmpty && <WelcomeHeading t={t} />}

              <MessageList
                messages={messages}
                isTyping={isTyping}
                isBusy={isBusy}
                steps={isTranscribing ? [t.translating] : steps}
                retryDisabled={cooldown > 0 || actionsBlocked}
                checklistDisabled={actionsBlocked || isSavingItem}
                onRetry={retryMessage}
                onToggleItem={toggleChecklistItem}
                onCancel={cancelActiveRequest}
                t={t}
                locale={apiLanguageCode}
              />
            </div>
          </main>

          <div className="max-sm:order-2">
            <Composer
              t={t}
              value={inputValue}
              placeholder={inputPlaceholder}
              notice={notice}
              cooldown={cooldown}
              hasSession={Boolean(session)}
              isBusy={isBusy}
              isRecording={isRecording}
              onChange={setInputValue}
              onSend={() => handleSend(inputValue)}
              onStartRecording={startRecording}
              onStopRecording={stopRecording}
              onDiscardRecording={discardRecording}
            />
          </div>

          {isEmpty && (
            <div className="mx-auto w-full max-w-2xl px-4 max-sm:order-1 sm:px-6 sm:pb-4">
              <Examples t={t} disabled={cooldown > 0 || actionsBlocked} onSelect={handleSend} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
