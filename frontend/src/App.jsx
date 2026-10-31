import React, { useState, useRef, useEffect, useLayoutEffect } from 'react';
import { ArrowUp, Download, Globe, Mic, Shield, Square, Trash2, Volume2, VolumeX } from 'lucide-react';
import {
  LANGUAGE_BY_LOCALE,
  browserLocale,
  detectInputLocale,
  plainTextForDisplay,
  plainTextForSpeech,
  voiceForLocale,
} from './language.js';
import { fillTemplate, translations } from './i18n.js';
import {
  clearSavedSession,
  messagesFromHistory,
  readSavedSession,
  requestSessionResume,
  saveSessionReference,
  sessionFromResponse,
  sessionNeedsRenewal,
} from './session.js';
import { consumeSseStream } from './sse.js';

// Using the page's own host keeps the resume cookie same-site on localhost and 127.0.0.1.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL
  || `${window.location.protocol}//${window.location.hostname}:8000`;
const LOGO_URL = '/logo-128.png';
const MAX_RECORDING_MS = 60_000;
const MAX_VISIBLE_SOURCES = 3;
const DEFAULT_COOLDOWN_SECONDS = 60;

// crypto.randomUUID only exists on secure origins, which excludes phones testing over LAN.
const newRequestId = () => {
  if (crypto.randomUUID) return crypto.randomUUID();
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => (
    byte.toString(16).padStart(2, '0')
  )).join('');
};

const requestAnonymousSession = async (storageConsent, signal) => {
  const requestBody = { storage_consent: storageConsent };
  if (storageConsent === 'persistent') requestBody.retention_days = 30;
  const response = await fetch(`${API_BASE_URL}/sessions/anonymous`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(requestBody),
    signal: signal || AbortSignal.timeout(10_000),
  });
  if (!response.ok) throw new Error('Session creation failed');

  const issuedSession = await response.json();
  return sessionFromResponse(issuedSession);
};

const loadConversation = async (conversationId) => {
  const issuedSession = await requestSessionResume(API_BASE_URL, conversationId);
  const response = await fetch(`${API_BASE_URL}/conversations/${conversationId}`, {
    headers: { Authorization: `Bearer ${issuedSession.accessToken}` },
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) throw new Error('Conversation history could not be loaded.');
  const history = await response.json();
  return { issuedSession, turns: history.turns };
};

const levelStyles = {
  likely: 'bg-green-100 text-green-800',
  possible: 'bg-blue-100 text-blue-800',
  unknown: 'bg-amber-100 text-amber-800',
  unlikely: 'bg-red-100 text-red-800',
};

const EligibilityAssessment = ({ assessment, t }) => {
  if (!assessment || !Array.isArray(assessment.criteria)) return null;
  const checkedCriteria = assessment.criteria.filter((criterion) => criterion.fact_key);
  const manualCount = assessment.criteria.filter((criterion) => criterion.operator === 'manual_review').length;
  const alternatives = (assessment.alternatives || []).filter((item) => item.level !== 'unlikely');
  const level = assessment.level || 'unknown';

  return (
    <section className="mt-4 rounded-xl border border-gray-200 bg-white p-4 text-sm" aria-label={t.eligibilityGuidance}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="text-xs font-medium uppercase tracking-wide text-gray-600">{t.eligibilityGuidance}</p>
          <h3 className="mt-1 font-semibold text-gray-900">{assessment.scheme_name || t.selectedScheme}</h3>
        </div>
        <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${levelStyles[level] || levelStyles.unknown}`}>
          {t.levels[level] || t.levels.unknown}
        </span>
      </div>
      {checkedCriteria.length > 0 && (
        <ul className="mt-3 space-y-2">
          {checkedCriteria.map((criterion) => (
            <li key={criterion.criterion_id} className="rounded-lg bg-gray-50 p-3">
              <div className="flex items-start justify-between gap-3">
                <p className="min-w-0 font-medium text-gray-800">{criterion.explanation}</p>
                <span className="shrink-0 text-xs text-gray-600">{t.statuses[criterion.status] || t.statuses.unknown}</span>
              </div>
              <p className="mt-1 wrap-break-word text-xs text-gray-600">{criterion.evidence}</p>
            </li>
          ))}
        </ul>
      )}
      {manualCount > 0 && (
        <p className="mt-2 text-xs text-gray-600">{fillTemplate(t.manualConditions, { count: manualCount })}</p>
      )}
      {alternatives.length > 0 && (
        <div className="mt-3">
          <p className="text-xs font-medium text-gray-600">{t.alsoConsider}</p>
          <ul className="mt-1 space-y-1">
            {alternatives.map((item) => (
              <li key={item.scheme_id} className="flex items-start justify-between gap-3 text-gray-800">
                <span className="min-w-0">{item.scheme_name}</span>
                <span className="shrink-0 text-xs text-gray-600">{t.levels[item.level] || t.levels.unknown}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="mt-3 text-xs text-amber-800">{t.guidanceOnly}</p>
    </section>
  );
};

const ApplicationChecklist = ({ assistance, onUpdate, disabled, t }) => {
  const checklist = assistance?.checklist;
  if (!checklist || !Array.isArray(checklist.items)) return null;

  return (
    <section className="mt-4 rounded-xl border border-gray-200 bg-white p-4 text-sm" aria-label={t.checklist}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="text-xs font-medium uppercase tracking-wide text-gray-600">{t.checklist}</p>
          <h3 className="mt-1 font-semibold text-gray-900">{checklist.scheme_name}</h3>
        </div>
        <span className="rounded-full bg-blue-100 px-2.5 py-1 text-xs font-semibold text-blue-800">
          {fillTemplate(t.completeCount, { done: checklist.completed_count, total: checklist.total_completable })}
        </span>
      </div>
      <ol className="mt-3 space-y-2">
        {checklist.items.map((item, index) => (
          <li key={item.item_id} className="rounded-lg bg-gray-50 p-3">
            <div className="flex items-start gap-3">
              <span className="mt-0.5 text-xs font-semibold text-gray-600">{index + 1}</span>
              <div className="min-w-0 flex-1">
                <p className={`wrap-break-word ${item.status === 'completed' ? 'text-gray-600 line-through' : 'text-gray-800'}`}>
                  {item.title}
                </p>
                <p className="mt-1 text-xs text-gray-600">{t.itemStatuses[item.status] || item.status}</p>
              </div>
              {item.can_complete && (
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onUpdate(index + 1, item.status === 'completed')}
                  className="min-h-9 shrink-0 rounded-full border border-gray-300 px-3 py-1 text-xs font-medium text-gray-700 hover:bg-white disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {item.status === 'completed' ? t.reopen : t.markComplete}
                </button>
              )}
            </div>
          </li>
        ))}
      </ol>
      {assistance.update_error && (
        <p className="mt-3 text-xs text-red-700">{assistance.update_error}</p>
      )}
      {assistance.action_blocked && (
        <p className="mt-3 text-xs font-medium text-red-700">{t.actionBlocked}</p>
      )}
      <p className="mt-3 text-xs text-amber-800">{assistance.safety_boundary}</p>
      {checklist.source_url && (
        <a
          href={checklist.source_url}
          target="_blank"
          rel="noreferrer"
          className="mt-3 inline-block font-medium text-blue-700 hover:underline"
        >
          {t.openSource}
        </a>
      )}
    </section>
  );
};

// --- Reusable SVG Hourglass Icon ---
const HourglassIcon = ({ className = "w-4 h-4" }) => (
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640" className={className} fill="currentColor" aria-hidden="true">
    <path d="M160 64C142.3 64 128 78.3 128 96C128 113.7 142.3 128 160 128L160 139C160 181.4 176.9 222.1 206.9 252.1L274.8 320L206.9 387.9C176.9 417.9 160 458.6 160 501L160 512C142.3 512 128 526.3 128 544C128 561.7 142.3 576 160 576L480 576C497.7 576 512 561.7 512 544C512 526.3 497.7 512 480 512L480 501C480 458.6 463.1 417.9 433.1 387.9L365.2 320L433.1 252.1C463.1 222.1 480 181.4 480 139L480 128C497.7 128 512 113.7 512 96C512 78.3 497.7 64 480 64L160 64zM416 501L416 512L224 512L224 501C224 475.5 234.1 451.1 252.1 433.1L320 365.2L387.9 433.1C405.9 451.1 416 475.5 416 501z"/>
  </svg>
);

const visibleSources = (sources) => {
  const seen = new Set();
  return sources.filter((source) => {
    const key = `${source.scheme_id}-${source.section}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  }).slice(0, MAX_VISIBLE_SOURCES);
};

const EvidenceCards = ({ sources, t, locale }) => {
  if (!Array.isArray(sources) || sources.length === 0) return null;
  return (
    <div className="mt-4 space-y-3">
      {visibleSources(sources).map((source) => {
        const isVerified = source.source_status === 'verified';
        const verifiedDate = source.last_verified_at
          ? new Date(source.last_verified_at).toLocaleDateString(browserLocale(locale))
          : '';
        return (
          <article
            key={`${source.scheme_id}-${source.section}`}
            className="rounded-xl border border-gray-200 bg-gray-50 p-4 text-sm"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="font-semibold text-gray-900">{source.scheme_name}</h3>
                <p className="mt-0.5 text-xs text-gray-600">{t.sections[source.section] || source.section}</p>
              </div>
              <span className={`rounded-full px-2 py-1 text-xs ${isVerified ? 'bg-green-100 text-green-800' : 'bg-amber-100 text-amber-800'}`}>
                {isVerified ? fillTemplate(t.verifiedOn, { date: verifiedDate }) : t.needsVerification}
              </span>
            </div>
            <p className="mt-3 whitespace-pre-wrap wrap-break-word text-gray-700">{source.excerpt || source.supporting_text}</p>
            {source.source_url ? (
              <a
                href={source.source_url}
                target="_blank"
                rel="noreferrer"
                className="mt-3 inline-block font-medium text-blue-700 hover:underline"
              >
                {t.openSource}
              </a>
            ) : (
              <p className="mt-3 text-xs text-amber-800">{t.noSourceLink}</p>
            )}
          </article>
        );
      })}
    </div>
  );
};

const MessageDetails = ({ message, onChecklistUpdate, disabled, t, locale }) => {
  const hasEligibility = Boolean(message.eligibility);
  const hasApplication = Boolean(message.application?.checklist);
  const hasSources = Array.isArray(message.sources) && message.sources.length > 0;
  if (!hasEligibility && !hasApplication && !hasSources) return null;

  return (
    <details className="mt-3 text-sm">
      <summary className="w-fit cursor-pointer select-none rounded py-1 text-gray-600 hover:text-gray-900">
        {t.view}
      </summary>
      <div className="mt-2">
        <EligibilityAssessment assessment={message.eligibility} t={t} />
        <ApplicationChecklist
          assistance={message.application}
          disabled={disabled}
          onUpdate={onChecklistUpdate}
          t={t}
        />
        <EvidenceCards sources={message.sources} t={t} locale={locale} />
      </div>
    </details>
  );
};

const hasVisibleMessageContent = (message) => (
  message.role !== 'bot'
  || Boolean(message.content)
  || Boolean(message.eligibility)
  || Boolean(message.application?.checklist)
  || (Array.isArray(message.sources) && message.sources.length > 0)
  || Boolean(message.retryText)
);

const BotAvatar = () => (
  <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center overflow-hidden rounded-full border border-gray-100 bg-white">
    <img src={LOGO_URL} alt="" width="32" height="32" className="h-full w-full object-cover" />
  </div>
);

export default function App() {
  const [uiLanguage, setUiLanguage] = useState('English');
  const [apiLanguageCode, setApiLanguageCode] = useState('en-IN');
  const [isAudioEnabled, setIsAudioEnabled] = useState(true);

  const [session, setSession] = useState(null);
  const [sessionError, setSessionError] = useState(false);
  const [recoveryError, setRecoveryError] = useState('');
  const [persistChat, setPersistChat] = useState(false);

  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [statusText, setStatusText] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [cooldown, setCooldown] = useState(0);
  const [notice, setNotice] = useState('');

  const mediaRecorderRef = useRef(null);
  const recordingTimerRef = useRef(null);
  const audioChunksRef = useRef([]);
  const chatEndRef = useRef(null);
  const textareaRef = useRef(null);
  const privacyRef = useRef(null);
  const sessionRef = useRef(null);
  const pendingRequestRef = useRef(null);
  const chatAbortControllerRef = useRef(null);
  const transcriptionAbortControllerRef = useRef(null);
  const connectionPromiseRef = useRef(null);

  const t = translations[uiLanguage];
  const isBusy = isTyping || isTranscribing;
  const hasSession = Boolean(session);

  const adoptSession = (nextSession) => {
    sessionRef.current = nextSession;
    setSession(nextSession);
  };

  const applyLocale = (locale) => {
    setApiLanguageCode(locale);
    setUiLanguage(LANGUAGE_BY_LOCALE[locale] || 'English');
  };

  const createSession = async (storageConsent = persistChat ? 'persistent' : 'session_only') => {
    try {
      adoptSession(await requestAnonymousSession(storageConsent));
      setSessionError(false);
      setRecoveryError('');
      return true;
    } catch {
      setSessionError(true);
      return false;
    }
  };

  useEffect(() => {
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    chatEndRef.current?.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth' });
  }, [messages, isTyping]);

  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = 'auto';
    textarea.style.height = `${Math.min(textarea.scrollHeight, 200)}px`;
  }, [inputValue, isRecording]);

  useEffect(() => {
    document.documentElement.lang = browserLocale(apiLanguageCode).split('-')[0];
  }, [apiLanguageCode]);

  useEffect(() => {
    // Keep typing flowing on desktop, without raising the keyboard on a phone.
    if (isBusy || !hasSession || !window.matchMedia('(pointer: fine)').matches) return;
    textareaRef.current?.focus();
  }, [isBusy, hasSession]);

  useEffect(() => {
    const closeOnOutsideClick = (event) => {
      if (privacyRef.current?.open && !privacyRef.current.contains(event.target)) {
        privacyRef.current.open = false;
      }
    };
    document.addEventListener('pointerdown', closeOnOutsideClick);
    return () => document.removeEventListener('pointerdown', closeOnOutsideClick);
  }, []);

  useEffect(() => {
    let stopped = false;
    let retryTimer;
    let failedAttempts = 0;

    const restore = async () => {
      const saved = readSavedSession(window.sessionStorage, window.localStorage);
      if (!saved) return { issuedSession: await requestAnonymousSession('session_only') };
      return { ...(await loadConversation(saved.conversationId)), saved };
    };

    const connect = async () => {
      try {
        connectionPromiseRef.current ||= restore();
        const { issuedSession, saved, turns = [] } = await connectionPromiseRef.current;
        if (!stopped) {
          const locale = saved?.locale || turns.at(-1)?.locale || 'en-IN';
          const label = translations[LANGUAGE_BY_LOCALE[locale] || 'English'].interrupted;
          sessionRef.current = issuedSession;
          setSession(issuedSession);
          setPersistChat(issuedSession.storageConsent === 'persistent');
          setMessages(messagesFromHistory(turns, label));
          setApiLanguageCode(locale);
          setUiLanguage(LANGUAGE_BY_LOCALE[locale] || 'English');
          setIsAudioEnabled(saved?.audioEnabled ?? true);
          const interrupted = turns.at(-1);
          if (interrupted && interrupted.status !== 'completed') {
            pendingRequestRef.current = { message: interrupted.user_message, requestId: interrupted.request_id, locale: interrupted.locale };
          }
          setSessionError(false);
          setRecoveryError('');
        }
      } catch (error) {
        if (stopped) return;
        connectionPromiseRef.current = null;
        if (error.code === 'resume_unavailable') {
          setRecoveryError('recoveryFailed');
          return;
        }
        failedAttempts += 1;
        setSessionError(true);
        const retryDelay = Math.min(500 * (2 ** (failedAttempts - 1)), 5_000);
        retryTimer = window.setTimeout(connect, retryDelay);
      }
    };

    connect();
    return () => {
      stopped = true;
      window.clearTimeout(retryTimer);
    };
  }, []);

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

  const retrySavedSession = async () => {
    const saved = readSavedSession(window.sessionStorage, window.localStorage);
    if (!saved) return createSession();
    try {
      const { issuedSession, turns } = await loadConversation(saved.conversationId);
      const locale = saved.locale || turns.at(-1)?.locale || 'en-IN';
      setMessages(messagesFromHistory(turns, translations[LANGUAGE_BY_LOCALE[locale] || 'English'].interrupted));
      applyLocale(locale);
      setIsAudioEnabled(saved.audioEnabled ?? true);
      setPersistChat(issuedSession.storageConsent === 'persistent');
      adoptSession(issuedSession);
      setSessionError(false);
      setRecoveryError('');
    } catch {
      setRecoveryError('recoveryStillFailed');
    }
  };

  const cooldownActive = cooldown > 0;
  useEffect(() => {
    if (!cooldownActive) return undefined;
    const timer = setInterval(() => {
      setCooldown(prev => Math.max(prev - 1, 0));
    }, 1000);
    return () => clearInterval(timer);
  }, [cooldownActive]);

  const handleLanguageChange = (e) => {
    applyLocale(e.target.value);
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  };

  const ensureSession = async () => {
    const current = sessionRef.current;
    if (!sessionNeedsRenewal(current)) return current;
    const renewed = await requestSessionResume(API_BASE_URL, current.conversationId);
    adoptSession(renewed);
    return renewed;
  };

  const fetchWithSession = async (path, options = {}) => {
    const send = (credentials) => fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers: { ...options.headers, Authorization: `Bearer ${credentials.accessToken}` },
    });
    const response = await send(await ensureSession());
    if (response.status !== 401) return response;
    const renewed = await requestSessionResume(API_BASE_URL, sessionRef.current.conversationId);
    adoptSession(renewed);
    return send(renewed);
  };

  const deleteActiveConversation = async () => {
    const response = await fetchWithSession(`/conversations/${sessionRef.current.conversationId}`, {
      method: 'DELETE',
    });
    if (!response.ok && response.status !== 404) throw new Error('Delete failed');
  };

  const resetToNewSession = async (storageConsent) => {
    adoptSession(null);
    try {
      clearSavedSession(window.sessionStorage, window.localStorage);
    } catch {
      // Storage may be blocked; the deleted conversation simply cannot be resumed.
    }
    return createSession(storageConsent);
  };

  const handleReset = async () => {
    if (messages.length > 0 && !window.confirm(t.deleteConfirm)) return;
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    chatAbortControllerRef.current?.abort();
    transcriptionAbortControllerRef.current?.abort();

    if (session) {
      try {
        await deleteActiveConversation();
      } catch {
        setNotice(t.deleteFailed);
        return;
      }
    }

    setMessages([]);
    setInputValue('');
    setNotice('');
    setCooldown(0);
    setIsTyping(false);
    setSessionError(false);
    pendingRequestRef.current = null;
    await resetToNewSession();
  };

  const handlePersistenceChange = async (event) => {
    const shouldPersist = event.target.checked;
    if (messages.length > 0 || isBusy) return;

    // The box answers the click at once; the session swap happens behind it.
    setPersistChat(shouldPersist);
    if (session) {
      try {
        await deleteActiveConversation();
      } catch {
        setPersistChat(!shouldPersist);
        setSessionError(true);
        return;
      }
    }
    await resetToNewSession(shouldPersist ? 'persistent' : 'session_only');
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

  const speakText = (text, locale = apiLanguageCode) => {
    if (!isAudioEnabled || !('speechSynthesis' in window)) return;
    const speechText = plainTextForSpeech(text);
    if (!speechText) return;
    const voices = window.speechSynthesis.getVoices();
    const voice = voiceForLocale(voices, locale);
    if (voices.length > 0 && !voice) {
      // An English voice reading Indic script produces noise or silence.
      setNotice(translations[LANGUAGE_BY_LOCALE[locale] || 'English'].voiceUnavailable);
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(speechText);
    utterance.lang = browserLocale(locale);
    utterance.voice = voice;
    utterance.rate = 1.0;
    window.speechSynthesis.speak(utterance);
  };

  const cancelActiveRequest = () => {
    chatAbortControllerRef.current?.abort();
    transcriptionAbortControllerRef.current?.abort();
  };

  const handleSend = async (textToSend = inputValue) => {
    const userMsg = textToSend.trim();
    if (!userMsg || cooldown > 0 || !session || isBusy) return;

    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    setNotice('');

    const existingRequest = pendingRequestRef.current;
    const isRetry = existingRequest?.message === userMsg;
    const requestLocale = isRetry && existingRequest.locale
      ? existingRequest.locale : detectInputLocale(userMsg, apiLanguageCode);
    if (requestLocale !== apiLanguageCode) applyLocale(requestLocale);
    const requestT = translations[LANGUAGE_BY_LOCALE[requestLocale] || 'English'];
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
    setStatusText('');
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

      if (!response.ok) throw new Error('Network response was not ok');

      const streamResult = await consumeSseStream(
        response,
        (eventName, payload, currentResult) => {
          if (eventName === 'status') {
            setStatusText(typeof payload.message === 'string' ? payload.message : '');
          } else if (eventName === 'token') {
            setIsTyping(false);
            patchBot({ content: currentResult.text });
          } else if (eventName === 'sources') {
            patchBot({ sources: currentResult.sources });
          } else if (eventName === 'result') {
            patchBot({
              eligibility: currentResult.eligibility,
              application: currentResult.application,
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
        speakText(streamResult.text, requestLocale);
      }
    } catch (error) {
      if (error.code === 'resume_unavailable') {
        adoptSession(null);
        setRecoveryError('recoveryFailed');
      }
      setInputValue(userMsg);
      patchBot({
        content: error.name === 'AbortError' ? requestT.requestCancelled : requestT.backendError,
        retryText: userMsg,
        requestId,
        locale: requestLocale,
      });
    } finally {
      setIsTyping(false);
      setStatusText('');
      if (chatAbortControllerRef.current === controller) {
        chatAbortControllerRef.current = null;
      }
    }
  };

  const handleKeyDown = (e) => {
    // Enter confirms a word in Indian-language input methods while composition is active.
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      handleSend(inputValue);
    }
  };

  const stopRecording = () => {
    window.clearTimeout(recordingTimerRef.current);
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  const sendAudioToBackend = async (audioBlob) => {
    setIsTranscribing(true);
    setNotice('');
    const controller = new AbortController();
    transcriptionAbortControllerRef.current = controller;

    try {
      const formData = new FormData();
      const audioType = audioBlob.type.split(';')[0];
      const extensionByType = {
        'audio/mp4': 'm4a',
        'audio/ogg': 'ogg',
        'audio/webm': 'webm',
      };
      const extension = extensionByType[audioType] || 'webm';
      formData.append('file', audioBlob, `user_voice.${extension}`);
      formData.append('language_code', apiLanguageCode);

      const sttResponse = await fetchWithSession('/transcribe', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      if (sttResponse.status === 429) {
        setCooldown(Number(sttResponse.headers.get('Retry-After')) || DEFAULT_COOLDOWN_SECONDS);
        setNotice(t.tooFast);
        return;
      }

      if (!sttResponse.ok) throw new Error('Transcription failed');
      const sttData = await sttResponse.json();
      const transcript = String(sttData.transcript || '').trim();
      if (!transcript) throw new Error('Empty transcript');

      // The citizen reviews the words first, since a mistake could change an eligibility answer.
      setInputValue(prev => (prev ? `${prev} ${transcript}` : transcript));
    } catch (error) {
      setNotice(error.name === 'AbortError' ? t.transcriptionCancelled : t.transcriptionFailed);
    } finally {
      setIsTranscribing(false);
      if (transcriptionAbortControllerRef.current === controller) {
        transcriptionAbortControllerRef.current = null;
      }
    }
  };

  const startRecording = async () => {
    if (cooldown > 0 || !session || isBusy) return;
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    setNotice('');

    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
        throw new Error('Recording is unavailable');
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;
      audioChunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data);
      };

      recorder.onstop = async () => {
        const audioType = recorder.mimeType || audioChunksRef.current[0]?.type || 'audio/webm';
        const audioBlob = new Blob(audioChunksRef.current, { type: audioType });
        stream.getTracks().forEach(track => track.stop());
        await sendAudioToBackend(audioBlob);
      };

      recorder.start();
      setIsRecording(true);
      recordingTimerRef.current = window.setTimeout(stopRecording, MAX_RECORDING_MS);
    } catch {
      setNotice(t.micDenied);
    }
  };

  const inputLocked = cooldown > 0 || !session;
  const inputPlaceholder = sessionError
    ? t.reconnecting
    : cooldown > 0
      ? fillTemplate(t.cooldownPlaceholder, { seconds: cooldown })
      : !session ? t.startingSession : t.placeholder;

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-white font-sans text-[#0F172A] selection:bg-gray-100" data-busy={isBusy}>

      {/* HEADER */}
      <header className="z-10 shrink-0 border-b border-gray-100 bg-white">
        <div className="flex items-center justify-between gap-2 px-3 py-2.5 sm:px-6 sm:py-3.5">
          <div className="flex min-w-0 items-center gap-2 sm:gap-3">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center overflow-hidden rounded-full border border-gray-100 bg-white">
              <img src={LOGO_URL} alt="" width="32" height="32" className="h-full w-full object-cover" />
            </div>
            <span className="hidden truncate text-lg font-semibold tracking-tight text-gray-800 min-[440px]:inline">Prakalp Setu</span>
          </div>

          <div className="flex shrink-0 items-center gap-1 sm:gap-2">
            <details ref={privacyRef} className="relative">
              <summary
                aria-label={t.privacy}
                className="flex h-10 cursor-pointer list-none items-center gap-1.5 rounded-full px-2.5 text-sm text-gray-600 select-none hover:bg-gray-50 hover:text-gray-900 [&::-webkit-details-marker]:hidden"
              >
                <Shield size={18} aria-hidden="true" />
                <span className="hidden md:inline">{t.privacy}</span>
              </summary>
              <div className="fixed inset-x-3 top-16 z-20 rounded-xl border border-gray-200 bg-white p-3 text-sm text-gray-700 shadow-lg sm:absolute sm:inset-x-auto sm:top-12 sm:right-0 sm:w-72">
                <label className="flex items-start gap-2">
                  <input
                    type="checkbox"
                    className="mt-1"
                    checked={persistChat}
                    onChange={handlePersistenceChange}
                    disabled={messages.length > 0 || isBusy || !session}
                  />
                  <span>{t.saveChat}</span>
                </label>
                <p className="mt-2 text-xs text-gray-600">{t.privacyNote}</p>
                {messages.length > 0 && (
                  <>
                    <p className="mt-2 text-xs text-gray-600">{t.privacyLocked}</p>
                    <button
                      type="button"
                      onClick={handleExport}
                      className="mt-3 flex w-full items-center gap-2 rounded-lg border border-gray-200 px-3 py-2 text-left hover:bg-gray-50"
                    >
                      <Download size={16} aria-hidden="true" />
                      {t.exportChat}
                    </button>
                  </>
                )}
              </div>
            </details>

            {messages.length > 0 && (
              <button
                type="button"
                onClick={handleReset}
                aria-label={t.deleteChat}
                title={t.deleteChat}
                className="flex h-10 w-10 items-center justify-center rounded-full text-gray-600 transition-all hover:bg-red-50 hover:text-red-700"
              >
                <Trash2 size={18} aria-hidden="true" />
              </button>
            )}

            <button
              type="button"
              onClick={() => {
                setIsAudioEnabled(!isAudioEnabled);
                if ('speechSynthesis' in window) window.speechSynthesis.cancel();
              }}
              aria-pressed={isAudioEnabled}
              aria-label={isAudioEnabled ? t.mute : t.unmute}
              title={isAudioEnabled ? t.mute : t.unmute}
              className={`flex h-10 w-10 items-center justify-center rounded-full transition-colors ${isAudioEnabled ? 'bg-gray-50 text-gray-700 hover:bg-gray-100' : 'bg-red-50 text-red-700 hover:bg-red-100'}`}
            >
              {isAudioEnabled ? <Volume2 size={18} aria-hidden="true" /> : <VolumeX size={18} aria-hidden="true" />}
            </button>

            <div className="flex h-10 items-center gap-1.5 rounded-full border border-gray-200 bg-gray-50 px-2.5 text-sm text-gray-600 transition-colors hover:bg-gray-100">
              <Globe size={16} aria-hidden="true" className="hidden sm:block" />
              <select
                value={apiLanguageCode}
                onChange={handleLanguageChange}
                aria-label={t.language}
                className="max-w-[6.5rem] cursor-pointer truncate bg-transparent font-medium text-gray-800 sm:max-w-none"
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
      <main className="w-full min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto mt-6 w-full max-w-3xl px-4 pb-6 sm:px-6">
          {recoveryError && (
            <div role="alert" className="mb-6 rounded-xl border border-gray-200 p-4 text-sm">
              <p>{t[recoveryError]}</p>
              <button type="button" onClick={retrySavedSession} className="mr-4 mt-3 underline">{t.retryConnection}</button>
              <button type="button" onClick={async () => {
                if (await resetToNewSession()) {
                  setMessages([]);
                  pendingRequestRef.current = null;
                }
              }} className="mt-3 underline">{t.startNewChat}</button>
            </div>
          )}

          {messages.length === 0 && (
             <div className="fade-in mb-12 mt-8 text-center sm:mt-12">
                <div className="mx-auto mb-6 h-16 w-16 overflow-hidden rounded-full border border-gray-100 shadow-sm">
                   <img src={LOGO_URL} alt="" width="64" height="64" className="h-full w-full object-cover" />
                </div>
                <h1 className="mb-3 text-2xl font-medium tracking-tight text-gray-800 transition-all sm:text-3xl">
                  {t.welcome}
                </h1>
                <div className="mx-auto mt-8 flex max-w-2xl flex-wrap justify-center gap-2">
                  {t.examples.map((example) => (
                    <button
                      type="button"
                      key={example}
                      onClick={() => handleSend(example)}
                      disabled={cooldown > 0 || !session || isBusy}
                      className="rounded-full border border-gray-200 px-4 py-2.5 text-sm text-gray-700 transition-all hover:bg-gray-50 hover:text-gray-900 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {example}
                    </button>
                  ))}
                </div>
             </div>
          )}

          <div className="space-y-6 sm:space-y-8" role="log" aria-live="polite">
            {messages.map((msg, idx) => (
              <div key={msg.id ?? idx} data-message-role={msg.role} className={`${hasVisibleMessageContent(msg) ? 'flex' : 'hidden'} gap-3 sm:gap-4 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                {msg.role === 'bot' && <BotAvatar />}

                <div className={`min-w-0 max-w-[85%] ${msg.role === 'user' ? 'rounded-2xl rounded-tr-sm bg-gray-100 px-4 py-3 text-gray-800 sm:px-5 sm:py-3.5' : 'pt-1.5 text-gray-800'}`}>
                  <div className="whitespace-pre-wrap wrap-break-word text-[16px] leading-relaxed">
                    {msg.role === 'bot' ? plainTextForDisplay(msg.content) : msg.content}
                  </div>
                  {msg.role === 'bot' && (
                    <>
                      {msg.redacted && <p className="mt-2 text-xs text-gray-600">{t.redacted}</p>}
                      <MessageDetails
                        message={msg}
                        disabled={isBusy || idx !== messages.length - 1}
                        t={t}
                        locale={apiLanguageCode}
                        onChecklistUpdate={(itemNumber, isCompleted) => handleSend(
                          isCompleted
                            ? `Reopen item ${itemNumber} as pending`
                            : `Mark item ${itemNumber} complete`,
                        )}
                      />
                      {msg.retryText && (
                        <button
                          type="button"
                          onClick={() => {
                            if (msg.requestId) pendingRequestRef.current = { message: msg.retryText, requestId: msg.requestId, locale: msg.locale };
                            handleSend(msg.retryText);
                          }}
                          disabled={isBusy || !session}
                          className="mt-3 rounded-full border border-gray-300 px-3 py-1.5 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50"
                        >
                          {t.retry}
                        </button>
                      )}
                    </>
                  )}
                </div>
              </div>
            ))}

            {isBusy && (
              <div className="flex justify-start gap-3 sm:gap-4">
                <BotAvatar />
                <div className="flex min-h-8 flex-wrap items-center gap-3 pt-2">
                  <div className="flex items-center gap-1.5" aria-hidden="true">
                    <div className="h-1.5 w-1.5 animate-bounce rounded-full bg-gray-400" style={{ animationDelay: '0ms' }}></div>
                    <div className="h-1.5 w-1.5 animate-bounce rounded-full bg-gray-400" style={{ animationDelay: '150ms' }}></div>
                    <div className="h-1.5 w-1.5 animate-bounce rounded-full bg-gray-400" style={{ animationDelay: '300ms' }}></div>
                  </div>
                  <span role="status" className="text-sm text-gray-600">
                    {isTranscribing ? t.translating : statusText}
                  </span>
                  <button
                    type="button"
                    onClick={cancelActiveRequest}
                    className="min-h-8 rounded-full border border-gray-200 px-3 py-1 text-xs text-gray-700 hover:bg-gray-50"
                  >
                    {t.cancel}
                  </button>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>
        </div>
      </main>

      {/* INPUT AREA */}
      <div className="shrink-0 bg-white px-3 pb-3 pt-2 sm:px-6 sm:pb-5">
        <div className="relative mx-auto w-full max-w-3xl">

          {/* FLOATING TIMER BADGE WITH SVG HOURGLASS */}
          {cooldown > 0 && (
            <div role="status" className="mb-2 flex items-center justify-center gap-2 rounded-full border border-red-200 bg-red-100 px-4 py-1.5 text-sm font-medium text-red-700 shadow-sm">
              <HourglassIcon className="h-3.5 w-3.5 animate-[spin_3s_linear_infinite]" />
              {fillTemplate(t.cooldownBadge, { seconds: cooldown })}
            </div>
          )}

          {notice && (
            <p role="status" className="mb-2 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">{notice}</p>
          )}

          <div className={`relative flex w-full items-end overflow-hidden rounded-3xl border transition-all duration-300 ${cooldown > 0 ? 'border-red-300 bg-red-50' : 'border-gray-200 bg-gray-50 focus-within:border-blue-500 focus-within:bg-white focus-within:shadow-sm'}`}>

            {isRecording ? (
              <div className="flex h-[56px] w-full items-center justify-between bg-red-50 px-5">
                <div className="flex min-w-0 items-center gap-3">
                  <div className="h-2.5 w-2.5 shrink-0 animate-pulse rounded-full bg-red-500" />
                  <span className="truncate text-sm font-medium text-red-700">{t.listening}</span>
                </div>
                <button
                  type="button"
                  onClick={stopRecording}
                  aria-label={t.stopRecording}
                  title={t.stopRecording}
                  className="flex h-10 w-10 items-center justify-center rounded-lg text-red-600 transition-colors hover:bg-red-100"
                >
                  <Square className="h-5 w-5 fill-current" strokeWidth={2} aria-hidden="true" />
                </button>
              </div>
            ) : (
              <>
                <textarea
                  ref={textareaRef}
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyDown={handleKeyDown}
                  readOnly={inputLocked}
                  aria-label={t.messageLabel}
                  placeholder={inputPlaceholder}
                  enterKeyHint="send"
                  maxLength={4000}
                  rows={1}
                  className={`max-h-[200px] min-h-[56px] w-full resize-none border-none bg-transparent py-4 pl-5 pr-[100px] text-[16px] outline-none focus:ring-0 ${cooldown > 0 ? 'cursor-not-allowed text-red-700 placeholder:text-red-500' : 'placeholder:text-gray-500'}`}
                />
                <div className="absolute bottom-1.5 right-2 flex items-center gap-1">
                  <button
                    type="button"
                    onClick={startRecording}
                    aria-label={t.startRecording}
                    title={t.startRecording}
                    disabled={cooldown > 0 || !session || isBusy}
                    className="flex h-10 w-10 items-center justify-center rounded-full text-gray-600 transition-colors hover:bg-gray-100 hover:text-gray-800 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Mic className="h-5 w-5" strokeWidth={2} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    aria-label={t.send}
                    onClick={() => handleSend(inputValue)}
                    disabled={!inputValue.trim() || cooldown > 0 || !session || isBusy}
                    className="flex h-10 w-10 items-center justify-center rounded-full bg-black text-white transition-colors hover:bg-gray-800 disabled:bg-gray-200 disabled:text-gray-500"
                  >
                    <ArrowUp className="h-5 w-5" strokeWidth={2.5} aria-hidden="true" />
                  </button>
                </div>
              </>
            )}
          </div>

          <p className="mt-2 text-center text-xs text-gray-600">{t.disclaimer}</p>
        </div>
      </div>
    </div>
  );
}
