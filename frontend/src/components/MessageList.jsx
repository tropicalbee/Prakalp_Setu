import { useEffect, useRef } from 'react';
import { latestChecklistIndex } from '../checklist.js';
import { plainTextForDisplay } from '../language.js';
import { splitLinks } from '../links.js';
import { coversExclusions } from '../beforeYouApply.js';
import ApplicationChecklist from './ApplicationChecklist.jsx';
import BeforeYouApply from './BeforeYouApply.jsx';
import BotAvatar from './BotAvatar.jsx';
import EligibilityCard from './EligibilityCard.jsx';
import EvidenceCards from './EvidenceCards.jsx';

const LinkedText = ({ text }) => splitLinks(text).map((part, index) => (
  part.url ? (
    <a
      key={index}
      href={part.url}
      target="_blank"
      rel="noreferrer noopener"
      className="break-all text-blue-700 hover:underline"
    >
      {part.text}
    </a>
  ) : part.text
));

const MessageDetails = ({ message, onToggle, disabled, t, locale }) => {
  const hasEligibility = Boolean(message.eligibility);
  const hasApplication = Boolean(message.application?.checklist);
  const hasSources = Array.isArray(message.sources) && message.sources.length > 0;
  const hasCard = Boolean(message.beforeYouApply);
  if (!hasEligibility && !hasApplication && !hasSources && !hasCard) return null;

  return (
    <details className="mt-3 text-sm">
      <summary className="w-fit cursor-pointer select-none rounded py-1 text-gray-600 hover:text-gray-900">
        {t.view}
      </summary>
      <div className="mt-2">
        {locale !== 'en-IN' && (hasEligibility || hasSources) && (
          <p className="text-xs text-gray-600">{t.quotedInEnglish}</p>
        )}
        <EligibilityCard
          assessment={message.eligibility}
          t={t}
          hideExclusions={coversExclusions(message.beforeYouApply, message.eligibility)}
        />
        <BeforeYouApply card={message.beforeYouApply} t={t} />
        <ApplicationChecklist
          assistance={message.application}
          disabled={disabled}
          onToggle={onToggle}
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
  || Boolean(message.beforeYouApply)
  || (Array.isArray(message.sources) && message.sources.length > 0)
  || Boolean(message.retryText)
);

export default function MessageList({
  messages, isTyping, isBusy, statusText, retryDisabled, checklistDisabled,
  onRetry, onToggleItem, onCancel, t, locale,
}) {
  const chatEndRef = useRef(null);
  const editableChecklist = latestChecklistIndex(messages);
  const last = messages.at(-1);

  // Ticking a checklist item must not scroll, so the application field is not watched.
  useEffect(() => {
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    chatEndRef.current?.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth' });
  }, [messages.length, last?.content, last?.sources, last?.eligibility, last?.beforeYouApply, isTyping]);

  return (
    <div className="space-y-6 sm:space-y-8" role="log" aria-live="polite">
      {messages.map((msg, idx) => (
        <div key={msg.id ?? idx} data-message-role={msg.role} className={`${hasVisibleMessageContent(msg) ? 'flex' : 'hidden'} gap-3 sm:gap-4 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
          {msg.role === 'bot' && <BotAvatar />}

          <div className={`min-w-0 max-w-[85%] ${msg.role === 'user' ? 'rounded-2xl rounded-tr-sm bg-gray-100 px-4 py-3 text-gray-800 sm:px-5 sm:py-3.5' : 'pt-1.5 text-gray-800'}`}>
            <div className="whitespace-pre-wrap wrap-break-word text-[16px] leading-relaxed">
              {msg.role === 'bot' ? <LinkedText text={plainTextForDisplay(msg.content)} /> : msg.content}
            </div>
            {msg.role === 'bot' && (
              <>
                {msg.redacted && <p className="mt-2 text-xs text-gray-600">{t.redacted}</p>}
                <MessageDetails
                  message={msg}
                  disabled={checklistDisabled || idx !== editableChecklist}
                  t={t}
                  locale={locale}
                  onToggle={(item) => onToggleItem(msg, item)}
                />
                {msg.retryText && (
                  <button
                    type="button"
                    onClick={() => onRetry(msg)}
                    disabled={retryDisabled}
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
              {statusText}
            </span>
            <button
              type="button"
              onClick={onCancel}
              className="min-h-8 rounded-full border border-gray-200 px-3 py-1 text-xs text-gray-700 hover:bg-gray-50"
            >
              {t.cancel}
            </button>
          </div>
        </div>
      )}
      <div ref={chatEndRef} />
    </div>
  );
}
