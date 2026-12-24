import { useEffect, useRef } from 'react';
import { latestChecklistIndex } from '../checklist.js';
import { schemeEntries, splitClosingQuestion } from '../comparison.js';
import { plainTextForDisplay } from '../language.js';
import { splitLinks } from '../links.js';
import ApplicationChecklist from './ApplicationChecklist.jsx';
import SchemeList from './SchemeList.jsx';
import { FinishedSteps, WorkingSteps } from './Steps.jsx';
import TextButton from './TextButton.jsx';

const LinkedText = ({ text }) => splitLinks(text).map((part, index) => (
  part.url ? (
    <a
      key={index}
      href={part.url}
      target="_blank"
      rel="noreferrer noopener"
      className="break-all text-primary underline"
    >
      {part.text}
    </a>
  ) : part.text
));

const hasVisibleMessageContent = (message) => (
  message.role !== 'bot'
  || Boolean(message.content)
  || Boolean(message.eligibility)
  || Boolean(message.comparison)
  || Boolean(message.application?.checklist)
  || Boolean(message.beforeYouApply)
  || (Array.isArray(message.sources) && message.sources.length > 0)
  || Boolean(message.retryText)
);

export default function MessageList({
  messages, isTyping, isBusy, steps, retryDisabled, checklistDisabled,
  onRetry, onToggleItem, onCancel, t, locale,
}) {
  const chatEndRef = useRef(null);
  const editableChecklist = latestChecklistIndex(messages);
  const last = messages.at(-1);
  const shownSteps = steps.length > 0 ? steps : [t.thinking];

  // Ticking a checklist item must not scroll, so the application field is not watched.
  useEffect(() => {
    if (messages.length === 0) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    chatEndRef.current?.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth' });
  }, [messages.length, last?.content, last?.sources, last?.eligibility, last?.comparison, last?.beforeYouApply, isTyping]);

  return (
    <>
      <div className="space-y-6" role="log" aria-live="polite">
        {messages.map((msg, idx) => {
          // A closing question is what to answer next, so it follows the schemes. msg.content stays whole.
          const text = msg.role === 'user' ? '' : plainTextForDisplay(msg.content);
          const [body, question] = msg.role !== 'user' && schemeEntries(msg).length > 0
            ? splitClosingQuestion(text) : [text, ''];
          return (
          <div key={msg.id ?? idx} data-message-role={msg.role} className={`${hasVisibleMessageContent(msg) ? 'flex' : 'hidden'} ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            {msg.role === 'user' ? (
              <div className="max-w-[85%] min-w-0 rounded-2xl bg-muted px-4 py-2.5 whitespace-pre-wrap">{msg.content}</div>
            ) : (
              <div className="w-full min-w-0">
                <FinishedSteps steps={msg.steps} t={t} />
                <div className="whitespace-pre-wrap">
                  <LinkedText text={body} />
                </div>
                {msg.redacted && <p className="mt-2 text-xs text-muted-foreground">{t.redacted}</p>}
                <SchemeList message={msg} t={t} locale={locale} />
                {question && <p className="mt-3 whitespace-pre-wrap" data-question><LinkedText text={question} /></p>}
                <ApplicationChecklist
                  assistance={msg.application}
                  disabled={checklistDisabled || idx !== editableChecklist}
                  onToggle={(item) => onToggleItem(msg, item)}
                  t={t}
                />
                {msg.retryText && (
                  <TextButton onClick={() => onRetry(msg)} disabled={retryDisabled} className="mt-1 font-medium text-foreground underline">
                    {t.retry}
                  </TextButton>
                )}
              </div>
            )}
          </div>
          );
        })}
      </div>

      {/* Outside the log, so a screen reader hears only the newest step. */}
      <p role="status" className="sr-only">{isBusy ? shownSteps.at(-1) : ''}</p>
      {isBusy && (
        <div className={messages.length > 0 ? 'mt-6' : undefined} data-working>
          <WorkingSteps steps={shownSteps} />
          <TextButton onClick={onCancel} className="text-muted-foreground">{t.cancel}</TextButton>
        </div>
      )}
      <div ref={chatEndRef} />
    </>
  );
}
