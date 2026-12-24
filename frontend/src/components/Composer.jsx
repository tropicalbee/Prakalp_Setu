import { useEffect, useLayoutEffect, useRef } from 'react';
import { ArrowUp, Mic, Square, Trash2 } from 'lucide-react';
import { fillTemplate } from '../i18n.js';

const HourglassIcon = ({ className = 'w-4 h-4' }) => (
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640" className={className} fill="currentColor" aria-hidden="true">
    <path d="M160 64C142.3 64 128 78.3 128 96C128 113.7 142.3 128 160 128L160 139C160 181.4 176.9 222.1 206.9 252.1L274.8 320L206.9 387.9C176.9 417.9 160 458.6 160 501L160 512C142.3 512 128 526.3 128 544C128 561.7 142.3 576 160 576L480 576C497.7 576 512 561.7 512 544C512 526.3 497.7 512 480 512L480 501C480 458.6 463.1 417.9 433.1 387.9L365.2 320L433.1 252.1C463.1 222.1 480 181.4 480 139L480 128C497.7 128 512 113.7 512 96C512 78.3 497.7 64 480 64L160 64zM416 501L416 512L224 512L224 501C224 475.5 234.1 451.1 252.1 433.1L320 365.2L387.9 433.1C405.9 451.1 416 475.5 416 501z"/>
  </svg>
);

export default function Composer({
  t, value, placeholder, notice, cooldown, hasSession, isBusy, isRecording,
  onChange, onSend, onStartRecording, onStopRecording, onDiscardRecording,
}) {
  const textareaRef = useRef(null);

  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = 'auto';
    textarea.style.height = `${Math.min(textarea.scrollHeight, 200)}px`;
  }, [value, isRecording]);

  useEffect(() => {
    // Keep typing flowing on desktop, without raising the keyboard on a phone.
    if (isBusy || !hasSession || !window.matchMedia('(pointer: fine)').matches) return;
    textareaRef.current?.focus();
  }, [isBusy, hasSession]);

  const handleKeyDown = (e) => {
    // Enter confirms a word in Indian-language input methods while composition is active.
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      onSend();
    }
  };

  return (
    <div className="shrink-0 bg-white px-3 pb-3 pt-2 sm:px-6 sm:pb-5">
      <div className="relative mx-auto w-full max-w-3xl">

        {/* Cooldown badge */}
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
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  onClick={onDiscardRecording}
                  aria-label={t.discardRecording}
                  title={t.discardRecording}
                  className="flex h-10 w-10 items-center justify-center rounded-lg text-gray-600 transition-colors hover:bg-red-100"
                >
                  <Trash2 className="h-5 w-5" strokeWidth={2} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={onStopRecording}
                  aria-label={t.stopRecording}
                  title={t.stopRecording}
                  className="flex h-10 w-10 items-center justify-center rounded-lg text-red-600 transition-colors hover:bg-red-100"
                >
                  <Square className="h-5 w-5 fill-current" strokeWidth={2} aria-hidden="true" />
                </button>
              </div>
            </div>
          ) : (
            <>
              <textarea
                ref={textareaRef}
                value={value}
                onChange={(e) => onChange(e.target.value)}
                onKeyDown={handleKeyDown}
                readOnly={cooldown > 0 || !hasSession}
                aria-label={t.messageLabel}
                placeholder={placeholder}
                enterKeyHint="send"
                maxLength={4000}
                rows={1}
                className={`max-h-[200px] min-h-[56px] w-full resize-none border-none bg-transparent py-4 pl-5 pr-[100px] text-[16px] outline-none focus:ring-0 ${cooldown > 0 ? 'cursor-not-allowed text-red-700 placeholder:text-red-500' : 'placeholder:text-gray-500'} placeholder:truncate`}
              />
              <div className="absolute bottom-1.5 right-2 flex items-center gap-1">
                <button
                  type="button"
                  onClick={onStartRecording}
                  aria-label={t.startRecording}
                  title={t.startRecording}
                  disabled={cooldown > 0 || !hasSession || isBusy}
                  className="flex h-10 w-10 items-center justify-center rounded-full text-gray-600 transition-colors hover:bg-gray-100 hover:text-gray-800 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <Mic className="h-5 w-5" strokeWidth={2} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  aria-label={t.send}
                  onClick={onSend}
                  disabled={!value.trim() || cooldown > 0 || !hasSession || isBusy}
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
  );
}
