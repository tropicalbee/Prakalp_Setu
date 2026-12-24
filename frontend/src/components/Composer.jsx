import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowUp, Mic, Square, Trash2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { fillTemplate } from '../i18n.js';

export default function Composer({
  t, value, placeholder, notice, cooldown, hasSession, isBusy, isRecording,
  onChange, onSend, onStartRecording, onStopRecording, onDiscardRecording,
}) {
  const textareaRef = useRef(null);
  // A textarea matches :focus-visible however it was focused, so the keyboard is tracked here.
  const tabbingRef = useRef(false);
  const [keyboardFocus, setKeyboardFocus] = useState(false);

  useEffect(() => {
    const onKey = (event) => { if (event.key === 'Tab') tabbingRef.current = true; };
    const onPointer = () => { tabbingRef.current = false; setKeyboardFocus(false); };
    window.addEventListener('keydown', onKey, true);
    window.addEventListener('pointerdown', onPointer, true);
    return () => {
      window.removeEventListener('keydown', onKey, true);
      window.removeEventListener('pointerdown', onPointer, true);
    };
  }, []);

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
    <div className="shrink-0 bg-background px-4 pt-2 pb-3 sm:px-6">
      <div className="mx-auto w-full max-w-2xl">
        {cooldown > 0 && (
          <p role="status" className="mb-2 text-sm text-warning">{fillTemplate(t.cooldownBadge, { seconds: cooldown })}</p>
        )}
        {notice && <p role="status" className="mb-2 text-sm text-warning">{notice}</p>}

        <div className={`flex w-full items-end gap-1 rounded-2xl border bg-background p-1.5 ${keyboardFocus ? 'border-ring ring-2 ring-ring' : 'has-[textarea:focus]:border-muted-foreground/40'}`}>
          {isRecording ? (
            <>
              <span className="min-h-11 min-w-0 flex-1 px-3 py-2">{t.listening}</span>
              <Button variant="ghost" size="icon" onClick={onDiscardRecording} aria-label={t.discardRecording} title={t.discardRecording} className="size-11 rounded-xl">
                <Trash2 className="size-5" aria-hidden="true" />
              </Button>
              <Button size="icon" onClick={onStopRecording} aria-label={t.stopRecording} title={t.stopRecording} className="size-11 rounded-xl bg-foreground hover:bg-foreground/80">
                <Square className="size-4 fill-current" aria-hidden="true" />
              </Button>
            </>
          ) : (
            <>
              <textarea
                ref={textareaRef}
                value={value}
                onChange={(e) => onChange(e.target.value)}
                onKeyDown={handleKeyDown}
                onFocus={() => setKeyboardFocus(tabbingRef.current)}
                onBlur={() => setKeyboardFocus(false)}
                readOnly={cooldown > 0 || !hasSession}
                aria-label={t.messageLabel}
                placeholder={placeholder}
                enterKeyHint="send"
                maxLength={4000}
                rows={1}
                className="max-h-[200px] min-h-11 min-w-0 flex-1 resize-none bg-transparent px-3 py-2 placeholder:truncate placeholder:text-muted-foreground"
              />
              <Button
                variant="ghost"
                size="icon"
                onClick={onStartRecording}
                aria-label={t.startRecording}
                title={t.startRecording}
                disabled={cooldown > 0 || !hasSession || isBusy}
                className="size-11 rounded-xl text-muted-foreground"
              >
                <Mic className="size-5" aria-hidden="true" />
              </Button>
              <Button
                size="icon"
                aria-label={t.send}
                onClick={onSend}
                disabled={!value.trim() || cooldown > 0 || !hasSession || isBusy}
                className="size-11 rounded-xl disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100"
              >
                <ArrowUp className="size-5" strokeWidth={2.5} aria-hidden="true" />
              </Button>
            </>
          )}
        </div>

        <p className="mt-2 text-center text-xs text-muted-foreground">{t.disclaimer}</p>
      </div>
    </div>
  );
}
