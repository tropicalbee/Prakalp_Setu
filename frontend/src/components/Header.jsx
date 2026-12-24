import { useEffect, useRef } from 'react';
import { Download, Globe, Shield, Trash2, Volume2, VolumeX } from 'lucide-react';

export default function Header({
  t, locale, hasMessages, persistChat, persistLocked, isAudioEnabled,
  onPersistenceChange, onExport, onDelete, onToggleAudio, onLocaleChange,
}) {
  const privacyRef = useRef(null);

  useEffect(() => {
    const closeOnOutsideClick = (event) => {
      if (privacyRef.current?.open && !privacyRef.current.contains(event.target)) {
        privacyRef.current.open = false;
      }
    };
    document.addEventListener('pointerdown', closeOnOutsideClick);
    return () => document.removeEventListener('pointerdown', closeOnOutsideClick);
  }, []);

  return (
    <header className="z-10 shrink-0 border-b border-gray-100 bg-white">
      <div className="flex items-center justify-between gap-2 px-3 py-2.5 sm:px-6 sm:py-3.5">
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center overflow-hidden rounded-full border border-gray-100 bg-white">
            <img src="/logo-128.png" alt="" width="32" height="32" className="h-full w-full object-cover" />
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
                  onChange={onPersistenceChange}
                  disabled={persistLocked}
                />
                <span>{t.saveChat}</span>
              </label>
              <p className="mt-2 text-xs text-gray-600">{t.privacyNote}</p>
              {hasMessages && (
                <>
                  <p className="mt-2 text-xs text-gray-600">{t.privacyLocked}</p>
                  <button
                    type="button"
                    onClick={onExport}
                    className="mt-3 flex w-full items-center gap-2 rounded-lg border border-gray-200 px-3 py-2 text-left hover:bg-gray-50"
                  >
                    <Download size={16} aria-hidden="true" />
                    {t.exportChat}
                  </button>
                </>
              )}
            </div>
          </details>

          {hasMessages && (
            <button
              type="button"
              onClick={onDelete}
              aria-label={t.deleteChat}
              title={t.deleteChat}
              className="flex h-10 w-10 items-center justify-center rounded-full text-gray-600 transition-all hover:bg-red-50 hover:text-red-700"
            >
              <Trash2 size={18} aria-hidden="true" />
            </button>
          )}

          <button
            type="button"
            onClick={onToggleAudio}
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
              value={locale}
              onChange={(event) => onLocaleChange(event.target.value)}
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
  );
}
