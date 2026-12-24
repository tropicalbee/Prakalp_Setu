import { useId, useState } from 'react';
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogFooter,
  AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu, DropdownMenuCheckboxItem, DropdownMenuContent, DropdownMenuItem,
  DropdownMenuSeparator, DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';

const LANGUAGES = [
  ['en-IN', 'English'], ['hi-IN', 'हिन्दी'], ['bn-IN', 'বাংলা'], ['ta-IN', 'தமிழ்'],
  ['te-IN', 'తెలుగు'], ['mr-IN', 'मराठी'], ['gu-IN', 'ગુજરાતી'], ['ml-IN', 'മലയാളം'],
  ['pa-IN', 'ਪੰਜਾਬੀ'], ['od-IN', 'ଓଡ଼ିଆ'], ['as-IN', 'অসমীয়া'],
];

const ITEM = 'min-h-10 px-2 whitespace-normal';
// The words On and Off replace the check mark.
const TOGGLE = `${ITEM} justify-between gap-3 pr-2 [&_[data-slot=dropdown-menu-checkbox-item-indicator]]:hidden`;

const State = ({ on, t }) => (
  <span aria-hidden="true" className="shrink-0 text-muted-foreground" data-state>{on ? t.on : t.off}</span>
);

export default function Header({
  t, locale, scrolled, hasMessages, persistChat, persistLocked, isAudioEnabled,
  onPersistenceChange, onExport, onDelete, onToggleAudio, onLocaleChange,
}) {
  const [confirming, setConfirming] = useState(false);
  const noteId = useId();

  return (
    <header className={`shrink-0 border-b bg-background ${scrolled ? '' : 'border-transparent'}`}>
      <div className="flex items-center justify-between gap-2 px-4 py-2 sm:px-6">
        <span className="flex min-w-0 items-center gap-2.5 font-semibold">
          <img src="/logo-128.png" alt="" width="28" height="28" className="size-7 shrink-0 rounded-full" />
          Prakalp Setu
        </span>

        <div className="flex shrink-0 items-center gap-1">
          <select
            value={locale}
            onChange={(event) => onLocaleChange(event.target.value)}
            aria-label={t.language}
            className="h-10 min-w-10 cursor-pointer appearance-none rounded-lg bg-transparent px-2 text-right text-sm text-muted-foreground [field-sizing:content] hover:bg-muted hover:text-foreground"
          >
            {LANGUAGES.map(([value, name]) => <option key={value} value={value}>{name}</option>)}
          </select>

          <DropdownMenu>
            <DropdownMenuTrigger render={<Button variant="ghost" className="h-10 min-w-10" />}>
              {t.menu}
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-72 max-w-[calc(100vw-1.5rem)]">
              <DropdownMenuCheckboxItem className={TOGGLE} checked={isAudioEnabled} onCheckedChange={onToggleAudio}>
                <span>{t.readAloud}</span>
                <State on={isAudioEnabled} t={t} />
              </DropdownMenuCheckboxItem>
              <DropdownMenuCheckboxItem
                className={TOGGLE}
                checked={persistChat}
                disabled={persistLocked}
                onCheckedChange={onPersistenceChange}
                aria-describedby={noteId}
              >
                <span>{t.saveChat}</span>
                <State on={persistChat} t={t} />
              </DropdownMenuCheckboxItem>
              <div id={noteId} className="px-2 pb-2 text-xs text-muted-foreground">
                <p>{t.privacyNote}</p>
                {hasMessages && <p className="mt-1">{t.privacyLocked}</p>}
              </div>
              {hasMessages && (
                <>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem className={ITEM} onClick={onExport}>{t.exportChat}</DropdownMenuItem>
                  <DropdownMenuItem className={ITEM} onClick={() => setConfirming(true)}>{t.deleteChat}</DropdownMenuItem>
                </>
              )}
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>

      <AlertDialog open={confirming} onOpenChange={setConfirming}>
        <AlertDialogContent>
          <AlertDialogHeader className="place-items-start text-left">
            <AlertDialogTitle>{t.deleteConfirm}</AlertDialogTitle>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel className="h-10">{t.cancel}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              className="h-10"
              onClick={() => { setConfirming(false); onDelete(); }}
            >
              {t.deleteChat}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </header>
  );
}
