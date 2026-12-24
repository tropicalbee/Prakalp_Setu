import { fillTemplate } from '../i18n.js';
import { isHttpUrl } from '../links.js';
import { SourceLink } from './EvidenceCards.jsx';
import TextButton from './TextButton.jsx';

export default function ApplicationChecklist({ assistance, onToggle, disabled, t }) {
  const checklist = assistance?.checklist;
  if (!checklist || !Array.isArray(checklist.items)) return null;

  return (
    <section className="mt-4 text-sm" aria-label={t.checklist}>
      <h3 className="font-medium">{t.checklist}: {checklist.scheme_name}</h3>
      <p className="text-xs text-muted-foreground">
        {fillTemplate(t.completeCount, { done: checklist.completed_count, total: checklist.total_completable })}
      </p>
      <ol className="mt-2 divide-y border-y">
        {checklist.items.map((item, index) => (
          <li key={item.item_id} className="flex items-start gap-3 py-2">
            <span className="tabular-nums text-muted-foreground">{index + 1}.</span>
            <div className="min-w-0 flex-1">
              <p className={item.status === 'completed' ? 'text-muted-foreground line-through' : undefined}>
                {item.title}
              </p>
              <p className="text-xs text-muted-foreground">{t.itemStatuses[item.status] || item.status}</p>
            </div>
            {item.can_complete && (
              <TextButton disabled={disabled} onClick={() => onToggle(item)} className="max-w-[40%] justify-end text-right text-foreground">
                {item.status === 'completed' ? t.reopen : t.markComplete}
              </TextButton>
            )}
          </li>
        ))}
      </ol>
      {assistance.update_error && <p className="mt-2 text-xs text-warning">{assistance.update_error}</p>}
      {assistance.action_blocked && <p className="mt-2 text-xs font-medium text-warning">{t.actionBlocked}</p>}
      <p className="mt-2 text-xs text-warning">{assistance.safety_boundary}</p>
      {isHttpUrl(checklist.source_url) && <SourceLink href={checklist.source_url} label={t.openSource} />}
    </section>
  );
}
