import { fillTemplate } from '../i18n.js';
import { isHttpUrl } from '../links.js';

export default function ApplicationChecklist({ assistance, onToggle, disabled, t }) {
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
                  onClick={() => onToggle(item)}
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
      {isHttpUrl(checklist.source_url) && (
        <a
          href={checklist.source_url}
          target="_blank"
          rel="noreferrer noopener"
          className="mt-3 inline-block font-medium text-blue-700 hover:underline"
        >
          {t.openSource}
        </a>
      )}
    </section>
  );
}
