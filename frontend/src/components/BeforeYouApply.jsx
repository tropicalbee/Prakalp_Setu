import { BEFORE_YOU_APPLY_GROUPS } from '../beforeYouApply.js';
import { isHttpUrl } from '../links.js';
import { SourceLink } from './EvidenceCards.jsx';

export default function BeforeYouApply({ card, t }) {
  if (!card || !BEFORE_YOU_APPLY_GROUPS.every((group) => Array.isArray(card[group]))) return null;

  return (
    <details className="mt-4 rounded-xl border border-gray-200 bg-white p-4 text-sm">
      <summary className="cursor-pointer select-none wrap-break-word font-semibold text-gray-900">
        {t.beforeYouApply}: {card.scheme_name}
      </summary>
      {BEFORE_YOU_APPLY_GROUPS.map((group) => (
        <section key={group} className="mt-3" aria-label={t.bya[group]}>
          <h3 className="text-xs font-medium text-gray-600">{t.bya[group]}</h3>
          {card[group].length > 0 && (
            <ul className="mt-1 list-disc space-y-1 pl-5 text-gray-800">
              {card[group].map((item) => (
                <li key={item.quote || item} className="wrap-break-word" lang="en">{item.quote || item}</li>
              ))}
            </ul>
          )}
          {card.incomplete?.includes(group)
            ? <p className="mt-1 text-xs text-gray-600">{t.moreOnScheme}</p>
            : card[group].length === 0 && <p className="mt-1 text-gray-600">{t.notMentioned}</p>}
        </section>
      ))}
      <p className="mt-3 text-xs text-gray-600">{t.recordQuotes}</p>
      {isHttpUrl(card.myscheme_url) && <SourceLink href={card.myscheme_url} label={t.mySchemeLink} />}
    </details>
  );
}
