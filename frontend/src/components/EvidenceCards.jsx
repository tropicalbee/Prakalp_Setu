import { fillTemplate } from '../i18n.js';
import { browserLocale } from '../language.js';
import { isHttpUrl } from '../links.js';

const MAX_VISIBLE_SOURCES = 3;

const visibleSources = (sources) => {
  const seen = new Set();
  return sources.filter((source) => {
    const key = `${source.scheme_id}-${source.section}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  }).slice(0, MAX_VISIBLE_SOURCES);
};

export const SourceLink = ({ href, label }) => (
  <a
    href={href}
    target="_blank"
    rel="noreferrer noopener"
    className="mt-3 block w-fit font-medium text-blue-700 hover:underline"
  >
    {label}
  </a>
);

export default function EvidenceCards({ sources, t, locale }) {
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
            {isHttpUrl(source.source_url)
              ? <SourceLink href={source.source_url} label={t.openSource} />
              : <p className="mt-3 text-xs text-amber-800">{t.noSourceLink}</p>}
            {isHttpUrl(source.myscheme_url) && (
              <SourceLink href={source.myscheme_url} label={t.mySchemeLink} />
            )}
            {isHttpUrl(source.reference_url) && (
              <SourceLink href={source.reference_url} label={t.unverifiedLink} />
            )}
          </article>
        );
      })}
    </div>
  );
}
