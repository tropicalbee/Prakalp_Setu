import { visibleSources } from '../comparison.js';
import { fillTemplate } from '../i18n.js';
import { browserLocale } from '../language.js';
import { isHttpUrl } from '../links.js';

export const SourceLink = ({ href, label }) => (
  <a
    href={href}
    target="_blank"
    rel="noreferrer noopener"
    className="flex min-h-10 w-fit max-w-full items-center font-medium text-primary underline"
  >
    {label}
  </a>
);

export default function EvidenceCards({ sources, t, locale }) {
  if (!Array.isArray(sources) || sources.length === 0) return null;
  return (
    <div className="divide-y text-sm">
      {visibleSources(sources).map((source) => {
        const isVerified = source.source_status === 'verified';
        const verifiedDate = source.last_verified_at
          ? new Date(source.last_verified_at).toLocaleDateString(browserLocale(locale))
          : '';
        return (
          <article key={`${source.scheme_id}-${source.section}`} className="py-3">
            <h4 className="font-medium">{source.scheme_name}</h4>
            <p className="text-xs text-muted-foreground">
              {t.sections[source.section] || source.section}
              {' · '}
              <span className={isVerified ? undefined : 'text-warning'}>
                {isVerified ? fillTemplate(t.verifiedOn, { date: verifiedDate }) : t.needsVerification}
              </span>
            </p>
            <p className="mt-2 whitespace-pre-wrap text-muted-foreground" lang="en">{source.excerpt || source.supporting_text}</p>
            {isHttpUrl(source.source_url)
              ? <SourceLink href={source.source_url} label={t.openSource} />
              : <p className="mt-2 text-xs text-warning">{t.noSourceLink}</p>}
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
