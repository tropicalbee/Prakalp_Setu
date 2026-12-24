import { useId, useState } from 'react';
import { coversExclusions } from '../beforeYouApply.js';
import { isCard, schemeEntries, visibleSources } from '../comparison.js';
import { isHttpUrl } from '../links.js';
import BeforeYouApply from './BeforeYouApply.jsx';
import EligibilityCard from './EligibilityCard.jsx';
import EvidenceCards, { SourceLink } from './EvidenceCards.jsx';
import TextButton from './TextButton.jsx';

const Toggle = ({ open, controls, onClick, children }) => (
  <TextButton aria-expanded={open} aria-controls={open ? controls : undefined} onClick={onClick}>
    {children}
  </TextButton>
);

const Scheme = ({ scheme, assessment, sources, others, t, locale }) => {
  const [open, setOpen] = useState({ card: false, sources: false });
  const id = useId();
  const card = isCard(scheme.before_you_apply) ? scheme.before_you_apply : null;
  const ownUrl = isHttpUrl(scheme.myscheme_url) && !sources.some((source) => source.myscheme_url === scheme.myscheme_url)
    ? scheme.myscheme_url : null;
  const hasEvidence = Boolean(assessment) || sources.length > 0 || others.length > 0 || Boolean(ownUrl);
  const toggle = (key) => setOpen((current) => ({ ...current, [key]: !current[key] }));

  return (
    <li className="py-3" aria-labelledby={`${id}-name`}>
      <h3 id={`${id}-name`} className="font-medium">{scheme.scheme_name || t.selectedScheme}</h3>
      {scheme.amount && <p className="text-sm" lang="en">“{scheme.amount}”</p>}
      {scheme.level && (
        <p className="text-sm">
          {scheme.level === 'unknown' && !scheme.reason && !scheme.missing_fact
            ? t.readConditions : t.levels[scheme.level] || t.levels.unknown}
          {scheme.reason && <span className="text-muted-foreground"> · {scheme.reason}</span>}
        </p>
      )}
      {scheme.warning && <p className="text-sm text-warning" lang="en" data-warning>“{scheme.warning}”</p>}
      {(card || hasEvidence) && (
        <div className="flex flex-wrap gap-x-5">
          {card && <Toggle open={open.card} controls={`${id}-card`} onClick={() => toggle('card')}>{t.beforeYouApply}</Toggle>}
          {hasEvidence && <Toggle open={open.sources} controls={`${id}-sources`} onClick={() => toggle('sources')}>{t.sources}</Toggle>}
        </div>
      )}
      {card && open.card && <div id={`${id}-card`}><BeforeYouApply card={card} t={t} /></div>}
      {hasEvidence && open.sources && (
        <div id={`${id}-sources`}>
          <EligibilityCard
            assessment={assessment}
            t={t}
            hideExclusions={coversExclusions(card, assessment)}
            shownText={visibleSources(sources).map((source) => source.excerpt || source.supporting_text)}
          />
          <EvidenceCards sources={sources} t={t} locale={locale} />
          <EvidenceCards sources={others} t={t} locale={locale} />
          {ownUrl && <SourceLink href={ownUrl} label={t.mySchemeLink} />}
        </div>
      )}
    </li>
  );
};

// Sources that belong to no listed scheme, such as for a general question.
const OtherSources = ({ sources, t, locale }) => {
  const [open, setOpen] = useState(false);
  const id = useId();
  if (sources.length === 0) return null;
  return (
    <div>
      <Toggle open={open} controls={id} onClick={() => setOpen(!open)}>{t.sources}</Toggle>
      {open && <div id={id}><EvidenceCards sources={sources} t={t} locale={locale} /></div>}
    </div>
  );
};

export default function SchemeList({ message, t, locale }) {
  const schemes = schemeEntries(message);
  const sources = Array.isArray(message.sources) ? message.sources : [];
  const assessment = Array.isArray(message.eligibility?.criteria) ? message.eligibility : null;
  const listed = new Set(schemes.map((scheme) => scheme.scheme_id));
  const compared = Array.isArray(message.comparison?.schemes) && message.comparison.schemes.length > 0;
  const alternatives = compared ? [] : (assessment?.alternatives || []).filter((item) => item.level !== 'unlikely');
  if (schemes.length === 0 && sources.length === 0) return null;
  const others = sources.filter((source) => !listed.has(source.scheme_id));
  // With one scheme there is one Sources button, holding the other sources too.
  const single = schemes.length === 1;

  return (
    <div className="mt-3">
      {locale !== 'en-IN' && <p className="text-xs text-muted-foreground">{t.quotedInEnglish}</p>}
      {schemes.length > 0 && (
        <ul className="divide-y border-t" aria-label={t.eligibilityGuidance}>
          {schemes.map((scheme) => (
            <Scheme
              key={scheme.scheme_id}
              scheme={scheme}
              assessment={assessment?.scheme_id === scheme.scheme_id ? assessment : null}
              sources={sources.filter((source) => source.scheme_id === scheme.scheme_id)}
              t={t}
              others={single ? others : []}
              locale={locale}
            />
          ))}
        </ul>
      )}
      {!single && <OtherSources sources={others} t={t} locale={locale} />}
      {alternatives.length > 0 && (
        <div className="border-t py-3 text-sm">
          <p className="font-medium">{t.alsoConsider}</p>
          <ul className="mt-1 space-y-1">
            {alternatives.map((item) => (
              <li key={item.scheme_id}>
                {item.scheme_name}
                <span className="text-muted-foreground"> · {t.levels[item.level] || t.levels.unknown}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {assessment && <p className="mt-1 text-xs text-muted-foreground">{assessment.disclaimer || t.guidanceOnly}</p>}
    </div>
  );
}
