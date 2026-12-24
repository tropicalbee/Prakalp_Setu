import { BEFORE_YOU_APPLY_GROUPS } from '../beforeYouApply.js';
import { isHttpUrl } from '../links.js';
import { SourceLink } from './EvidenceCards.jsx';

export default function BeforeYouApply({ card, t }) {
  return (
    <div className="pb-2 text-sm">
      {BEFORE_YOU_APPLY_GROUPS.map((group) => (
        <section key={group} className="mt-3" aria-label={t.bya[group]}>
          <h4 className="font-medium">{t.bya[group]}</h4>
          {card[group].length > 0 && (
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {card[group].map((item) => (
                <li key={item.quote || item} lang="en">{item.quote || item}</li>
              ))}
            </ul>
          )}
          {card.incomplete?.includes(group)
            ? <p className="mt-1 text-xs text-muted-foreground">{t.moreOnScheme}</p>
            : card[group].length === 0 && <p className="mt-1 text-muted-foreground">{t.notMentioned}</p>}
        </section>
      ))}
      <p className="mt-3 text-xs text-muted-foreground">{t.recordQuotes}</p>
      {isHttpUrl(card.myscheme_url) && <SourceLink href={card.myscheme_url} label={t.mySchemeLink} />}
    </div>
  );
}
