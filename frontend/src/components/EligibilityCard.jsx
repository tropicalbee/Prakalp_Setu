import { fillTemplate } from '../i18n.js';

// The criteria and exclusions behind one scheme's level, shown under its Sources.
export default function EligibilityCard({ assessment, t, hideExclusions, shownText }) {
  if (!assessment || !Array.isArray(assessment.criteria)) return null;
  const conditions = assessment.criteria.filter((criterion) => criterion.operator !== 'exclusion');
  const checkedCriteria = conditions.filter((criterion) => criterion.fact_key);
  const manualCount = conditions.filter((criterion) => criterion.operator === 'manual_review').length;
  // An exclusion already quoted in a source excerpt below is not listed again.
  const exclusions = hideExclusions ? [] : assessment.criteria.filter((criterion) => (
    criterion.operator === 'exclusion'
    && !(criterion.evidence && shownText.some((text) => text?.includes(criterion.evidence)))
  ));

  return (
    <div className="mt-2 text-sm">
      {checkedCriteria.length > 0 && (
        <ul className="divide-y">
          {checkedCriteria.map((criterion) => (
            <li key={criterion.criterion_id} className="py-2">
              <div className="flex items-start justify-between gap-3">
                <p className="min-w-0 font-medium">{criterion.explanation}</p>
                <span className="max-w-[40%] text-xs text-muted-foreground">{t.statuses[criterion.status] || t.statuses.unknown}</span>
              </div>
              <p className="mt-1 text-muted-foreground" lang="en">{criterion.evidence}</p>
            </li>
          ))}
        </ul>
      )}
      {exclusions.length > 0 && (
        <div className="mt-2">
          <p className="font-medium text-warning">{t.cannotApplyIf}</p>
          <ul className="mt-1 list-disc space-y-1 pl-5">
            {exclusions.map((criterion) => (
              <li key={criterion.criterion_id}>{criterion.evidence || criterion.explanation}</li>
            ))}
          </ul>
        </div>
      )}
      {manualCount > 0 && (
        <p className="mt-2 text-xs text-muted-foreground">{fillTemplate(t.manualConditions, { count: manualCount })}</p>
      )}
    </div>
  );
}
