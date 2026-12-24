import { fillTemplate } from '../i18n.js';

const MAX_VISIBLE_EXCLUSIONS = 5;

const levelStyles = {
  likely: 'bg-green-100 text-green-800',
  possible: 'bg-blue-100 text-blue-800',
  unknown: 'bg-amber-100 text-amber-800',
  unlikely: 'bg-red-100 text-red-800',
};

export default function EligibilityCard({ assessment, t, hideExclusions }) {
  if (!assessment || !Array.isArray(assessment.criteria)) return null;
  const exclusions = assessment.criteria.filter((criterion) => criterion.operator === 'exclusion');
  const conditions = assessment.criteria.filter((criterion) => criterion.operator !== 'exclusion');
  const checkedCriteria = conditions.filter((criterion) => criterion.fact_key);
  const manualCount = conditions.filter((criterion) => criterion.operator === 'manual_review').length;
  const alternatives = (assessment.alternatives || []).filter((item) => item.level !== 'unlikely');
  const level = assessment.level || 'unknown';

  return (
    <section className="mt-4 rounded-xl border border-gray-200 bg-white p-4 text-sm" aria-label={t.eligibilityGuidance}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="text-xs font-medium uppercase tracking-wide text-gray-600">{t.eligibilityGuidance}</p>
          <h3 className="mt-1 font-semibold text-gray-900">{assessment.scheme_name || t.selectedScheme}</h3>
        </div>
        <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${levelStyles[level] || levelStyles.unknown}`}>
          {t.levels[level] || t.levels.unknown}
        </span>
      </div>
      {checkedCriteria.length > 0 && (
        <ul className="mt-3 space-y-2">
          {checkedCriteria.map((criterion) => (
            <li key={criterion.criterion_id} className="rounded-lg bg-gray-50 p-3">
              <div className="flex items-start justify-between gap-3">
                <p className="min-w-0 font-medium text-gray-800">{criterion.explanation}</p>
                <span className="shrink-0 text-xs text-gray-600">{t.statuses[criterion.status] || t.statuses.unknown}</span>
              </div>
              <p className="mt-1 wrap-break-word text-xs text-gray-600">{criterion.evidence}</p>
            </li>
          ))}
        </ul>
      )}
      {!hideExclusions && exclusions.length > 0 && (
        <div className="mt-3">
          <p className="text-xs font-medium text-red-700">{t.cannotApplyIf}</p>
          <ul className="mt-1 list-disc space-y-1 pl-5 text-gray-800">
            {exclusions.slice(0, MAX_VISIBLE_EXCLUSIONS).map((criterion) => (
              <li key={criterion.criterion_id} className="wrap-break-word">{criterion.evidence || criterion.explanation}</li>
            ))}
          </ul>
          {exclusions.length > MAX_VISIBLE_EXCLUSIONS && (
            <p className="mt-1 text-xs text-gray-600">
              {fillTemplate(t.moreItems, { count: exclusions.length - MAX_VISIBLE_EXCLUSIONS })}
            </p>
          )}
        </div>
      )}
      {manualCount > 0 && (
        <p className="mt-2 text-xs text-gray-600">{fillTemplate(t.manualConditions, { count: manualCount })}</p>
      )}
      {alternatives.length > 0 && (
        <div className="mt-3">
          <p className="text-xs font-medium text-gray-600">{t.alsoConsider}</p>
          <ul className="mt-1 space-y-1">
            {alternatives.map((item) => (
              <li key={item.scheme_id} className="flex items-start justify-between gap-3 text-gray-800">
                <span className="min-w-0">{item.scheme_name}</span>
                <span className="shrink-0 text-xs text-gray-600">{t.levels[item.level] || t.levels.unknown}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="mt-3 text-xs text-amber-800">{assessment.disclaimer || t.guidanceOnly}</p>
    </section>
  );
}
