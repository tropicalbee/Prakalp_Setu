import { BEFORE_YOU_APPLY_GROUPS } from './beforeYouApply.js';

export const isCard = (card) => Boolean(card) && BEFORE_YOU_APPLY_GROUPS.every((group) => Array.isArray(card[group]));

const isScheme = (scheme) => (
  typeof scheme?.scheme_id === 'string' && typeof scheme.scheme_name === 'string'
);

const MAX_VISIBLE_SOURCES = 3;

export const visibleSources = (sources) => {
  const seen = new Set();
  return sources.filter((source) => {
    const key = `${source.scheme_id}-${source.section}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  }).slice(0, MAX_VISIBLE_SOURCES);
};

// A sentence ends at punctuation or a new line, but not after "Rs." or before a number.
const SENTENCE_BREAK = /\n+|(?<!\b(?:Rs|No|Dr|Mr|Mrs|St|e\.g|i\.e))[.!?।॥]\s+(?=[^\d\s])/g;

export const splitClosingQuestion = (value) => {
  const text = value.trimEnd();
  if (!text.endsWith('?')) return [value, ''];
  const last = [...text.matchAll(SENTENCE_BREAK)].at(-1);
  const start = last ? last.index + last[0].length : 0;
  return [text.slice(0, start).trimEnd(), text.slice(start)];
};

// The schemes to list under a reply: the comparison, or else what the older fields describe.
export const schemeEntries = ({ comparison, eligibility, beforeYouApply }) => {
  const compared = Array.isArray(comparison?.schemes) ? comparison.schemes.filter(isScheme) : [];
  if (compared.length > 0) return compared;

  const card = isCard(beforeYouApply) ? beforeYouApply : null;
  const entries = [];
  if (Array.isArray(eligibility?.criteria)) {
    entries.push({
      scheme_id: eligibility.scheme_id,
      scheme_name: eligibility.scheme_name,
      level: eligibility.level || 'unknown',
      ...(eligibility.missing_fact && { missing_fact: eligibility.missing_fact }),
      before_you_apply: card?.scheme_id === eligibility.scheme_id ? card : null,
    });
  }
  // A card for another scheme, or with no assessment, has no level to report.
  if (card && entries[0]?.before_you_apply !== card) {
    entries.push({ scheme_id: card.scheme_id, scheme_name: card.scheme_name, level: null, before_you_apply: card });
  }
  return entries;
};
