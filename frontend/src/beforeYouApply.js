export const BEFORE_YOU_APPLY_GROUPS = ['cannot_apply', 'cannot_combine', 'deadlines', 'documents'];

// The eligibility card drops its exclusion list only when this card really shows them.
export const coversExclusions = (card, assessment) => (
  Boolean(card?.cannot_apply?.length) && card.scheme_id === assessment?.scheme_id
);
