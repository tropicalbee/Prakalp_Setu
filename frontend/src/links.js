// Only http and https may become links; every other scheme stays plain text.
export const isHttpUrl = (value) => typeof value === 'string' && /^https?:\/\/[^\s]+$/i.test(value);

const URL_PATTERN = /\bhttps?:\/\/[^\s<>"'`।॥]+/gi;
const OPENING_BRACKET = { ')': '(', ']': '[', '}': '{' };

const trimUrl = (match) => {
  let url = match;
  while (url) {
    const last = url.at(-1);
    const opening = OPENING_BRACKET[last];
    // A closing bracket belongs to the address only when the address also opened it.
    const unbalanced = opening && url.split(opening).length < url.split(last).length;
    if (!unbalanced && !'.,;:!?*_~'.includes(last)) break;
    url = url.slice(0, -1);
  }
  return url;
};

export const splitLinks = (value) => {
  const text = String(value || '');
  const parts = [];
  let end = 0;
  for (const match of text.matchAll(URL_PATTERN)) {
    const url = trimUrl(match[0]);
    if (!/^https?:\/\/[^/]/i.test(url)) continue;
    if (match.index > end) parts.push({ text: text.slice(end, match.index) });
    parts.push({ text: url, url });
    end = match.index + url.length;
  }
  if (end < text.length) parts.push({ text: text.slice(end) });
  return parts;
};
