export const LANGUAGE_BY_LOCALE = Object.freeze({
  'en-IN': 'English',
  'hi-IN': 'Hindi',
  'bn-IN': 'Bengali',
  'ta-IN': 'Tamil',
  'te-IN': 'Telugu',
  'mr-IN': 'Marathi',
  'gu-IN': 'Gujarati',
  'ml-IN': 'Malayalam',
  'pa-IN': 'Punjabi',
  'od-IN': 'Odia',
  'as-IN': 'Assamese',
});

const SCRIPT_LOCALES = [
  [/[஀-௿]/u, 'ta-IN'],
  [/[ఀ-౿]/u, 'te-IN'],
  [/[઀-૿]/u, 'gu-IN'],
  [/[ഀ-ൿ]/u, 'ml-IN'],
  [/[਀-੿]/u, 'pa-IN'],
  [/[଀-୿]/u, 'od-IN'],
];

const BANGLISH_MARKERS = new Set([
  'ami', 'amar', 'amake', 'amader', 'apni', 'apnar', 'ache', 'achhi',
  'bolchi', 'chai', 'hobe', 'jonno', 'kemon', 'kivabe', 'kothay',
  'nomoskar', 'sarkari', 'theke', 'tomar', 'tumi',
]);

const normalizedWords = (text) => (
  String(text || '')
    .toLocaleLowerCase('en-IN')
    .match(/[a-z]+/g) || []
);

const MARATHI_WORDS = new Set([
  'आहे', 'आहेत', 'मला', 'माझे', 'माझी', 'माझ्या', 'तुम्ही', 'कसा', 'कशी', 'पाहिजे',
  'हवी', 'हवे', 'हवा', 'नाही', 'आणि', 'मी', 'साठी',
]);
const HINDI_WORDS = new Set([
  'है', 'हैं', 'मैं', 'मुझे', 'मेरा', 'मेरी', 'का', 'की', 'के', 'में', 'नहीं', 'और', 'क्या', 'कौन',
]);

const devanagariLocale = (value, currentLocale) => {
  // ळ is everyday Marathi and absent from Hindi, so it outweighs a shared particle such as का.
  let marathi = value.includes('ळ') ? 2 : 0;
  let hindi = 0;
  for (const word of value.match(/[\u0900-\u0963\u0971-\u097F]+/g) || []) {
    if (MARATHI_WORDS.has(word) || word.endsWith('साठी')) marathi += 1;
    if (HINDI_WORDS.has(word)) hindi += 1;
  }
  if (marathi !== hindi) return marathi > hindi ? 'mr-IN' : 'hi-IN';
  return currentLocale === 'mr-IN' ? 'mr-IN' : 'hi-IN';
};

// The Indian script with the most words, and how many words are written in anything else.
const dominantScript = (value) => {
  const counts = new Map();
  let total = 0;
  for (const word of value.replace(/[।॥]/g, ' ').match(/[\p{L}\p{M}]+/gu) || []) {
    total += 1;
    const script = word.match(/[\u0900-\u0D7F]/u);
    if (!script) continue;
    // Each Indian script occupies its own 128-code-point block.
    const block = script[0].codePointAt(0) >> 7;
    counts.set(block, [...(counts.get(block) || []), word]);
  }
  const words = [...counts.values()].sort((a, b) => b.length - a.length)[0];
  return words ? { text: words.join(' '), count: words.length, others: total - words.length } : null;
};

export const detectInputLocale = (text, currentLocale = 'en-IN') => {
  const value = String(text || '');
  const dominant = dominantScript(value);

  if (dominant) {
    // One quoted word, such as a scheme name, is not a change of language.
    if (dominant.count === 1 && dominant.others >= 2) return currentLocale;
    if (/[ঀ-৿]/u.test(dominant.text)) {
      if (currentLocale === 'as-IN' || /[ৰৱ]/u.test(dominant.text)) return 'as-IN';
      return 'bn-IN';
    }
    if (/[ऀ-ॿ]/u.test(dominant.text)) return devanagariLocale(dominant.text, currentLocale);
    const scriptMatch = SCRIPT_LOCALES.find(([pattern]) => pattern.test(dominant.text));
    if (scriptMatch) return scriptMatch[1];
  }

  const words = normalizedWords(value);
  const banglishScore = new Set(
    words.filter((word) => BANGLISH_MARKERS.has(word)),
  ).size;
  if (banglishScore >= 2) return 'bn-IN';

  return currentLocale;
};

const stripMarkdown = (value) => value
  .replace(/^\s*#{1,6}\s+/gm, '')
  // A quote marker only counts at a line start: "income > 2 lakh" must keep its meaning.
  .replace(/^\s*>\s?/gm, '')
  .replace(/(^|\n)\s*[-+*]\s+/g, '$1')
  // Addresses are matched first so that underscores inside them survive.
  .replace(/(https?:\/\/[^\s<>`]*?)(?=[*_~`.,;:!?)\]]*(?:[\s<>]|$))|\*\*|__|`|~~/g, (match, url) => url || '')
  .replace(/(^|\s)\*(\S[^*\n]*)\*/g, '$1$2')
  .replace(/[ \t]+/g, ' ')
  .replace(/\n{3,}/g, '\n\n')
  .trim();

const withoutCodeAndImages = (value) => String(value || '')
  .replace(/```[\s\S]*?```/g, ' ')
  .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');

// A link target may itself contain one level of brackets.
const MARKDOWN_LINK = /\[([^\]]+)\]\(\s*((?:[^()\s]|\([^()\s]*\))*)[^)]*\)/g;

export const plainTextForDisplay = (value) => stripMarkdown(withoutCodeAndImages(value)
  .replace(MARKDOWN_LINK, (match, label, url) => (
    !url || label === url ? label : `${label} (${url})`
  ))
  .replace(/<(https?:\/\/[^>\s]+)>/g, '$1'));

export const plainTextForSpeech = (value) => stripMarkdown(withoutCodeAndImages(value)
  .replace(MARKDOWN_LINK, '$1')
  .replace(/\s*[(<]https?:\/\/[^\s<>]+[)>]/g, '')
  // Sentence punctuation after an address is not part of it.
  .replace(/https?:\/\/[^\s<>]*[^\s<>.,;:!?।)\]]/g, ' '))
  .replace(/\s+/g, ' ')
  .replace(/ ([.,;:!?।])/g, '$1')
  .trim();

// Sarvam calls Odia "od-IN"; browsers and BCP 47 use "or-IN".
export const browserLocale = (locale) => (locale === 'od-IN' ? 'or-IN' : locale);

export const voiceForLocale = (voices, locale) => {
  if (!Array.isArray(voices)) return null;
  const normalizedLocale = browserLocale(String(locale || '')).toLowerCase();
  const language = normalizedLocale.split('-')[0];
  return voices.find((voice) => voice.lang?.toLowerCase() === normalizedLocale)
    || voices.find((voice) => voice.lang?.toLowerCase().split('-')[0] === language)
    || null;
};

// Chrome fills the voice list after the first request for it.
export const loadVoices = (synthesis, timeoutMs = 1000) => new Promise((resolve) => {
  const ready = synthesis.getVoices();
  if (ready.length > 0) {
    resolve(ready);
    return;
  }
  let timer;
  const finish = () => {
    clearTimeout(timer);
    synthesis.removeEventListener('voiceschanged', finish);
    resolve(synthesis.getVoices());
  };
  timer = setTimeout(finish, timeoutMs);
  synthesis.addEventListener('voiceschanged', finish);
});

// The default voice can read English; an Indian language needs a matching voice.
export const canSpeak = (voice, locale) => Boolean(voice) || String(locale).startsWith('en');
