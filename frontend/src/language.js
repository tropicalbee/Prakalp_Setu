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

export const detectInputLocale = (text, currentLocale = 'en-IN') => {
  const value = String(text || '');
  if (/[ঀ-৿]/u.test(value)) {
    if (currentLocale === 'as-IN' || /[ৰৱ]/u.test(value)) return 'as-IN';
    return 'bn-IN';
  }

  if (/[ऀ-ॿ]/u.test(value)) {
    return currentLocale === 'mr-IN' ? 'mr-IN' : 'hi-IN';
  }

  const scriptMatch = SCRIPT_LOCALES.find(([pattern]) => pattern.test(value));
  if (scriptMatch) return scriptMatch[1];

  const words = normalizedWords(value);
  const banglishScore = new Set(
    words.filter((word) => BANGLISH_MARKERS.has(word)),
  ).size;
  if (banglishScore >= 2) return 'bn-IN';

  return currentLocale;
};

export const plainTextForDisplay = (value) => String(value || '')
  .replace(/```[\s\S]*?```/g, ' ')
  .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
  .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
  .replace(/<https?:\/\/[^>]+>/g, ' ')
  .replace(/https?:\/\/\S+/g, ' ')
  .replace(/^\s*#{1,6}\s+/gm, '')
  // A quote marker only counts at a line start: "income > 2 lakh" must keep its meaning.
  .replace(/^\s*>\s?/gm, '')
  .replace(/(^|\n)\s*[-+*]\s+/g, '$1')
  .replace(/\*\*|__|`|~~/g, '')
  .replace(/(^|\s)\*(\S[^*\n]*)\*/g, '$1$2')
  .replace(/[ \t]+/g, ' ')
  .replace(/\n{3,}/g, '\n\n')
  .trim();

export const plainTextForSpeech = (value) => plainTextForDisplay(value)
  .replace(/\s+/g, ' ')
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
