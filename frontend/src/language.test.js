import test from 'node:test';
import assert from 'node:assert/strict';

import { fillTemplate, translations } from './i18n.js';
import {
  LANGUAGE_BY_LOCALE,
  browserLocale,
  detectInputLocale,
  plainTextForDisplay,
  plainTextForSpeech,
  voiceForLocale,
} from './language.js';

test('detects Bengali script and common Banglish phrases', () => {
  assert.equal(detectInputLocale('আমি কোন প্রকল্পের যোগ্য?', 'en-IN'), 'bn-IN');
  assert.equal(
    detectInputLocale('ami ki ki government scheme er jonno eligible?', 'en-IN'),
    'bn-IN',
  );
  assert.equal(detectInputLocale('ami west bengal theke bolchi', 'en-IN'), 'bn-IN');
});

test('does not override the selected locale for ordinary English', () => {
  assert.equal(
    detectInputLocale('Which government schemes am I eligible for?', 'en-IN'),
    'en-IN',
  );
  assert.equal(detectInputLocale('Tell me about this scheme', 'hi-IN'), 'hi-IN');
  assert.equal(detectInputLocale('मला मदत हवी आहे', 'mr-IN'), 'mr-IN');
  assert.equal(detectInputLocale('মোক সহায় লাগে', 'as-IN'), 'as-IN');
});

test('removes Markdown control characters before speech', () => {
  assert.equal(
    plainTextForSpeech('You may qualify for **Student Support**. [Check details](https://example.gov).'),
    'You may qualify for Student Support. Check details.',
  );
  assert.equal(plainTextForDisplay('**One**\n\n**Two**'), 'One\n\nTwo');
});

test('selects an exact or language-compatible browser voice', () => {
  const voices = [
    { lang: 'en-US', name: 'English' },
    { lang: 'bn-BD', name: 'Bengali' },
  ];
  assert.equal(voiceForLocale(voices, 'bn-IN')?.name, 'Bengali');
});

test('maps the Odia provider code to the browser language code', () => {
  assert.equal(browserLocale('od-IN'), 'or-IN');
  assert.equal(voiceForLocale([{ lang: 'or-IN', name: 'Odia' }], 'od-IN')?.name, 'Odia');
  assert.equal(voiceForLocale([{ lang: 'en-US', name: 'English' }], 'od-IN'), null);
});

test('keeps comparison signs and underscores that carry meaning', () => {
  assert.equal(plainTextForDisplay('Income > 2 lakh'), 'Income > 2 lakh');
  assert.equal(plainTextForDisplay('PM_KISAN and 5 * 2'), 'PM_KISAN and 5 * 2');
  assert.equal(plainTextForDisplay('> quoted line'), 'quoted line');
});

test('every language defines every UI string', () => {
  const required = Object.keys(translations.English);
  for (const [language, strings] of Object.entries(translations)) {
    assert.deepEqual(required.filter((key) => !(key in strings)), [], language);
    assert.equal(strings.examples.length, 3, language);
  }
  assert.equal(Object.keys(translations).length, Object.keys(LANGUAGE_BY_LOCALE).length);
});

test('fills named values into a translated template', () => {
  assert.equal(fillTemplate('{done}/{total} complete', { done: 1, total: 4 }), '1/4 complete');
});
