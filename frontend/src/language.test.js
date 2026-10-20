import test from 'node:test';
import assert from 'node:assert/strict';

import {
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
