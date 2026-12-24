import { setImmediate } from 'node:timers';
import test from 'node:test';
import assert from 'node:assert/strict';

import { latestChecklistIndex, setItemCompleted } from './checklist.js';
import { retryDelay, retryUntilSuccess } from './connection.js';
import { coversExclusions } from './beforeYouApply.js';
import { schemeEntries, splitClosingQuestion } from './comparison.js';
import { stringsFor, translations } from './i18n.js';
import {
  canSpeak, detectInputLocale, loadVoices, plainTextForDisplay, plainTextForSpeech,
} from './language.js';
import { isHttpUrl, splitLinks } from './links.js';
import { messagesFromHistory } from './session.js';

const urls = (text) => splitLinks(text).filter((part) => part.url).map((part) => part.url);

test('answers keep their addresses while speech leaves them out', () => {
  const answer = 'Apply at https://pmkisan.gov.in before 31 March';
  assert.equal(plainTextForDisplay(answer), answer);
  assert.equal(plainTextForSpeech(answer), 'Apply at before 31 March');
  assert.equal(plainTextForDisplay('[Portal](https://a.gov.in/x__y_(z)).'), 'Portal (https://a.gov.in/x__y_(z)).');
  assert.equal(plainTextForSpeech('[Portal](https://a.gov.in/x). See https://b.gov.in.'), 'Portal. See.');
  assert.equal(plainTextForDisplay('**https://a.gov.in** or <https://b.gov.in>'), 'https://a.gov.in or https://b.gov.in');
});

test('only http addresses become links, without trailing punctuation or brackets', () => {
  assert.deepEqual(urls('See (https://a.gov.in/p), then http://b.gov.in।'), ['https://a.gov.in/p', 'http://b.gov.in']);
  assert.deepEqual(urls('https://en.wikipedia.org/wiki/A_(B).'), ['https://en.wikipedia.org/wiki/A_(B)']);
  assert.deepEqual(urls('javascript:alert(1) ftp://a.in mailto:a@b.in www.c.in https://'), []);
  assert.equal(splitLinks('a https://b.in c').map((part) => part.text).join(''), 'a https://b.in c');
  assert.equal(isHttpUrl('javascript:alert(1)'), false);
  assert.equal(isHttpUrl(undefined), false);
});

test('tells Marathi from Hindi', () => {
  assert.equal(detectInputLocale('मला शिष्यवृत्ती पाहिजे', 'en-IN'), 'mr-IN');
  assert.equal(detectInputLocale('पीएम किसान योजना मिळेल का?', 'en-IN'), 'mr-IN');
  assert.equal(detectInputLocale('मुझे छात्रवृत्ति के बारे में बताएं', 'mr-IN'), 'hi-IN');
  assert.equal(detectInputLocale('पीएम किसान', 'mr-IN'), 'mr-IN');
  assert.equal(detectInputLocale('पीएम किसान', 'en-IN'), 'hi-IN');
});

test('one Indian word inside an English message does not switch the language', () => {
  assert.equal(detectInputLocale('What is the योजना for farmers?', 'en-IN'), 'en-IN');
  assert.equal(detectInputLocale('Explain কৃষক scheme benefits', 'en-IN'), 'en-IN');
  assert.equal(detectInputLocale('योजना', 'en-IN'), 'hi-IN');
});

test('waits for Chrome to load voices, and gives up after the timeout', async () => {
  let voices = [];
  let listener;
  const synthesis = {
    getVoices: () => voices,
    addEventListener: (name, callback) => { listener = callback; },
    removeEventListener: () => {},
  };
  const pending = loadVoices(synthesis, 1000);
  voices = [{ lang: 'hi-IN' }];
  listener();
  assert.deepEqual(await pending, voices);
  voices = [];
  assert.deepEqual(await loadVoices(synthesis, 1), []);
  assert.equal(canSpeak(null, 'hi-IN'), false);
  assert.equal(canSpeak(null, 'en-IN'), true);
});

test('retries with backoff, honours Retry-After, and retries early when back online', async () => {
  assert.deepEqual([1, 2, 10].map((n) => retryDelay(n)), [500, 1000, 5000]);
  assert.equal(retryDelay(1, 60), 60_000);

  const delays = [];
  let scheduled;
  const timers = {
    setTimeout: (callback, ms) => { scheduled = callback; delays.push(ms); return 1; },
    clearTimeout: () => {},
  };
  const failures = [new Error('offline'), Object.assign(new Error('busy'), { retryAfter: 30 })];
  let result;
  const connection = retryUntilSuccess(async () => {
    if (failures.length) throw failures.shift();
    return 'session';
  }, { onSuccess: (value) => { result = value; }, onError: () => true }, timers);
  const tick = () => new Promise((resolve) => setImmediate(resolve));
  await tick();
  connection.retryNow();
  await tick();
  connection.retryNow();
  await tick();
  assert.equal(result, undefined);
  scheduled();
  await tick();
  assert.equal(result, 'session');
  assert.deepEqual(delays, [500, 30_000]);
});

test('a checklist tick shows at once and counts only completable items', () => {
  const application = {
    checklist: {
      completed_count: 0,
      items: [
        { item_id: 'a', status: 'pending', can_complete: true },
        { item_id: 'b', status: 'needs_review', can_complete: false },
      ],
    },
  };
  const next = setItemCompleted(application, 'a', true);
  assert.equal(next.checklist.completed_count, 1);
  assert.equal(application.checklist.items[0].status, 'pending');
  assert.equal(setItemCompleted(next, 'a', false).checklist.completed_count, 0);
  assert.equal(latestChecklistIndex([{ application }, { content: 'later' }]), 0);
});

test('old tick messages are hidden from history and redaction stays noted', () => {
  const turn = (id, message, count) => ({
    request_id: id, status: 'completed', user_message: message, assistant_message: 'ok',
    result: { application: { checklist: { completed_count: count } } },
  });
  const messages = messagesFromHistory([
    turn('one', 'My number is [PHONE_REDACTED]', 0),
    turn('two', 'Mark item 1 complete', 1),
    turn('three', 'Reopen item 2 as pending', 2),
  ]);
  assert.equal(messages.length, 2);
  assert.equal(messages[1].redacted, true);
  assert.equal(messages[1].application.checklist.completed_count, 2);
});

test('unknown locales fall back to English strings', () => {
  assert.equal(stringsFor(undefined), translations.English);
  assert.equal(stringsFor('mr-IN'), translations.Marathi);
});

test('exclusions move to the before-you-apply card only when it shows them for the same scheme', () => {
  const card = { scheme_id: 's1', cannot_apply: [{ quote: 'x', section: 'exclusions' }] };
  assert.equal(coversExclusions(card, { scheme_id: 's1' }), true);
  assert.equal(coversExclusions(card, { scheme_id: 's2' }), false);
  assert.equal(coversExclusions({ ...card, cannot_apply: [] }, { scheme_id: 's1' }), false);
  assert.equal(coversExclusions(undefined, { scheme_id: 's1' }), false);
});

test('every language has the same strings, and unknown does not read as a bad result', () => {
  const shape = (value) => (typeof value === 'object'
    ? Object.entries(value).map(([key, inner]) => `${key}:${shape(inner)}`).sort().join()
    : (String(value).match(/\{\w+\}/g) || []).join());
  for (const [language, strings] of Object.entries(translations)) {
    assert.equal(shape(strings), shape(translations.English), language);
    assert.notEqual(strings.levels.unknown, strings.statuses.unknown, language);
  }
});

test('schemes come from the comparison, else from the older eligibility and card fields', () => {
  const groups = { cannot_apply: [], cannot_combine: [], deadlines: [], documents: [] };
  const card = { scheme_id: 's1', scheme_name: 'One', ...groups };
  const eligibility = { scheme_id: 's1', scheme_name: 'One', criteria: [] };
  const schemes = [{ scheme_id: 'a', scheme_name: 'A' }, { scheme_id: 'b', scheme_name: 'B' }];
  assert.deepEqual(schemeEntries({ comparison: { schemes }, eligibility }), schemes);
  assert.deepEqual(schemeEntries({ comparison: null, eligibility, beforeYouApply: card }), [
    { scheme_id: 's1', scheme_name: 'One', level: 'unknown', before_you_apply: card },
  ]);
  assert.equal(schemeEntries({ comparison: { schemes: [null] }, eligibility }).length, 1);
  const other = schemeEntries({ eligibility, beforeYouApply: { ...card, scheme_id: 's2' } });
  assert.deepEqual(other.map((scheme) => [scheme.scheme_id, scheme.level]), [['s1', 'unknown'], ['s2', null]]);
  assert.deepEqual(schemeEntries({}), []);
});

test('a closing question is split off without cutting at an amount', () => {
  assert.deepEqual(splitClosingQuestion('One pays more. What is your income?'), ['One pays more.', 'What is your income?']);
  assert.deepEqual(splitClosingQuestion('Noted.\n\nIs it under Rs. 5,000?'), ['Noted.', 'Is it under Rs. 5,000?']);
  assert.deepEqual(splitClosingQuestion('Why? Because.'), ['Why? Because.', '']);
  assert.deepEqual(splitClosingQuestion('आप कहाँ रहते हैं?'), ['', 'आप कहाँ रहते हैं?']);
});

test('a stored turn shows its before-you-apply card again, and older turns still load', () => {
  const turn = (result) => ({
    request_id: 'r', status: 'completed', user_message: 'hi', assistant_message: 'ok', result,
  });
  const card = { scheme_id: 's1' };
  assert.deepEqual(messagesFromHistory([turn({ before_you_apply: card })])[1].beforeYouApply, card);
  assert.equal(messagesFromHistory([turn(undefined)])[1].beforeYouApply, undefined);
  const comparison = { schemes: [] };
  assert.deepEqual(messagesFromHistory([turn({ comparison })])[1].comparison, comparison);
});
