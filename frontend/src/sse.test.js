import assert from 'node:assert/strict';
import test from 'node:test';

import { consumeSseStream } from './sse.js';

const streamOf = (...parts) => {
  const encoder = new TextEncoder();
  const chunks = parts.map((part) => encoder.encode(part));
  return {
    body: {
      getReader: () => ({
        read: async () => (chunks.length
          ? { value: chunks.shift(), done: false }
          : { value: undefined, done: true }),
      }),
    },
  };
};

test('keeps eligibility and checklist data from the same result event', async () => {
  const result = await consumeSseStream(
    streamOf('event: result\ndata: {"eligibility":{"level":"possible"},"application":{"checklist":{"items":[]}},"before_you_apply":{"scheme_id":"s1"},"comparison":{"schemes":[{"scheme_id":"s1"}]}}\n\n'),
    () => {},
  );

  assert.equal(result.comparison.schemes[0].scheme_id, 's1');
  assert.equal(result.eligibility.level, 'possible');
  assert.equal(result.beforeYouApply.scheme_id, 's1');
  assert.deepEqual(result.application.checklist.items, []);
});

test('reassembles an event split across network chunks', async () => {
  const events = [];
  const result = await consumeSseStream(
    streamOf('event: tok', 'en\ndata: {"text":"नमस्ते"}\n', '\nevent: done\ndata: {}\n\n'),
    (name) => events.push(name),
  );

  assert.equal(result.text, 'नमस्ते');
  assert.deepEqual(events, ['token', 'done']);
});

test('reports when private details were removed', async () => {
  const result = await consumeSseStream(
    streamOf('event: result\ndata: {"redacted_categories":["phone"]}\n\n'),
    () => {},
  );

  assert.equal(result.redacted, true);
});

test('ignores a malformed event instead of failing the reply', async () => {
  const result = await consumeSseStream(
    streamOf('event: token\ndata: {broken\n\nevent: token\ndata: {"text":"ok"}\n\n'),
    () => {},
  );

  assert.equal(result.text, 'ok');
});
