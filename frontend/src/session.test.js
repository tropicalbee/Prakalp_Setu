import test from 'node:test';
import assert from 'node:assert/strict';
import { messagesFromHistory, readSavedSession, saveSessionReference } from './session.js';

const storage = () => {
  const values = new Map();
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: (key) => values.delete(key),
    values,
  };
};

test('refresh references contain no credentials, transcripts, or profile facts', () => {
  const tab = storage();
  const persistent = storage();
  saveSessionReference({
    conversationId: 'c'.repeat(43), storageConsent: 'session_only',
    accessToken: 'private-access-token', dataExpiresAt: '2030-01-01T00:00:00Z',
  }, { locale: 'bn-IN', audioEnabled: false }, tab, persistent);

  const restored = readSavedSession(tab, persistent);
  assert.equal(restored.conversationId, 'c'.repeat(43));
  assert.equal(restored.locale, 'bn-IN');
  assert.equal(restored.audioEnabled, false);
  assert.equal(restored.accessToken, undefined);
  assert.equal(persistent.values.size, 0);
  assert.equal(JSON.stringify([...tab.values.values()]).includes('private-access-token'), false);
});

test('only consented persistent conversations survive a closed tab', () => {
  const tab = storage();
  const persistent = storage();
  saveSessionReference({
    conversationId: 'p'.repeat(43), storageConsent: 'persistent',
  }, { locale: 'en-IN', audioEnabled: true }, tab, persistent);

  assert.equal(readSavedSession(storage(), persistent).conversationId, 'p'.repeat(43));
  saveSessionReference({
    conversationId: 'n'.repeat(43), storageConsent: 'session_only',
  }, { locale: 'en-IN', audioEnabled: true }, tab, persistent);
  assert.equal(readSavedSession(storage(), persistent), null);
});

test('restored history preserves sources and original retry IDs', () => {
  const result = messagesFromHistory([
    {
      request_id: 'complete', status: 'completed', user_message: 'West Bengal',
      assistant_message: 'What help do you need?', sources: [{ scheme_id: 'one' }],
      result: { eligibility: { level: 'unknown' } },
    },
    { request_id: 'interrupted', status: 'failed', user_message: 'Education' },
  ]);
  assert.equal(result.length, 4);
  assert.equal(result[1].eligibility.level, 'unknown');
  assert.equal(result[1].sources[0].scheme_id, 'one');
  assert.equal(result[3].requestId, 'interrupted');
  assert.equal(result[3].retryText, 'Education');
});
