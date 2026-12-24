const SESSION_STORAGE_KEY = 'prakalp-setu.session.v1';
const OPAQUE_ID = /^[A-Za-z0-9_-]{32,128}$/;

export const readSavedSession = (tabStorage, persistentStorage) => {
  for (const storage of [tabStorage, persistentStorage]) {
    try {
      const saved = JSON.parse(storage.getItem(SESSION_STORAGE_KEY) || 'null');
      if (saved && OPAQUE_ID.test(saved.conversationId)
        && ['session_only', 'persistent'].includes(saved.storageConsent)) return saved;
    } catch {
      // An unavailable or malformed storage record cannot authenticate a user.
    }
  }
  return null;
};

export const saveSessionReference = (session, preferences, tabStorage, persistentStorage) => {
  // Authentication stays in the HttpOnly resume cookie and React memory.
  // Browser storage contains no tokens, messages, or welfare profile attributes.
  const saved = JSON.stringify({
    conversationId: session.conversationId,
    storageConsent: session.storageConsent,
    dataExpiresAt: session.dataExpiresAt,
    locale: preferences.locale,
    audioEnabled: preferences.audioEnabled,
  });
  tabStorage.setItem(SESSION_STORAGE_KEY, saved);
  if (session.storageConsent === 'persistent') {
    persistentStorage.setItem(SESSION_STORAGE_KEY, saved);
  } else {
    persistentStorage.removeItem(SESSION_STORAGE_KEY);
  }
};

export const sessionNeedsRenewal = (session, now = Date.now()) => (
  Date.parse(session.expiresAt) <= now + 30_000
);

export const clearSavedSession = (tabStorage, persistentStorage) => {
  tabStorage.removeItem(SESSION_STORAGE_KEY);
  persistentStorage.removeItem(SESSION_STORAGE_KEY);
};

export const sessionFromResponse = (issued) => ({
  conversationId: issued.conversation_id,
  accessToken: issued.access_token,
  expiresAt: issued.expires_at,
  storageConsent: issued.storage_consent,
  dataExpiresAt: issued.data_expires_at,
});

export const requestSessionResume = async (apiBaseUrl, conversationId) => {
  const response = await fetch(`${apiBaseUrl}/sessions/${conversationId}/resume`, {
    method: 'POST',
    credentials: 'include',
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) {
    const error = new Error('The saved conversation could not be restored.');
    error.code = response.status === 401 || response.status === 403
      ? 'resume_unavailable' : 'resume_failed';
    if (response.status === 429) error.retryAfter = Number(response.headers.get('Retry-After')) || 0;
    throw error;
  }
  return sessionFromResponse(await response.json());
};

// Checklist ticks used to be sent as these chat messages; they are not part of the conversation.
const LEGACY_TICK = /^(Mark item \d+ complete|Reopen item \d+ as pending)$/;

export const messagesFromHistory = (
  turns,
  interruptedLabel = 'This reply was interrupted. You can retry it.',
) => turns.reduce((messages, turn) => {
  if (LEGACY_TICK.test(turn.user_message)) {
    // The tick's reply holds the newer checklist state, so keep that on the earlier card.
    const application = turn.status === 'completed' && turn.result?.application;
    const index = messages.findLastIndex((message) => message.application?.checklist);
    if (application?.checklist && index >= 0) messages[index] = { ...messages[index], application };
    return messages;
  }
  messages.push({
    id: turn.request_id, role: 'user', content: turn.user_message, requestId: turn.request_id,
  });
  const reply = { id: `${turn.request_id}:reply`, role: 'bot' };
  if (turn.status === 'completed' && turn.assistant_message) {
    messages.push({
      ...reply, content: turn.assistant_message,
      sources: turn.sources || [],
      eligibility: turn.result?.eligibility,
      application: turn.result?.application,
      beforeYouApply: turn.result?.before_you_apply,
      comparison: turn.result?.comparison,
      redacted: turn.user_message.includes('REDACTED]'),
    });
  } else {
    messages.push({
      ...reply, content: interruptedLabel,
      redacted: turn.user_message.includes('REDACTED]'),
      retryText: turn.user_message, requestId: turn.request_id, locale: turn.locale,
    });
  }
  return messages;
}, []);
