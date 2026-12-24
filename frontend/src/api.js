import { requestSessionResume, sessionFromResponse } from './session.js';

// Using the page's own host keeps the resume cookie same-site on localhost and 127.0.0.1.
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL
  || `${window.location.protocol}//${window.location.hostname}:8000`;

export const requestAnonymousSession = async (storageConsent) => {
  const requestBody = { storage_consent: storageConsent };
  if (storageConsent === 'persistent') requestBody.retention_days = 30;
  const response = await fetch(`${API_BASE_URL}/sessions/anonymous`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(requestBody),
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) {
    const error = new Error('Session creation failed');
    if (response.status === 429) error.retryAfter = Number(response.headers.get('Retry-After')) || 0;
    throw error;
  }
  return sessionFromResponse(await response.json());
};

export const loadConversation = async (conversationId) => {
  const issuedSession = await requestSessionResume(API_BASE_URL, conversationId);
  const response = await fetch(`${API_BASE_URL}/conversations/${conversationId}`, {
    headers: { Authorization: `Bearer ${issuedSession.accessToken}` },
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) throw new Error('Conversation history could not be loaded.');
  const history = await response.json();
  return { issuedSession, turns: history.turns };
};
