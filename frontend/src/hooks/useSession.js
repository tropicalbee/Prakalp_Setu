import { useCallback, useEffect, useRef, useState } from 'react';
import { API_BASE_URL, loadConversation, requestAnonymousSession } from '../api.js';
import { retryUntilSuccess } from '../connection.js';
import { readSavedSession, requestSessionResume, sessionNeedsRenewal } from '../session.js';

const readSaved = () => readSavedSession(window.sessionStorage, window.localStorage);

const restore = async () => {
  const saved = readSaved();
  if (!saved) return { issuedSession: await requestAnonymousSession('session_only') };
  return { ...(await loadConversation(saved.conversationId)), saved };
};

// onRestored is captured on the first render, so it must only use state setters and refs.
export const useSession = (onRestored) => {
  const [session, setSession] = useState(null);
  const [sessionError, setSessionError] = useState(false);
  const [recoveryError, setRecoveryError] = useState('');
  const sessionRef = useRef(null);
  const connectionRef = useRef(null);
  const restorePromiseRef = useRef(null);
  const onRestoredRef = useRef(onRestored);

  const adoptSession = useCallback((nextSession) => {
    sessionRef.current = nextSession;
    setSession(nextSession);
    if (nextSession) {
      setSessionError(false);
      setRecoveryError('');
    }
  }, []);

  // Every new session, at start-up or after a swap, is retried until it exists.
  const connect = useCallback((task, onSuccess) => {
    connectionRef.current?.cancel();
    connectionRef.current = retryUntilSuccess(task, {
      onSuccess,
      onError: (error) => {
        if (error.code === 'resume_unavailable') {
          setRecoveryError('recoveryFailed');
          return false;
        }
        setSessionError(true);
        return true;
      },
    });
  }, []);

  const startSession = useCallback((storageConsent) => {
    connect(() => requestAnonymousSession(storageConsent), adoptSession);
  }, [connect, adoptSession]);

  useEffect(() => {
    // Kept in a ref so that a repeated mount cannot create a second session.
    connect(() => {
      restorePromiseRef.current ||= restore().catch((error) => {
        restorePromiseRef.current = null;
        throw error;
      });
      return restorePromiseRef.current;
    }, (restored) => {
      adoptSession(restored.issuedSession);
      onRestoredRef.current(restored);
    });
    const retryNow = () => connectionRef.current?.retryNow();
    window.addEventListener('online', retryNow);
    return () => {
      window.removeEventListener('online', retryNow);
      connectionRef.current?.cancel();
    };
  }, [connect, adoptSession]);

  const retrySavedSession = async (storageConsent) => {
    const saved = readSaved();
    if (!saved) {
      startSession(storageConsent);
      return;
    }
    try {
      const restored = { ...(await loadConversation(saved.conversationId)), saved };
      adoptSession(restored.issuedSession);
      onRestored(restored);
    } catch {
      setRecoveryError('recoveryStillFailed');
    }
  };

  const resume = async () => {
    try {
      const renewed = await requestSessionResume(API_BASE_URL, sessionRef.current.conversationId);
      adoptSession(renewed);
      return renewed;
    } catch (error) {
      if (error.code === 'resume_unavailable') {
        adoptSession(null);
        setRecoveryError('recoveryFailed');
      }
      throw error;
    }
  };

  const fetchWithSession = async (path, options = {}) => {
    const send = (credentials) => fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers: { ...options.headers, Authorization: `Bearer ${credentials.accessToken}` },
    });
    const current = sessionRef.current;
    const response = await send(sessionNeedsRenewal(current) ? await resume() : current);
    if (response.status !== 401) return response;
    return send(await resume());
  };

  return {
    session, sessionRef, sessionError, recoveryError,
    adoptSession, startSession, retrySavedSession, fetchWithSession,
  };
};
