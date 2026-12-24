import { useRef, useState } from 'react';

export const useTranscription = ({
  locale, t, fetchWithSession, setNotice, setCooldown, onTranscript, defaultCooldown,
}) => {
  const [isTranscribing, setIsTranscribing] = useState(false);
  const transcriptionAbortControllerRef = useRef(null);
  const cancelTranscription = () => transcriptionAbortControllerRef.current?.abort();

  const transcribe = async (audioBlob) => {
    setIsTranscribing(true);
    setNotice('');
    const controller = new AbortController();
    transcriptionAbortControllerRef.current = controller;

    try {
      const formData = new FormData();
      const audioType = audioBlob.type.split(';')[0];
      const extensionByType = {
        'audio/mp4': 'm4a',
        'audio/ogg': 'ogg',
        'audio/webm': 'webm',
      };
      const extension = extensionByType[audioType] || 'webm';
      formData.append('file', audioBlob, `user_voice.${extension}`);
      formData.append('language_code', locale);

      const sttResponse = await fetchWithSession('/transcribe', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      if (sttResponse.status === 429) {
        setCooldown(Number(sttResponse.headers.get('Retry-After')) || defaultCooldown);
        setNotice(t.tooFast);
        return;
      }

      if (!sttResponse.ok) throw new Error('Transcription failed');
      const sttData = await sttResponse.json();
      const transcript = String(sttData.transcript || '').trim();
      if (!transcript) throw new Error('Empty transcript');

      // The citizen reviews the words first, since a mistake could change an eligibility answer.
      onTranscript(prev => (prev ? `${prev} ${transcript}` : transcript));
    } catch (error) {
      setNotice(error.name === 'AbortError' ? t.transcriptionCancelled : t.transcriptionFailed);
    } finally {
      setIsTranscribing(false);
      if (transcriptionAbortControllerRef.current === controller) {
        transcriptionAbortControllerRef.current = null;
      }
    }
  };

  return { isTranscribing, transcribe, cancelTranscription };
};
