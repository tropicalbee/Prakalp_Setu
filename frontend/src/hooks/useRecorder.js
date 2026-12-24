import { useCallback, useEffect, useRef, useState } from 'react';

const MAX_RECORDING_MS = 60_000;

export const useRecorder = ({ onAudio, onError }) => {
  const [isRecording, setIsRecording] = useState(false);
  const recorderRef = useRef(null);
  const timerRef = useRef(null);
  const attemptRef = useRef(0);
  const startingRef = useRef(false);
  const onAudioRef = useRef(onAudio);

  // The handler is read when recording stops, so it sees the language selected then.
  useEffect(() => { onAudioRef.current = onAudio; });

  const stop = useCallback(() => {
    window.clearTimeout(timerRef.current);
    if (recorderRef.current?.state === 'recording') {
      recorderRef.current.stop();
      setIsRecording(false);
    }
  }, []);

  const discard = useCallback(() => {
    attemptRef.current += 1;
    window.clearTimeout(timerRef.current);
    const recorder = recorderRef.current;
    recorderRef.current = null;
    if (recorder) {
      recorder.ondataavailable = null;
      recorder.onstop = null;
      if (recorder.state !== 'inactive') recorder.stop();
      recorder.stream.getTracks().forEach(track => track.stop());
    }
    setIsRecording(false);
  }, []);

  useEffect(() => discard, [discard]);

  const start = async () => {
    if (startingRef.current) return;
    startingRef.current = true;
    const attempt = attemptRef.current;
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
        throw new Error('Recording is unavailable');
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      // Discarded or unmounted while the permission prompt was open.
      if (attempt !== attemptRef.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      const recorder = new MediaRecorder(stream);
      recorderRef.current = recorder;
      const chunks = [];

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunks.push(event.data);
      };

      recorder.onstop = () => {
        const audioType = recorder.mimeType || chunks[0]?.type || 'audio/webm';
        stream.getTracks().forEach(track => track.stop());
        onAudioRef.current(new Blob(chunks, { type: audioType }));
      };

      recorder.start();
      setIsRecording(true);
      timerRef.current = window.setTimeout(stop, MAX_RECORDING_MS);
    } catch {
      onError();
    } finally {
      startingRef.current = false;
    }
  };

  return { isRecording, start, stop, discard };
};
