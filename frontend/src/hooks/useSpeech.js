import { useCallback, useEffect, useRef } from 'react';
import {
  browserLocale, canSpeak, loadVoices, plainTextForSpeech, voiceForLocale,
} from '../language.js';

export const useSpeech = (enabled, onUnavailable) => {
  // A reply can finish after mute was pressed, so the live setting is read from a ref.
  const enabledRef = useRef(enabled);
  const turnRef = useRef(0);

  useEffect(() => { enabledRef.current = enabled; }, [enabled]);

  const stop = useCallback(() => {
    turnRef.current += 1;
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  }, []);

  const speak = async (text, locale) => {
    if (!enabledRef.current || !('speechSynthesis' in window)) return;
    const speechText = plainTextForSpeech(text);
    if (!speechText) return;
    turnRef.current += 1;
    const turn = turnRef.current;
    const voices = await loadVoices(window.speechSynthesis);
    if (turn !== turnRef.current) return;
    const voice = voiceForLocale(voices, locale);
    if (!canSpeak(voice, locale)) {
      onUnavailable(locale);
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(speechText);
    utterance.lang = browserLocale(locale);
    utterance.voice = voice;
    utterance.rate = 1.0;
    window.speechSynthesis.speak(utterance);
  };

  return { speak, stop };
};
