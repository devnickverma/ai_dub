"use client";

import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { usePathname } from "next/navigation";

export interface VoicePreviewOptions {
  speed?: number;
  expressivity?: number;
  text?: string;
  samplePath?: string;
  playbackKey?: string;
}

interface VoicePreviewContextValue {
  playingVoiceId: string | null;
  loadingVoiceId: string | null;
  errorMessage: string | null;
  toggleVoice: (voiceId: string, options?: VoicePreviewOptions) => Promise<void>;
  stop: () => void;
  clearError: () => void;
}

const VoicePreviewContext = createContext<VoicePreviewContextValue>({
  playingVoiceId: null,
  loadingVoiceId: null,
  errorMessage: null,
  toggleVoice: async () => {},
  stop: () => {},
  clearError: () => {},
});

export function VoicePreviewProvider({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [playingVoiceId, setPlayingVoiceId] = useState<string | null>(null);
  const [loadingVoiceId, setLoadingVoiceId] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const requestSeqRef = useRef<number>(0);

  const cleanupAudio = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      audioRef.current.pause();
      audioRef.current.src = "";
      audioRef.current = null;
    }
  }, []);

  const stop = useCallback(() => {
    requestSeqRef.current += 1;
    cleanupAudio();
    setPlayingVoiceId(null);
    setLoadingVoiceId(null);
  }, [cleanupAudio]);

  const clearError = useCallback(() => {
    setErrorMessage(null);
  }, []);

  // Stop playback cleanly on route navigation or unmount
  useEffect(() => {
    stop();
  }, [pathname, stop]);

  useEffect(() => {
    return () => {
      cleanupAudio();
    };
  }, [cleanupAudio]);

  const toggleVoice = useCallback(
    async (voiceId: string, options?: VoicePreviewOptions) => {
      const activeKey = options?.playbackKey || options?.samplePath || voiceId;
      if (playingVoiceId === activeKey || loadingVoiceId === activeKey) {
        stop();
        return;
      }

      stop();
      const seq = requestSeqRef.current;
      setErrorMessage(null);
      setLoadingVoiceId(activeKey);

      try {
        const srcUrl = options?.samplePath || `/voice-samples/${encodeURIComponent(voiceId)}.mp3`;
        const audio = new Audio(srcUrl);
        if (options?.speed !== undefined && Number.isFinite(options.speed)) {
          audio.playbackRate = Math.max(0.5, Math.min(1.5, options.speed));
        }
        audioRef.current = audio;

        audio.onended = () => {
          if (seq === requestSeqRef.current) {
            cleanupAudio();
            setPlayingVoiceId(null);
            setLoadingVoiceId(null);
          }
        };
        audio.onerror = () => {
          if (seq === requestSeqRef.current) {
            cleanupAudio();
            setPlayingVoiceId(null);
            setLoadingVoiceId(null);
            setErrorMessage("Voice sample could not be loaded.");
          }
        };

        await audio.play();
        if (seq !== requestSeqRef.current) {
          audio.pause();
          return;
        }
        setLoadingVoiceId(null);
        setPlayingVoiceId(activeKey);
      } catch {
        if (seq !== requestSeqRef.current) return;
        cleanupAudio();
        setPlayingVoiceId(null);
        setLoadingVoiceId(null);
        setErrorMessage("Voice sample could not be loaded.");
      }
    },
    [cleanupAudio, loadingVoiceId, playingVoiceId, stop]
  );

  return (
    <VoicePreviewContext.Provider
      value={{
        playingVoiceId,
        loadingVoiceId,
        errorMessage,
        toggleVoice,
        stop,
        clearError,
      }}
    >
      {children}
    </VoicePreviewContext.Provider>
  );
}

export function useVoicePreview() {
  return useContext(VoicePreviewContext);
}
