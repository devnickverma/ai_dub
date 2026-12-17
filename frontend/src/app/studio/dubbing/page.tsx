"use client";

import React from "react";
import Link from "next/link";
import { ArrowRight, Film, Lock } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";

export default function DubbingStudioPage() {
  const { cloudAiReady, voiceCloningReady } = useAuth();

  return (
    <AppShell>
      <div className="max-w-5xl mx-auto space-y-6">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div>
            <h1 className="text-2xl font-bold text-slate-100">Cloud Video Dubbing Studio</h1>
            <p className="text-xs text-slate-400 mt-1">
              Deepgram nova-3 diarization + Gemini emotional script adaptation + Gemini Flash TTS / Flux TTS / Colab IndexTTS-2.5.
            </p>
          </div>
          <span className="px-2.5 py-1 rounded text-[11px] font-mono bg-slate-800 text-slate-300 border border-slate-700">
            PHASE 5 WORKSPACE
          </span>
        </div>

        {!cloudAiReady ? (
          <div className="border border-amber-800/70 bg-amber-950/30 rounded-xl p-6 flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-3">
              <Lock className="w-5 h-5 text-amber-400 shrink-0" />
              <div className="text-xs text-slate-200">
                <strong>Locked:</strong> Save your Gemini and Deepgram API keys in the BYOK Vault to unlock Video Dubbing.
              </div>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition"
            >
              Go to BYOK Vault
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        ) : (
          <div className="border border-slate-800 bg-[#111827] rounded-xl p-6 space-y-4">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-sky-400">
                <Film className="w-4 h-4" />
                CLOUD DUBBING PIPELINE READY
              </span>
              <span className="text-[11px] font-mono text-slate-400">
                Zero-Shot Cloning: {voiceCloningReady ? "Enabled (Colab Worker)" : "Cloud TTS Only"}
              </span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">
              Phase 5 will connect video clip upload, multi-speaker Script Inspector, emotional TTS routing, and FFmpeg sidechain audio/video muxing here.
            </p>
          </div>
        )}
      </div>
    </AppShell>
  );
}
