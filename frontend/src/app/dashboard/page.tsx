"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, ArrowRight, BarChart3, BookOpen, CheckCircle2, Film, FolderOpen, KeyRound, Mic, Sparkles, Volume2 } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { api, UsageSummaryOut } from "@/lib/api";

export default function DashboardPage() {
  const { user, cloudAiReady, voiceCloningReady } = useAuth();
  const [usage, setUsage] = useState<UsageSummaryOut | null>(null);

  useEffect(() => {
    api.getUsage().then(setUsage).catch(() => setUsage(null));
  }, []);

  const totalCalls = usage?.totals_by_provider.reduce((acc, p) => acc + p.total_calls, 0) ?? 0;

  return (
    <AppShell>
      <div className="max-w-5xl mx-auto space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-[var(--text-primary)] tracking-tight">Studio Dashboard</h1>
          <p className="text-xs text-[var(--text-muted)] mt-1">
            Signed in as <span className="font-mono text-[var(--text-primary)]">{user?.email}</span>
          </p>
        </div>

        {!cloudAiReady ? (
          <div className="border border-amber-500/30 bg-amber-500/10 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="inline-flex items-center gap-2 text-xs font-mono text-amber-400">
                <AlertTriangle className="w-4 h-4" />
                SETUP REQUIRED
              </div>
              <p className="text-sm text-[var(--text-primary)]">
                Add your API keys in Settings to unlock Video Dubbing and PDF Narration.
              </p>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-white text-xs font-semibold shrink-0 transition"
            >
              Configure Keys
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        ) : (
          <div className="border pill-ready rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5 text-xs">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>
                <strong>Studio Ready:</strong> Your API keys are configured.{" "}
                {voiceCloningReady
                  ? "Cloud GPU connection is also linked."
                  : "Optional Cloud GPU connection is available in Settings."}
              </span>
            </div>
            <Link href="/settings" className="text-xs font-mono underline underline-offset-4 hover:opacity-80">
              Manage Keys
            </Link>
          </div>
        )}

        {/* Primary Studios Row (2 equal hero cards) */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <Link
            href="/studio/pdf"
            className="group glass-card hover:border-violet-500/50 rounded-2xl p-6 space-y-3 transition"
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <span className="w-9 h-9 rounded-xl pill-pdf border flex items-center justify-center">
                  <BookOpen className="w-4 h-4" />
                </span>
                <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                  Document Narration
                </span>
              </div>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] group-hover:translate-x-0.5 transition" />
            </div>
            <h2 className="text-lg font-semibold text-[var(--text-primary)]">PDF Narration Studio</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Upload any PDF, narrate every page with Deepgram Aura-2 voices, edit any page by prompt, and export MP4.
            </p>
          </Link>

          <Link
            href="/studio/video"
            className="group glass-card hover:border-cyan-500/50 rounded-2xl p-6 space-y-3 transition"
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <span className="w-9 h-9 rounded-xl pill-video border flex items-center justify-center">
                  <Film className="w-4 h-4" />
                </span>
                <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                  Video Dubbing
                </span>
              </div>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] group-hover:translate-x-0.5 transition" />
            </div>
            <h2 className="text-lg font-semibold text-[var(--text-primary)]">Video Dubbing Studio</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Multi-speaker diarization, zero-shot Colab GPU voice cloning, hardcoded ASS subtitles, and Nova-3 transcription.
            </p>
          </Link>
        </div>

        {/* Utility Row (4 equal-width cards) */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          <Link
            href="/studio/tts"
            className="group border border-[var(--border-hairline)] hover:border-fuchsia-500/40 glass-card rounded-xl p-5 space-y-2.5 transition"
          >
            <div className="flex items-center justify-between">
              <span className="w-8 h-8 rounded-lg pill-tts border flex items-center justify-center">
                <Volume2 className="w-4 h-4" />
              </span>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition" />
            </div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">Text to Speech</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Synthesize MP3 or WAV speech with 12 Deepgram Aura-2 studio voices.
            </p>
          </Link>

          <Link
            href="/studio/stt"
            className="group border border-[var(--border-hairline)] hover:border-emerald-500/40 glass-card rounded-xl p-5 space-y-2.5 transition"
          >
            <div className="flex items-center justify-between">
              <span className="w-8 h-8 rounded-lg pill-stt border flex items-center justify-center">
                <Mic className="w-4 h-4" />
              </span>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition" />
            </div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">Speech to Text</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Nova-3 diarized transcription with timestamped .txt, .srt, .vtt, and .json.
            </p>
          </Link>

          <Link
            href="/studio/voices"
            className="group border border-[var(--border-hairline)] hover:border-amber-500/40 glass-card rounded-xl p-5 space-y-2.5 transition"
          >
            <div className="flex items-center justify-between">
              <span className="w-8 h-8 rounded-lg pill-voices border flex items-center justify-center">
                <Sparkles className="w-4 h-4" />
              </span>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition" />
            </div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">Voice Demos Lab</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Audition Expressive Actors (-2 to +2) and Aura-2 studio voice presets.
            </p>
          </Link>

          <Link
            href="/library"
            className="group border border-[var(--border-hairline)] hover:border-[var(--border-hover)] bg-[var(--surface)] rounded-xl p-5 space-y-2.5 transition"
          >
            <div className="flex items-center justify-between">
              <span className="w-8 h-8 rounded-lg pill-active border flex items-center justify-center">
                <FolderOpen className="w-4 h-4" />
              </span>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition" />
            </div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">Project Library &amp; Active Queue</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Monitor live jobs, click ready cards to preview, or rename, download, and edit outputs.
            </p>
          </Link>

          <Link
            href="/settings"
            className="group border border-[var(--border-hairline)] hover:border-[var(--border-hover)] bg-[var(--surface)] rounded-xl p-5 space-y-2.5 transition"
          >
            <div className="flex items-center justify-between">
              <span className="w-8 h-8 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-primary)] flex items-center justify-center">
                <KeyRound className="w-4 h-4" />
              </span>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition" />
            </div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">API Keys &amp; Cloud GPU</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Manage your encrypted BYOK keys and optional Google Colab IndexTTS-2.5 worker.
            </p>
          </Link>

          <Link
            href="/usage"
            className="group border border-[var(--border-hairline)] hover:border-[var(--border-hover)] bg-[var(--surface)] rounded-xl p-5 space-y-2.5 transition"
          >
            <div className="flex items-center justify-between">
              <span className="w-8 h-8 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-primary)] flex items-center justify-center">
                <BarChart3 className="w-4 h-4" />
              </span>
              <ArrowRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition" />
            </div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">Usage &amp; History ({totalCalls})</h2>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Inspect recorded synthesis calls, latency, and processing history by provider.
            </p>
          </Link>
        </div>
      </div>
    </AppShell>
  );
}
