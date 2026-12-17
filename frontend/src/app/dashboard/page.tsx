"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, ArrowRight, BarChart3, BookOpen, CheckCircle2, ExternalLink, Film, KeyRound } from "lucide-react";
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
          <h1 className="text-2xl font-bold text-slate-100">Studio Dashboard</h1>
          <p className="text-xs text-slate-400 mt-1">
            Signed in as <span className="font-mono text-slate-200">{user?.email}</span>
          </p>
        </div>

        {/* Dynamic Onboarding / Status Banner */}
        {!cloudAiReady ? (
          <div className="border border-amber-800/70 bg-amber-950/30 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1.5">
              <div className="inline-flex items-center gap-2 text-xs font-mono text-amber-300">
                <AlertTriangle className="w-4 h-4" />
                BYOK SETUP REQUIRED
              </div>
              <p className="text-sm text-slate-200">
                Add your <strong>Gemini API Key</strong> and <strong>Deepgram API Key</strong> in the BYOK Vault to unlock Cloud Video Dubbing and PDF Narration.
              </p>
              <div className="flex flex-wrap items-center gap-4 pt-1 text-xs">
                <a
                  href="https://aistudio.google.com/apikey"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-amber-300 hover:text-amber-200 underline underline-offset-2"
                >
                  Get Gemini Key (Google AI Studio)
                  <ExternalLink className="w-3 h-3" />
                </a>
                <a
                  href="https://console.deepgram.com/"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-amber-300 hover:text-amber-200 underline underline-offset-2"
                >
                  Get Deepgram Key ($200 Free Credit)
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold shrink-0 transition"
            >
              Configure Keys
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        ) : (
          <div className="border border-emerald-800/70 bg-emerald-950/25 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5 text-xs text-emerald-200">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
              <span>
                <strong>Cloud AI Ready:</strong> Gemini &amp; Deepgram keys verified.{" "}
                {voiceCloningReady
                  ? "Optional Colab IndexTTS-2.5 GPU worker is also linked."
                  : "Optional Colab IndexTTS-2.5 GPU worker not linked yet."}
              </span>
            </div>
            <Link href="/settings" className="text-xs font-mono text-emerald-300 hover:text-emerald-200 underline underline-offset-2">
              Manage Vault
            </Link>
          </div>
        )}

        {/* Quick-Launch Cards */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <Link
            href="/studio/pdf"
            className="group border border-slate-800 hover:border-emerald-700/60 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
                <BookOpen className="w-4 h-4" />
                {cloudAiReady ? "SPLIT-SCREEN PDF NARRATION READER — READY" : "PDF NARRATION READER"}
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-emerald-400 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">Split-Screen PDF Narration</h2>
            <p className="text-xs text-slate-400">
              Render PDF pages with PDF.js alongside Gemini-cleaned spoken scripts and Page N+1 audio prefetching.
            </p>
          </Link>

          <Link
            href="/studio/dubbing"
            className="group border border-slate-800 hover:border-emerald-700/60 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-sky-400">
                <Film className="w-4 h-4" />
                AI VIDEO DUBBING
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-sky-400 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">Cloud Video Dubbing Studio</h2>
            <p className="text-xs text-slate-400">
              Deepgram nova-3 diarization, Gemini emotional adaptation, and Gemini Flash TTS / Deepgram Flux / IndexTTS-2.5 synthesis.
            </p>
          </Link>

          <Link
            href="/settings"
            className="group border border-slate-800 hover:border-slate-700 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-300">
                <KeyRound className="w-4 h-4" />
                API KEY VAULT
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-slate-200 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">BYOK Vault &amp; GPU Worker</h2>
            <p className="text-xs text-slate-400">
              Manage encrypted Gemini, Deepgram, and optional Colab IndexTTS-2.5 credentials.
            </p>
          </Link>

          <Link
            href="/usage"
            className="group border border-slate-800 hover:border-slate-700 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-300">
                <BarChart3 className="w-4 h-4" />
                USAGE ANALYTICS
              </span>
              <span className="text-xs font-mono text-emerald-400">{totalCalls} calls</span>
            </div>
            <h2 className="text-base font-semibold text-slate-100">Provider Usage &amp; Logs</h2>
            <p className="text-xs text-slate-400">
              Track your Deepgram, Gemini, and IndexTTS-2.5 synthesis calls and character/second totals.
            </p>
          </Link>
        </div>
      </div>
    </AppShell>
  );
}
