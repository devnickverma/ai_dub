"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, ArrowRight, BarChart3, BookOpen, CheckCircle2, Film, FolderOpen, KeyRound } from "lucide-react";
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

        {!cloudAiReady ? (
          <div className="border border-amber-800/70 bg-amber-950/30 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="inline-flex items-center gap-2 text-xs font-mono text-amber-300">
                <AlertTriangle className="w-4 h-4" />
                SETUP REQUIRED
              </div>
              <p className="text-sm text-slate-200">
                Add your API keys in Settings to unlock Video Dubbing and PDF Narration.
              </p>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold shrink-0 transition"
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
                <strong>Studio Ready:</strong> Your API keys are configured.{" "}
                {voiceCloningReady ? "Cloud GPU connection is also linked." : "Optional Cloud GPU connection is available in Settings."}
              </span>
            </div>
            <Link href="/settings" className="text-xs font-mono text-emerald-300 hover:text-emerald-200 underline underline-offset-2">
              Manage Keys
            </Link>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <Link
            href="/studio/pdf"
            className="group border border-slate-800 hover:border-emerald-700/60 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
                <BookOpen className="w-4 h-4" />
                PDF NARRATION
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-emerald-400 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">PDF Narration Studio</h2>
            <p className="text-xs text-slate-400">
              Upload any PDF, narrate every page with natural voices, edit any page by prompt, and export MP4.
            </p>
          </Link>

          <Link
            href="/studio/video"
            className="group border border-slate-800 hover:border-sky-700/60 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-sky-400">
                <Film className="w-4 h-4" />
                VIDEO DUBBING
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-sky-400 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">Video Dubbing Studio</h2>
            <p className="text-xs text-slate-400">
              Multi-speaker dubbing powered by Deepgram or Google Colab GPU.
            </p>
          </Link>

          <Link
            href="/library"
            className="group border border-slate-800 hover:border-emerald-700/60 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
                <FolderOpen className="w-4 h-4" />
                LIBRARY &amp; QUEUE
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-emerald-400 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">Project Library &amp; Active Jobs</h2>
            <p className="text-xs text-slate-400">
              Monitor active generations, live ETAs, queued items, and download or edit completed media.
            </p>
          </Link>

          <Link
            href="/settings"
            className="group border border-slate-800 hover:border-slate-700 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-300">
                <KeyRound className="w-4 h-4" />
                SETTINGS
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-slate-200 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">API Keys &amp; Cloud GPU</h2>
            <p className="text-xs text-slate-400">
              Manage your encrypted API keys and optional Google Colab GPU connection.
            </p>
          </Link>

          <Link
            href="/usage"
            className="group border border-slate-800 hover:border-slate-700 bg-[#111827] rounded-xl p-5 space-y-2 transition"
          >
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-300">
                <BarChart3 className="w-4 h-4" />
                USAGE
              </span>
              <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-slate-200 transition" />
            </div>
            <h2 className="text-base font-semibold text-slate-100">{totalCalls} Recorded Jobs &amp; Calls</h2>
            <p className="text-xs text-slate-400">
              Track your account activity and processing history.
            </p>
          </Link>
        </div>
      </div>
    </AppShell>
  );
}
