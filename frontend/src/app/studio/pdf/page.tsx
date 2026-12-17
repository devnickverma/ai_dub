"use client";

import React from "react";
import Link from "next/link";
import { ArrowRight, BookOpen, Lock } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";

export default function PdfStudioPage() {
  const { cloudAiReady } = useAuth();

  return (
    <AppShell>
      <div className="max-w-5xl mx-auto space-y-6">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div>
            <h1 className="text-2xl font-bold text-slate-100">Split-Screen PDF Narration Reader</h1>
            <p className="text-xs text-slate-400 mt-1">
              PDF.js client-side page rendering + lazy PyMuPDF extraction + Gemini script cleanup + Page N+1 prefetch.
            </p>
          </div>
          <span className="px-2.5 py-1 rounded text-[11px] font-mono bg-slate-800 text-slate-300 border border-slate-700">
            PHASE 4 WORKSPACE
          </span>
        </div>

        {!cloudAiReady ? (
          <div className="border border-amber-800/70 bg-amber-950/30 rounded-xl p-6 flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-3">
              <Lock className="w-5 h-5 text-amber-400 shrink-0" />
              <div className="text-xs text-slate-200">
                <strong>Locked:</strong> Save your Gemini and Deepgram API keys in the BYOK Vault to unlock PDF Narration.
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
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="border border-slate-800 bg-[#111827] rounded-xl p-6 min-h-[320px] flex flex-col justify-between">
              <div className="text-xs font-mono text-slate-400">LEFT PANE &bull; PDF.JS VIEWER</div>
              <div className="flex flex-col items-center justify-center text-center space-y-2 py-12">
                <BookOpen className="w-8 h-8 text-emerald-400" />
                <p className="text-sm font-medium text-slate-200">PDF Upload &amp; Page Canvas Ready</p>
                <p className="text-xs text-slate-400 max-w-xs">
                  Phase 4 will wire PDF upload to Neon Object Storage and crisp client-side page rendering here.
                </p>
              </div>
              <div className="text-[11px] font-mono text-slate-500">Prev / Next / Jump to page</div>
            </div>

            <div className="border border-slate-800 bg-[#111827] rounded-xl p-6 min-h-[320px] flex flex-col justify-between">
              <div className="text-xs font-mono text-emerald-400">RIGHT PANE &bull; NARRATION CONSOLE</div>
              <div className="space-y-3 py-8 text-xs text-slate-300">
                <div className="p-3 rounded-lg border border-slate-800 bg-[#0b0f17]">
                  Gemini-cleaned narration script with inline <code className="font-mono text-emerald-300">&lt;short pause&gt;</code> &amp; vocal cues.
                </div>
                <div className="p-3 rounded-lg border border-slate-800 bg-[#0b0f17] text-slate-400">
                  Engine Picker: Gemini 3.8 Flash TTS (Default) / Deepgram Flux TTS &bull; Speed 0.8x–1.5x &bull; Auto-advance + Page N+1 Prefetch.
                </div>
              </div>
              <div className="text-[11px] font-mono text-slate-500">Audio cached per page in Neon Object Storage</div>
            </div>
          </div>
        )}
      </div>
    </AppShell>
  );
}
