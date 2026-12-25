"use client";

import Link from "next/link";
import { ArrowRight, BookOpen, Cpu, Film, Lock, ShieldCheck, Sparkles, Volume2 } from "lucide-react";
import { useAuth } from "@/components/auth-provider";

export default function LandingPage() {
  const { user, loading } = useAuth();

  return (
    <div className="min-h-screen text-slate-100 flex flex-col">
      <header className="border-b border-slate-800/80 bg-[#111827]/70 backdrop-blur px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
          <span className="font-semibold tracking-tight text-sm text-slate-100">
            AI AUDIO &amp; VIDEO DUBBING STUDIO
          </span>
        </div>

        <div className="flex items-center gap-3">
          {!loading && user ? (
            <Link
              href="/dashboard"
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition"
            >
              Open Dashboard
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          ) : (
            <>
              <Link
                href="/login"
                className="px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs font-medium text-slate-200 transition"
              >
                Sign In
              </Link>
              <Link
                href="/register"
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition"
              >
                Get Started Free
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </>
          )}
        </div>
      </header>

      <main className="flex-1 max-w-5xl w-full mx-auto px-6 py-16 space-y-16">
        <section className="max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-950/60 border border-emerald-800/60 text-emerald-300 text-xs font-mono">
            <Sparkles className="w-3.5 h-3.5" />
            Studio-Grade Video Dubbing &amp; Document Narration
          </div>
          <h1 className="text-4xl sm:text-5xl font-bold tracking-tight text-slate-50 leading-tight">
            Expressive AI video dubbing and PDF narration in one workspace.
          </h1>
          <p className="text-base text-slate-400 leading-relaxed">
            Upload videos or documents, generate natural multi-speaker dubs and narrated audiobooks, edit any line or page, and export ready-to-watch MP4s.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-2">
            {!loading && user ? (
              <Link
                href="/dashboard"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition"
              >
                Open Dashboard
                <ArrowRight className="w-4 h-4" />
              </Link>
            ) : (
              <>
                <Link
                  href="/register"
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition"
                >
                  Get Started Free
                  <ArrowRight className="w-4 h-4" />
                </Link>
                <Link
                  href="/login"
                  className="px-5 py-2.5 rounded-lg border border-slate-700 bg-[#111827] hover:bg-slate-800 text-slate-200 text-sm font-medium transition"
                >
                  Sign In
                </Link>
              </>
            )}
          </div>
        </section>

        <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2 shadow-sm">
            <div className="flex items-center gap-2 text-emerald-400 text-xs font-mono">
              <Film className="w-4 h-4" />
              VIDEO DUBBING
            </div>
            <h3 className="text-base font-semibold text-slate-100">Multi-Speaker Sync</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Automatic speaker separation, distinct voice casting, background audio preservation, and line-by-line editing.
            </p>
          </div>
          <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2 shadow-sm">
            <div className="flex items-center gap-2 text-sky-400 text-xs font-mono">
              <BookOpen className="w-4 h-4" />
              PDF NARRATION
            </div>
            <h3 className="text-base font-semibold text-slate-100">Every Page Narrated</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Narrates reports, textbooks, comics, and notes page-by-page with custom detail levels and prompt-driven edits.
            </p>
          </div>
          <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2 shadow-sm">
            <div className="flex items-center gap-2 text-amber-300 text-xs font-mono">
              <Cpu className="w-4 h-4" />
              FLEXIBLE EXECUTION
            </div>
            <h3 className="text-base font-semibold text-slate-100">Deepgram &amp; Colab GPU</h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Choose fast Deepgram neural voices or an optional Google Colab GPU notebook for multilingual voice cloning.
            </p>
          </div>
        </section>

        <section className="border border-slate-800 rounded-xl bg-[#111827]/70 p-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
              <Lock className="w-3.5 h-3.5" />
              PRIVATE WORKSPACE
            </div>
            <h3 className="text-base font-semibold text-slate-100">
              Your API keys &amp; projects stay encrypted and isolated
            </h3>
            <p className="text-xs text-slate-400 max-w-2xl">
              Manage your own API keys in Settings, track background jobs with live progress and ETAs, and share finished projects with teammates.
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0b0f17] border border-slate-800 text-xs font-mono text-slate-300">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              Encrypted Keys
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0b0f17] border border-slate-800 text-xs font-mono text-slate-300">
              <Volume2 className="w-4 h-4 text-sky-400" />
              Studio Audio
            </span>
          </div>
        </section>
      </main>
    </div>
  );
}
