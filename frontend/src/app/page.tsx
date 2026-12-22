"use client";

import { useEffect } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, BookOpen, Cpu, Film, Lock, ShieldCheck, Sparkles, Volume2 } from "lucide-react";
import { useAuth } from "@/components/auth-provider";

export default function LandingPage() {
  const { user, loading } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!loading && user && !user.is_email_verified) {
      router.replace("/verify-otp");
    }
  }, [loading, user, router]);

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100 flex flex-col">
      {/* Top Navbar */}
      <header className="border-b border-slate-800/80 bg-[#111827]/70 backdrop-blur px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
          <span className="font-semibold tracking-tight text-sm text-slate-100">
            AI AUDIO &amp; VIDEO DUBBING STUDIO
          </span>
          <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-slate-300 border border-slate-700">
            BYOK SAAS
          </span>
        </div>

        <div className="flex items-center gap-3">
          {!loading && user ? (
            <Link
              href={user.is_email_verified ? "/dashboard" : "/verify-otp"}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition"
            >
              {user.is_email_verified ? "Open Dashboard" : "Complete OTP Verification"}
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          ) : (
            <>
              <Link
                href="/login"
                className="px-3 py-1.5 rounded-md border border-slate-700 hover:border-slate-600 text-xs font-medium text-slate-200 transition"
              >
                Sign In
              </Link>
              <Link
                href="/register"
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition"
              >
                Get Started Free
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </>
          )}
        </div>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-6 py-14 space-y-16">
        {/* Hero */}
        <section className="max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-950/60 border border-emerald-800/60 text-emerald-300 text-xs font-mono">
            <Sparkles className="w-3.5 h-3.5" />
            Zero-Setup Cloud Dubbing &amp; Split-Screen PDF Narration
          </div>
          <h1 className="text-4xl sm:text-5xl font-bold tracking-tight text-slate-50 leading-tight">
            Expressive AI video dubbing and PDF narration, powered by your own keys.
          </h1>
          <p className="text-base text-slate-400 leading-relaxed">
            Bring your own Gemini and Deepgram API keys for instant cloud dubbing and natural book narration—or connect an optional 2-cell Google Colab <code className="font-mono text-slate-200">IndexTTS-2.5</code> worker for zero-shot character voice cloning.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-2">
            {!loading && user ? (
              <Link
                href="/dashboard"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition"
              >
                Open Dashboard
                <ArrowRight className="w-4 h-4" />
              </Link>
            ) : (
              <>
                <Link
                  href="/register"
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition"
                >
                  Get Started Free
                  <ArrowRight className="w-4 h-4" />
                </Link>
                <Link
                  href="/login"
                  className="px-5 py-2.5 rounded-md border border-slate-700 bg-[#111827] hover:bg-slate-800 text-slate-200 text-sm font-medium transition"
                >
                  Sign In
                </Link>
              </>
            )}
          </div>
        </section>

        {/* 3 Access Tiers */}
        <section className="space-y-4">
          <h2 className="text-xs font-mono uppercase tracking-wider text-slate-400">Three-Tier Access Model</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2">
              <div className="text-xs font-mono text-slate-400">TIER 01 &bull; EXPLORE</div>
              <h3 className="text-base font-semibold text-slate-100">Unauthenticated Visitor</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Explore the studio architecture, supported emotional speech engines, and sample dubbing &amp; narration workflows.
              </p>
            </div>
            <div className="border border-emerald-800/60 rounded-xl bg-[#111827] p-5 space-y-2">
              <div className="text-xs font-mono text-emerald-400">TIER 02 &bull; CLOUD BYOK</div>
              <h3 className="text-base font-semibold text-slate-100">Gemini + Deepgram Keys</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Unlocks multi-speaker AI Video Dubbing and the Split-Screen PDF Narration Reader immediately with zero GPU setup.
              </p>
            </div>
            <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2">
              <div className="text-xs font-mono text-sky-400">TIER 03 &bull; ADVANCED GPU</div>
              <h3 className="text-base font-semibold text-slate-100">Optional Colab IndexTTS-2.5</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Connect your own 2-cell Colab HTTPS endpoint + bearer token to unlock zero-shot character voice cloning and emotion transfer.
              </p>
            </div>
          </div>
        </section>

        {/* Emotional Audio Engine Breakdown */}
        <section className="space-y-4">
          <h2 className="text-xs font-mono uppercase tracking-wider text-slate-400">Emotional Speech &amp; Transcription Engines</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2">
              <div className="flex items-center gap-2 text-emerald-400 text-xs font-mono">
                <Volume2 className="w-4 h-4" />
                DEFAULT TTS &bull; GEMINI 3.8 FLASH TTS
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                Turn-level acting styles in <code className="font-mono text-emerald-300">speech_metadata.style</code> plus inline angle-bracket vocal cues like <code className="font-mono text-emerald-300">&lt;short pause&gt;</code>, laughs, sighs, and gasps across 30 studio voices &amp; 2,000+ Extended Library voices.
              </p>
            </div>
            <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2">
              <div className="flex items-center gap-2 text-sky-400 text-xs font-mono">
                <Sparkles className="w-4 h-4" />
                SELECTABLE TTS &bull; DEEPGRAM FLUX TTS
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                Ultra-low-latency (~80ms TTFA) conversation-native speech controlled via a per-connection <code className="font-mono text-sky-300">expressivity</code> dial (-2 calm to +2 animated) and speed controls.
              </p>
            </div>
            <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2">
              <div className="flex items-center gap-2 text-slate-300 text-xs font-mono">
                <Film className="w-4 h-4" />
                STT &amp; DIARIZATION &bull; DEEPGRAM NOVA-3
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                Accurate multi-speaker transcription and diarization feeding into Gemini&apos;s glossary-consistent script adaptation.
              </p>
            </div>
            <div className="border border-slate-800 rounded-xl bg-[#111827] p-5 space-y-2">
              <div className="flex items-center gap-2 text-amber-300 text-xs font-mono">
                <Cpu className="w-4 h-4" />
                OPTIONAL GPU &bull; COLAB INDEXTTS-2.5
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                Zero-shot character voice cloning and emotion transfer from reference clips via your own SSRF-validated HTTPS worker.
              </p>
            </div>
          </div>
        </section>

        {/* Security Overview */}
        <section className="border border-slate-800 rounded-xl bg-[#111827]/70 p-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
              <Lock className="w-3.5 h-3.5" />
              SECURITY-FIRST BYOK VAULT
            </div>
            <h3 className="text-base font-semibold text-slate-100">
              AES-256-GCM at Rest &bull; Write-Only Masked UI &bull; SSRF Guarded
            </h3>
            <p className="text-xs text-slate-400 max-w-2xl">
              API keys are encrypted in Neon Postgres with a server-side <code className="font-mono text-slate-300">MASTER_ENCRYPTION_KEY</code>, never stored in browser storage, and decrypted strictly in memory per request. Custom Colab URLs are validated against private/loopback IP ranges.
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#0b0f17] border border-slate-800 text-xs font-mono text-slate-300">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              HTTP-only JWT
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#0b0f17] border border-slate-800 text-xs font-mono text-slate-300">
              <BookOpen className="w-4 h-4 text-sky-400" />
              Neon Postgres
            </span>
          </div>
        </section>
      </main>
    </div>
  );
}
