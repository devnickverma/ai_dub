"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, ChevronDown, Loader2, Play, Square } from "lucide-react";
import { useAuth } from "@/components/auth-provider";
import { useVoicePreview } from "@/components/voice-preview-provider";

type VoiceFilter = "all" | "female" | "male";

interface VoiceCard {
  id: string;
  name: string;
  gender: "male" | "female";
  accent: string;
  role: string;
}

const VOICE_ROSTER: VoiceCard[] = [
  { id: "aura-2-thalia-en", name: "Thalia", gender: "female", accent: "American", role: "Clear, Warm Narrator" },
  { id: "aura-2-luna-en", name: "Luna", gender: "female", accent: "American", role: "Soft, Natural" },
  { id: "aura-2-asteria-en", name: "Asteria", gender: "female", accent: "American", role: "Crisp, Expressive" },
  { id: "aura-2-athena-en", name: "Athena", gender: "female", accent: "British", role: "Polished, Editorial" },
  { id: "aura-2-hera-en", name: "Hera", gender: "female", accent: "American", role: "Smooth, Documentary" },
  { id: "aura-2-andromeda-en", name: "Andromeda", gender: "female", accent: "American", role: "Bright, Conversational" },
  { id: "aura-2-apollo-en", name: "Apollo", gender: "male", accent: "American", role: "Natural, All-Rounder" },
  { id: "aura-2-orion-en", name: "Orion", gender: "male", accent: "American", role: "Calm, Authoritative" },
  { id: "aura-2-arcas-en", name: "Arcas", gender: "male", accent: "American", role: "Warm, Conversational" },
  { id: "aura-2-aries-en", name: "Aries", gender: "male", accent: "American", role: "Warm, Energetic" },
  { id: "aura-2-zeus-en", name: "Zeus", gender: "male", accent: "American", role: "Deep, Dramatic" },
  { id: "aura-2-odysseus-en", name: "Odysseus", gender: "male", accent: "American", role: "Calm, Storytelling" },
];

const FAQ_ITEMS = [
  {
    q: "How does Bring Your Own Key (BYOK) work?",
    a: "You save your own Gemini and Deepgram API keys inside Settings. Keys are encrypted at rest with AES-256-GCM on the backend and never stored in browser storage.",
  },
  {
    q: "Do I need a GPU or Google Colab to use the studio?",
    a: "No. Deepgram voices and Gemini scripting work out of the box with zero GPU setup. You can optionally connect a Google Colab IndexTTS-2.5 notebook for multilingual voice cloning.",
  },
  {
    q: "Can I edit a single page or dubbed line without regenerating everything?",
    a: "Yes. Both PDF Narration and Video Dubbing include dedicated Edit views where you can revise any page script or speaker line and rebuild the final MP4.",
  },
  {
    q: "Are subtitles burned into the exported video?",
    a: "Yes. You can toggle hardcoded ASS subtitles when generating PDF narrations or video dubs so captions render reliably in every media player.",
  },
];

export function VoiceRosterAndFaq() {
  const { user, loading } = useAuth();
  const { playingVoiceId, loadingVoiceId, errorMessage, toggleVoice } = useVoicePreview();
  const [voiceFilter, setVoiceFilter] = useState<VoiceFilter>("all");
  const [openFaq, setOpenFaq] = useState<number | null>(0);

  const visibleVoices = useMemo(() => {
    if (voiceFilter === "all") return VOICE_ROSTER;
    return VOICE_ROSTER.filter((v) => v.gender === voiceFilter);
  }, [voiceFilter]);

  return (
    <>
      <section id="voices" className="max-w-6xl mx-auto px-6 py-16 space-y-8 border-b border-[var(--border-hairline)]">
        <div className="flex items-end justify-between gap-4 flex-wrap">
          <div className="max-w-2xl space-y-2">
            <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--text-primary)]">
              Curated male &amp; female voice roster
            </h2>
            <p className="text-sm text-[var(--text-muted)]">
              Filter by voice type to inspect available Deepgram Aura-2 / Flux presets used across narration and multi-speaker dubbing.
            </p>
          </div>

          <div className="inline-flex items-center rounded-lg border border-[var(--border-hairline)] bg-[var(--surface)] p-1">
            {(
              [
                { id: "all", label: "All (12)" },
                { id: "female", label: "Female (6)" },
                { id: "male", label: "Male (6)" },
              ] as { id: VoiceFilter; label: string }[]
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setVoiceFilter(tab.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition ${
                  voiceFilter === tab.id
                    ? "bg-[var(--action-bg)] text-[var(--action-fg)]"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {visibleVoices.map((voice) => {
            const isPlaying = playingVoiceId === voice.id;
            const isLoading = loadingVoiceId === voice.id;
            return (
              <div
                key={voice.id}
                className={`rounded-xl border bg-[var(--surface)] p-4 space-y-2.5 transition ${
                  isPlaying ? "border-[var(--accent)]" : "border-[var(--border-hairline)]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="text-sm font-semibold text-[var(--text-primary)] truncate">{voice.name}</span>
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono border border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-muted)] capitalize">
                      {voice.gender}
                    </span>
                  </div>
                  <button
                    type="button"
                    aria-label={isPlaying ? `Stop ${voice.name}` : `Audition ${voice.name}`}
                    onClick={() => toggleVoice(voice.id)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-medium transition shrink-0 ${
                      isPlaying
                        ? "bg-[var(--accent)] text-white border-transparent"
                        : "border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-primary)] hover:border-[var(--border-hover)]"
                    }`}
                  >
                    {isLoading ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : isPlaying ? (
                      <Square className="w-3 h-3 fill-current" />
                    ) : (
                      <Play className="w-3 h-3 fill-current" />
                    )}
                    <span>{isLoading ? "Loading" : isPlaying ? "Stop" : "Speak"}</span>
                  </button>
                </div>
                <div className="text-xs text-[var(--text-muted)]">
                  {voice.accent} &bull; {voice.role}
                </div>
                <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-[var(--text-muted)] pt-1.5 border-t border-[var(--border-hairline)]">
                  <span>{voice.id}</span>
                  {isPlaying && (
                    <span className="inline-flex items-end gap-0.5 h-3" aria-hidden="true">
                      <span className="wave-bar w-0.5 h-full rounded-full bg-[var(--accent)]" />
                      <span className="wave-bar w-0.5 h-2/3 rounded-full bg-[var(--accent)]" style={{ animationDelay: "150ms" }} />
                      <span className="wave-bar w-0.5 h-full rounded-full bg-[var(--accent)]" style={{ animationDelay: "300ms" }} />
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
        {errorMessage && (
          <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface)] px-4 py-2.5 text-xs text-[var(--text-muted)]">
            {errorMessage}
          </div>
        )}
      </section>

      <section id="faq" className="max-w-4xl mx-auto px-6 py-16 space-y-8">
        <div className="space-y-2">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--text-primary)]">
            Frequently asked questions
          </h2>
          <p className="text-sm text-[var(--text-muted)]">
            Quick answers on API keys, GPU optionality, editing, and exports.
          </p>
        </div>

        <div className="divide-y divide-[var(--border-hairline)] border border-[var(--border-hairline)] rounded-2xl bg-[var(--surface)] overflow-hidden">
          {FAQ_ITEMS.map((item, idx) => {
            const expanded = openFaq === idx;
            return (
              <div key={item.q}>
                <button
                  type="button"
                  aria-expanded={expanded}
                  onClick={() => setOpenFaq(expanded ? null : idx)}
                  className="w-full px-5 py-4 flex items-center justify-between gap-4 text-left hover:bg-[var(--surface-2)] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-400"
                >
                  <span className="text-sm font-medium text-[var(--text-primary)]">{item.q}</span>
                  <ChevronDown
                    className={`w-4 h-4 text-[var(--text-muted)] shrink-0 transition-transform ${
                      expanded ? "rotate-180" : ""
                    }`}
                  />
                </button>
                {expanded && (
                  <div className="px-5 pb-4 text-xs text-[var(--text-muted)] leading-relaxed">
                    {item.a}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      <section className="max-w-6xl mx-auto px-6 pb-16">
        <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface)] p-8 sm:p-10 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-6">
          <div className="space-y-2 max-w-xl">
            <h2 className="text-2xl font-bold tracking-tight text-[var(--text-primary)]">
              Ready to narrate or dub your next project?
            </h2>
            <p className="text-sm text-[var(--text-muted)]">
              Create your studio account, add your API keys in Settings, and export your first MP4 in minutes.
            </p>
          </div>
          <Link
            href={!loading && user ? "/dashboard" : "/register"}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[var(--action-bg)] hover:opacity-90 text-[var(--action-fg)] text-sm font-semibold transition shrink-0"
          >
            {!loading && user ? "Open Workspace" : "Get Started Free"}
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </section>

      <footer className="border-t border-[var(--border-hairline)] bg-[var(--surface)]">
        <div className="max-w-6xl mx-auto px-6 py-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-[var(--text-muted)]">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-[var(--text-primary)]" />
            <span className="font-medium text-[var(--text-primary)]">AI Audio Studio</span>
            <span>&bull; PDF Narration &amp; Video Dubbing</span>
          </div>
          <div className="flex items-center gap-5">
            <a href="#features" className="hover:text-[var(--text-primary)] transition">Features</a>
            <a href="#pipeline" className="hover:text-[var(--text-primary)] transition">Pipeline</a>
            <a href="#voices" className="hover:text-[var(--text-primary)] transition">Voices</a>
            <a href="#faq" className="hover:text-[var(--text-primary)] transition">FAQ</a>
            <Link href="/login" className="hover:text-[var(--text-primary)] transition">Sign In</Link>
          </div>
        </div>
      </footer>
    </>
  );
}
