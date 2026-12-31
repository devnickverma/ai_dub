"use client";

import React, { useMemo, useState } from "react";
import { Loader2, Play, Sparkles, Square, Volume2 } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useVoicePreview } from "@/components/voice-preview-provider";

type EngineTab = "expressivity" | "aura2";
type GenderFilter = "all" | "female" | "male";

const EXPRESSIVE_ACTORS = [
  {
    id: "flux-sienna-en",
    name: "Sienna",
    gender: "female" as const,
    accent: "American",
    tags: ["Storyteller", "Dynamic", "Warm"],
  },
  {
    id: "flux-heather-en",
    name: "Heather",
    gender: "female" as const,
    accent: "American",
    tags: ["Documentary", "Steady", "Clear"],
  },
  {
    id: "flux-cliff-en",
    name: "Cliff",
    gender: "male" as const,
    accent: "American",
    tags: ["Deep", "Confident", "Narrator"],
  },
  {
    id: "flux-jordan-en",
    name: "Jordan",
    gender: "male" as const,
    accent: "American",
    tags: ["Conversational", "Balanced", "Natural"],
  },
];

const EXP_LEVELS = [
  { level: -2, label: "-2 Calm" },
  { level: -1, label: "-1 Soft" },
  { level: 0, label: "0 Natural" },
  { level: 1, label: "+1 Lively" },
  { level: 2, label: "+2 Animated" },
];

const AURA2_VOICES = [
  { id: "aura-2-thalia-en", name: "Thalia", gender: "female" as const, accent: "American", tags: ["Clear", "Warm Narrator"] },
  { id: "aura-2-luna-en", name: "Luna", gender: "female" as const, accent: "American", tags: ["Soft", "Natural"] },
  { id: "aura-2-asteria-en", name: "Asteria", gender: "female" as const, accent: "American", tags: ["Crisp", "Expressive"] },
  { id: "aura-2-athena-en", name: "Athena", gender: "female" as const, accent: "British", tags: ["Polished", "Editorial"] },
  { id: "aura-2-hera-en", name: "Hera", gender: "female" as const, accent: "American", tags: ["Smooth", "Documentary"] },
  { id: "aura-2-andromeda-en", name: "Andromeda", gender: "female" as const, accent: "American", tags: ["Bright", "Conversational"] },
  { id: "aura-2-apollo-en", name: "Apollo", gender: "male" as const, accent: "American", tags: ["Natural", "All-Rounder"] },
  { id: "aura-2-orion-en", name: "Orion", gender: "male" as const, accent: "American", tags: ["Calm", "Authoritative"] },
  { id: "aura-2-arcas-en", name: "Arcas", gender: "male" as const, accent: "American", tags: ["Energetic", "Clear"] },
  { id: "aura-2-aries-en", name: "Aries", gender: "male" as const, accent: "American", tags: ["Warm", "Energetic"] },
  { id: "aura-2-zeus-en", name: "Zeus", gender: "male" as const, accent: "American", tags: ["Deep", "Dramatic"] },
  { id: "aura-2-odysseus-en", name: "Odysseus", gender: "male" as const, accent: "American", tags: ["Calm", "Storytelling"] },
];

const PACING_VARIANTS = [
  { speed: 0.85, label: "0.85x Calm" },
  { speed: 1.0, label: "1.00x Natural" },
  { speed: 1.15, label: "1.15x Lively" },
];

export default function VoiceDemosLabPage() {
  const [tab, setTab] = useState<EngineTab>("expressivity");
  const [gender, setGender] = useState<GenderFilter>("all");
  const { playingVoiceId, loadingVoiceId, errorMessage, toggleVoice } = useVoicePreview();

  const filteredExpressive = useMemo(
    () => EXPRESSIVE_ACTORS.filter((a) => gender === "all" || a.gender === gender),
    [gender]
  );

  const filteredAura = useMemo(
    () => AURA2_VOICES.filter((v) => gender === "all" || v.gender === gender),
    [gender]
  );

  return (
    <AppShell>
      <div className="max-w-6xl mx-auto space-y-5">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <span className="w-10 h-10 rounded-xl pill-voices border flex items-center justify-center shrink-0">
              <Sparkles className="w-5 h-5" />
            </span>
            <div>
              <h1 className="text-xl font-bold text-[var(--text-primary)] tracking-tight">Voice Demos Lab</h1>
              <p className="text-xs text-[var(--text-muted)]">
                Audition Expressive Actors across 5 real expressivity levels (-2 to +2) and all 12 Aura-2 studio voices.
              </p>
            </div>
          </div>
        </div>

        {/* Horizontal Filter Bar */}
        <div className="glass-card rounded-2xl p-3 flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setTab("expressivity")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                tab === "expressivity"
                  ? "border-amber-500/60 bg-amber-500/15 text-[var(--text-primary)] font-semibold"
                  : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              Expressive Actors (-2 to +2)
            </button>
            <button
              type="button"
              onClick={() => setTab("aura2")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                tab === "aura2"
                  ? "border-amber-500/60 bg-amber-500/15 text-[var(--text-primary)] font-semibold"
                  : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              Aura-2 Fast Studio Voices
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            {(["all", "female", "male"] as const).map((g) => (
              <button
                key={g}
                type="button"
                onClick={() => setGender(g)}
                className={`px-2.5 py-1 rounded-lg text-xs font-mono capitalize border transition ${
                  gender === g
                    ? "border-[var(--border-hover)] bg-[var(--surface-2)] text-[var(--text-primary)] font-semibold"
                    : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                {g}
              </button>
            ))}
          </div>
        </div>

        {errorMessage && (
          <div className="px-4 py-2.5 rounded-xl border border-red-500/40 bg-red-500/10 text-xs text-red-300">
            {errorMessage}
          </div>
        )}

        {tab === "expressivity" ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {filteredExpressive.map((actor) => (
              <div key={actor.id} className="glass-card rounded-2xl p-5 space-y-3.5">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <h2 className="text-sm font-semibold text-[var(--text-primary)]">{actor.name}</h2>
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-muted)] capitalize">
                        {actor.gender} &bull; {actor.accent}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5 mt-2">
                      {actor.tags.map((t) => (
                        <span
                          key={t}
                          className="px-2 py-0.5 rounded-md text-[10px] font-mono bg-[var(--surface-2)] text-[var(--text-muted)]"
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>
                  <Volume2 className="w-4 h-4 text-amber-400 shrink-0" />
                </div>

                <div className="flex flex-wrap gap-1.5 pt-1">
                  {EXP_LEVELS.map(({ level, label }) => {
                    const samplePath = `/voice-samples/expressivity/${actor.id}_exp_${level}.mp3`;
                    const isPlaying = playingVoiceId === samplePath;
                    const isLoading = loadingVoiceId === samplePath;
                    return (
                      <button
                        key={level}
                        type="button"
                        onClick={() => toggleVoice(actor.id, { samplePath, expressivity: level })}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] font-mono border transition ${
                          isPlaying
                            ? "border-amber-500 bg-amber-500/20 text-[var(--text-primary)] font-semibold"
                            : "border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:border-[var(--border-hover)]"
                        }`}
                      >
                        {isLoading ? (
                          <Loader2 className="w-3 h-3 animate-spin" />
                        ) : isPlaying ? (
                          <Square className="w-3 h-3 fill-current" />
                        ) : (
                          <Play className="w-3 h-3 fill-current" />
                        )}
                        {label}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {filteredAura.map((voice) => (
              <div key={voice.id} className="glass-card rounded-2xl p-4 space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <h2 className="text-sm font-semibold text-[var(--text-primary)]">{voice.name}</h2>
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-muted)] capitalize">
                        {voice.gender} &bull; {voice.accent}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5 mt-1.5">
                      {voice.tags.map((t) => (
                        <span
                          key={t}
                          className="px-2 py-0.5 rounded-md text-[10px] font-mono bg-[var(--surface-2)] text-[var(--text-muted)]"
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {PACING_VARIANTS.map(({ speed, label }) => {
                    const playbackKey = `${voice.id}::${speed.toFixed(2)}`;
                    const active = playingVoiceId === playbackKey;
                    const loading = loadingVoiceId === playbackKey;
                    return (
                      <button
                        key={speed}
                        type="button"
                        onClick={() => toggleVoice(voice.id, { speed, playbackKey })}
                        className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10px] font-mono border transition ${
                          active
                            ? "border-amber-400/80 bg-amber-500/20 text-[var(--text-primary)] font-semibold shadow-sm shadow-amber-500/20 animate-pulse"
                            : "border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:border-[var(--border-hover)]"
                        }`}
                      >
                        {loading ? (
                          <Loader2 className="w-2.5 h-2.5 animate-spin" />
                        ) : active ? (
                          <Square className="w-2.5 h-2.5 fill-current" />
                        ) : (
                          <Play className="w-2.5 h-2.5 fill-current" />
                        )}
                        {label}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </AppShell>
  );
}
