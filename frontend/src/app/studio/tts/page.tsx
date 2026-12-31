"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Download, Loader2, Sparkles, Volume2, Wand2 } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { VoicePicker, VoicePickerOption } from "@/components/ui/voice-picker";
import { api, ApiError } from "@/lib/api";

const FALLBACK_AURA_VOICES: VoicePickerOption[] = [
  { id: "aura-2-thalia-en", name: "Thalia", trait: "Female • American • Clear, Warm Narrator" },
  { id: "aura-2-luna-en", name: "Luna", trait: "Female • American • Soft, Natural" },
  { id: "aura-2-asteria-en", name: "Asteria", trait: "Female • American • Crisp, Expressive" },
  { id: "aura-2-athena-en", name: "Athena", trait: "Female • British • Polished, Editorial" },
  { id: "aura-2-hera-en", name: "Hera", trait: "Female • American • Smooth, Documentary" },
  { id: "aura-2-andromeda-en", name: "Andromeda", trait: "Female • American • Bright, Conversational" },
  { id: "aura-2-apollo-en", name: "Apollo", trait: "Male • American • Natural, All-Rounder" },
  { id: "aura-2-orion-en", name: "Orion", trait: "Male • American • Calm, Authoritative" },
  { id: "aura-2-arcas-en", name: "Arcas", trait: "Male • American • Energetic, Clear" },
  { id: "aura-2-aries-en", name: "Aries", trait: "Male • American • Warm, Energetic" },
  { id: "aura-2-zeus-en", name: "Zeus", trait: "Male • American • Deep, Dramatic" },
  { id: "aura-2-odysseus-en", name: "Odysseus", trait: "Male • American • Calm, Storytelling" },
];

const SAMPLE_PROMPTS = [
  {
    label: "Story Intro",
    text: "Welcome back. Let's walk through this chapter together, one clear scene at a time, with steady pacing and natural expression.",
  },
  {
    label: "Product Demo",
    text: "AI Dub transforms documents, videos, and scripts into studio-grade spoken audio in seconds using Deepgram Aura-2 voices.",
  },
  {
    label: "Podcast Hook",
    text: "Today we are breaking down how neural voice synthesis and real-time transcription work together in a modern browser studio.",
  },
];

const FALLBACK_FLUX_VOICES: VoicePickerOption[] = [
  { id: "flux-sienna-en", name: "Sienna", trait: "Female • American • Warm Storyteller" },
  { id: "flux-heather-en", name: "Heather", trait: "Female • American • Smooth Documentary" },
  { id: "flux-florence-en", name: "Florence", trait: "Female • British • Polished Editorial" },
  { id: "flux-hannah-en", name: "Hannah", trait: "Female • American • Crisp, Clear" },
  { id: "flux-jess-en", name: "Jess", trait: "Female • American • Bright, Conversational" },
  { id: "flux-priya-en", name: "Priya", trait: "Female • Indian • Warm, Expressive" },
  { id: "flux-cliff-en", name: "Cliff", trait: "Male • American • Deep, Confident" },
  { id: "flux-jordan-en", name: "Jordan", trait: "Male • American • Natural All-Rounder" },
  { id: "flux-cole-en", name: "Cole", trait: "Male • American • Clear, Technical" },
  { id: "flux-rohan-en", name: "Rohan", trait: "Male • Indian • Calm, Articulate" },
  { id: "flux-wade-en", name: "Wade", trait: "Male • American • Warm, Conversational" },
  { id: "flux-warren-en", name: "Warren", trait: "Male • American • Deep, Dramatic" },
];

const EXP_LEVELS = [
  { level: -2, label: "-2 Calm" },
  { level: -1, label: "-1 Soft" },
  { level: 0, label: "0 Natural" },
  { level: 1, label: "+1 Lively" },
  { level: 2, label: "+2 Animated" },
];

export default function TextToSpeechStudioPage() {
  const { cloudAiReady } = useAuth();
  const [engine, setEngine] = useState<"aura-2" | "flux">("aura-2");
  const [auraVoices, setAuraVoices] = useState<VoicePickerOption[]>(FALLBACK_AURA_VOICES);
  const [fluxVoices, setFluxVoices] = useState<VoicePickerOption[]>(FALLBACK_FLUX_VOICES);
  const [ttsText, setTtsText] = useState("");
  const [ttsVoice, setTtsVoice] = useState("aura-2-thalia-en");
  const [ttsSpeed, setTtsSpeed] = useState(1.0);
  const [ttsExpressivity, setTtsExpressivity] = useState(0);
  const [ttsFormat, setTtsFormat] = useState<"mp3" | "wav">("mp3");
  const [ttsLoading, setTtsLoading] = useState(false);
  const [ttsError, setTtsError] = useState<string | null>(null);
  const [ttsAudioUrl, setTtsAudioUrl] = useState<string | null>(null);
  const [audioDuration, setAudioDuration] = useState<number | null>(null);

  useEffect(() => {
    api
      .getVoicesCatalog()
      .then((res) => {
        const dg = res.engines.find((e) => e.id === "cloud_deepgram");
        if (dg && dg.voices.length > 0) {
          setAuraVoices(
            dg.voices.map((v) => ({
              id: v.id,
              name: v.name,
              trait: `${v.gender === "female" ? "Female" : "Male"} • ${v.tone}`,
            }))
          );
        }
        const fx = res.engines.find((e) => e.id === "deepgram_flux");
        if (fx && fx.voices.length > 0) {
          setFluxVoices(
            fx.voices.map((v) => ({
              id: v.id,
              name: v.name,
              trait: `${v.gender === "female" ? "Female" : "Male"} • ${v.tone}`,
            }))
          );
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    return () => {
      if (ttsAudioUrl) URL.revokeObjectURL(ttsAudioUrl);
    };
  }, [ttsAudioUrl]);

  function handleEngineChange(next: "aura-2" | "flux") {
    setEngine(next);
    if (next === "flux") {
      if (!ttsVoice.startsWith("flux-")) setTtsVoice(fluxVoices[0]?.id || "flux-sienna-en");
    } else {
      if (!ttsVoice.startsWith("aura-2-")) setTtsVoice(auraVoices[0]?.id || "aura-2-thalia-en");
    }
  }

  async function handleGenerateTts(e: React.FormEvent) {
    e.preventDefault();
    if (!ttsText.trim() || ttsLoading) return;
    setTtsError(null);
    setTtsLoading(true);
    try {
      const blob = await api.textToAudio({
        text: ttsText.trim(),
        voice_id: ttsVoice,
        speed: ttsSpeed,
        expressivity: engine === "flux" ? ttsExpressivity : 0,
        engine,
        format: ttsFormat,
      });
      if (ttsAudioUrl) URL.revokeObjectURL(ttsAudioUrl);
      setAudioDuration(null);
      setTtsAudioUrl(URL.createObjectURL(blob));
    } catch (err) {
      setTtsError(err instanceof ApiError ? err.message : "Audio synthesis failed.");
    } finally {
      setTtsLoading(false);
    }
  }

  return (
    <AppShell>
      <div className="max-w-6xl mx-auto space-y-5">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <span className="w-10 h-10 rounded-xl pill-tts border flex items-center justify-center shrink-0">
              <Volume2 className="w-5 h-5" />
            </span>
            <div>
              <h1 className="text-xl font-bold text-[var(--text-primary)] tracking-tight">Text to Speech</h1>
              <p className="text-xs text-[var(--text-muted)]">
                Deepgram Aura-2 studio speech synthesis with instant voice auditioning.
              </p>
            </div>
          </div>
          {!cloudAiReady && (
            <Link
              href="/settings"
              className="px-3 py-1.5 rounded-lg bg-amber-500/15 border border-amber-500/40 text-xs text-amber-300 font-medium"
            >
              Add Deepgram Key in Settings &rarr;
            </Link>
          )}
        </div>

        <form onSubmit={handleGenerateTts} className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left Editor Card */}
          <div className="lg:col-span-7 glass-card rounded-2xl p-5 space-y-3.5">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <label htmlFor="tts-script-input" className="text-xs font-mono uppercase tracking-wider text-[var(--text-muted)]">
                Script Editor
              </label>
              <div className="flex items-center gap-1.5 flex-wrap">
                {SAMPLE_PROMPTS.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    onClick={() => setTtsText(sample.text)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full border border-[var(--border-hairline)] bg-[var(--surface-2)] hover:border-fuchsia-500/50 text-[11px] text-[var(--text-primary)] transition"
                  >
                    <Sparkles className="w-3 h-3 text-fuchsia-400" />
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              id="tts-script-input"
              rows={8}
              maxLength={10000}
              value={ttsText}
              onChange={(e) => setTtsText(e.target.value)}
              placeholder="Paste or write text to synthesize with Deepgram Aura-2..."
              className="w-full px-3.5 py-3 rounded-xl bg-[var(--surface-2)] border border-[var(--border-hairline)] text-sm text-[var(--text-primary)] leading-relaxed focus:outline-none focus:border-fuchsia-500 resize-y"
            />

            <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)]">
              <span>Supports up to 10,000 characters per request</span>
              <span>{ttsText.length} / 10000</span>
            </div>
          </div>

          {/* Right Control Panel */}
          <div className="lg:col-span-5 glass-card rounded-2xl p-5 space-y-4">
            <div>
              <label className="block text-[11px] font-mono text-[var(--text-muted)] mb-1.5">Voice Model</label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => handleEngineChange("aura-2")}
                  className={`py-2 px-2.5 rounded-lg text-[11px] font-mono border transition ${
                    engine === "aura-2"
                      ? "border-[var(--border-hover)] bg-[var(--surface-2)] text-[var(--text-primary)] font-semibold"
                      : "border-[var(--border-hairline)] bg-[var(--surface-2)]/40 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Aura-2 Fast Studio
                </button>
                <button
                  type="button"
                  onClick={() => handleEngineChange("flux")}
                  className={`py-2 px-2.5 rounded-lg text-[11px] font-mono border transition ${
                    engine === "flux"
                      ? "border-[var(--border-hover)] bg-[var(--surface-2)] text-[var(--text-primary)] font-semibold"
                      : "border-[var(--border-hairline)] bg-[var(--surface-2)]/40 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Flux Expressive (-2 to +2)
                </button>
              </div>
            </div>

            <VoicePicker
              label={engine === "flux" ? "Flux Expressive Voice" : "Aura-2 Voice"}
              voices={engine === "flux" ? fluxVoices : auraVoices}
              value={ttsVoice}
              onChange={setTtsVoice}
              disabled={ttsLoading}
              previewSpeed={ttsSpeed}
              previewExpressivity={engine === "flux" ? ttsExpressivity : 0}
            />

            {engine === "flux" && (
              <div>
                <label className="block text-[11px] font-mono text-[var(--text-muted)] mb-1.5">Expressivity</label>
                <div className="grid grid-cols-5 gap-1">
                  {EXP_LEVELS.map(({ level, label }) => (
                    <button
                      key={level}
                      type="button"
                      onClick={() => setTtsExpressivity(level)}
                      className={`py-1.5 px-1 rounded-lg text-[10px] font-mono border transition ${
                        ttsExpressivity === level
                          ? "border-[var(--border-hover)] bg-[var(--surface-2)] text-[var(--text-primary)] font-semibold"
                          : "border-[var(--border-hairline)] bg-[var(--surface-2)]/40 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div>
              <div className="flex items-center justify-between text-xs font-mono text-[var(--text-muted)] mb-1.5">
                <span>Speaking Speed</span>
                <span className="text-[var(--text-primary)] font-semibold">{ttsSpeed.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={0.7}
                max={1.3}
                step={0.05}
                value={ttsSpeed}
                onChange={(e) => setTtsSpeed(Number(e.target.value))}
                className="w-full accent-slate-300 dark:accent-white/90"
              />
              <div className="relative h-4 text-[10px] font-mono text-[var(--text-muted)] mt-0.5">
                <span className="absolute left-0">0.70x</span>
                <span className="absolute left-1/2 -translate-x-1/2">1.00x</span>
                <span className="absolute right-0">1.30x</span>
              </div>
              <div className="flex items-center gap-1.5 mt-2">
                {[0.85, 1.0, 1.15].map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => setTtsSpeed(preset)}
                    className={`px-2.5 py-1 rounded-lg text-[10px] font-mono border transition ${
                      Math.abs(ttsSpeed - preset) < 0.01
                        ? "border-[var(--border-hover)] bg-[var(--surface-2)] text-[var(--text-primary)] font-semibold"
                        : "border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {preset.toFixed(2)}x
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-[11px] font-mono text-[var(--text-muted)] mb-1.5">Output Format</label>
              <div className="grid grid-cols-2 gap-2">
                {(["mp3", "wav"] as const).map((fmt) => (
                  <button
                    key={fmt}
                    type="button"
                    onClick={() => setTtsFormat(fmt)}
                    className={`py-2 rounded-lg text-xs font-mono uppercase border transition ${
                      ttsFormat === fmt
                        ? "border-[var(--border-hover)] bg-[var(--surface-2)] text-[var(--text-primary)] font-semibold"
                        : "border-[var(--border-hairline)] bg-[var(--surface-2)]/40 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {fmt}
                  </button>
                ))}
              </div>
            </div>

            {ttsError && (
              <div className="px-3 py-2 rounded-lg border border-red-500/40 bg-red-500/10 text-xs text-red-300">
                {ttsError}
              </div>
            )}

            <button
              type="submit"
              disabled={!ttsText.trim() || ttsLoading || !cloudAiReady}
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 rounded-xl glass-btn disabled:opacity-50 text-xs font-semibold transition"
            >
              {ttsLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
              {ttsLoading ? "Synthesizing..." : "Generate Speech"}
            </button>
          </div>
        </form>

        {/* Horizontal Output Bar */}
        {ttsAudioUrl && (
          <div className="glass-card rounded-2xl p-4 flex flex-col sm:flex-row items-center gap-4">
            <div className="flex items-center gap-2.5 shrink-0">
              <span className="px-2.5 py-1 rounded-full text-[11px] font-mono pill-tts border uppercase">
                {ttsFormat}
              </span>
              {audioDuration !== null && (
                <span className="px-2.5 py-1 rounded-full text-[11px] font-mono bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-primary)]">
                  {audioDuration.toFixed(1)}s
                </span>
              )}
            </div>
            <audio
              controls
              src={ttsAudioUrl}
              onLoadedMetadata={(e) => setAudioDuration(e.currentTarget.duration)}
              className="flex-1 w-full"
            />
            <a
              href={ttsAudioUrl}
              download={`aura2-${ttsVoice}.${ttsFormat}`}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[var(--surface-2)] border border-[var(--border-hairline)] hover:border-fuchsia-500/50 text-xs font-semibold text-[var(--text-primary)] shrink-0 transition"
            >
              <Download className="w-3.5 h-3.5" />
              Download .{ttsFormat}
            </a>
          </div>
        )}
      </div>
    </AppShell>
  );
}
