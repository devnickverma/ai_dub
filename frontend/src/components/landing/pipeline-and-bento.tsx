"use client";

import React from "react";
import { Captions, Cpu, FolderKanban, KeyRound, Layers, Mic2, Upload } from "lucide-react";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Upload Media",
    detail: "Drop a PDF document or MP4/MOV/MKV video into your private workspace.",
    icon: Upload,
  },
  {
    step: "02",
    title: "Script & Diarization",
    detail: "Generate page scripts with Gemini or diarize speakers with Deepgram Nova-3.",
    icon: Layers,
  },
  {
    step: "03",
    title: "Male/Female Casting",
    detail: "Cast distinct male and female Deepgram voices per character or narrator.",
    icon: Mic2,
  },
  {
    step: "04",
    title: "Rendered MP4 + Subtitles",
    detail: "Streamline per-page clips or dubbed audio with optional burned-in ASS captions.",
    icon: Captions,
  },
];

const BENTO_FEATURES = [
  {
    title: "Multi-Character Deepgram Voices",
    description:
      "12 curated male and female Aura-2 / Flux voices with pitch-aware casting so female characters always receive female voices.",
    icon: Mic2,
    span: "md:col-span-2",
  },
  {
    title: "Hardcoded Subtitle Burn-In",
    description:
      "Cleanly escaped FFmpeg ASS subtitle filters render crisp captions directly into your exported MP4.",
    icon: Captions,
    span: "md:col-span-1",
  },
  {
    title: "Low-Memory 3-Stage PDF Pipeline",
    description:
      "Scripts, TTS narration, and per-page video rendering run cleanly with real-time stage counters and adaptive ETA.",
    icon: Layers,
    span: "md:col-span-1",
  },
  {
    title: "BYOK Encrypted Key Vault",
    description:
      "Bring your own Gemini and Deepgram keys stored with AES-256-GCM encryption and never exposed in browser storage.",
    icon: KeyRound,
    span: "md:col-span-2",
  },
  {
    title: "Library Click-to-Preview & Rename",
    description:
      "Click any ready project card to preview immediately, or use the three-dots menu to edit, rename, download, or delete.",
    icon: FolderKanban,
    span: "md:col-span-2",
  },
  {
    title: "Optional Cloud GPU Worker",
    description:
      "Connect a free Google Colab IndexTTS-2.5 notebook when you want multilingual voice cloning across EN, ZH, JA, ES, and AR.",
    icon: Cpu,
    span: "md:col-span-1",
  },
];

export function PipelineAndBento() {
  return (
    <>
      <section id="pipeline" className="max-w-6xl mx-auto px-6 py-16 space-y-8 border-b border-[var(--border-hairline)]">
        <div className="max-w-2xl space-y-2">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--text-primary)]">
            Deterministic pipeline from upload to MP4
          </h2>
          <p className="text-sm text-[var(--text-muted)]">
            Every stage tracks progress independently, recovers cleanly from transient network hiccups, and preserves editable scripts.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {PIPELINE_STEPS.map((item) => {
            const Icon = item.icon;
            return (
              <div
                key={item.step}
                className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface)] p-5 space-y-3"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono text-[var(--text-muted)]">{item.step}</span>
                  <Icon className="w-4 h-4 text-[var(--text-primary)]" />
                </div>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">{item.title}</h3>
                <p className="text-xs text-[var(--text-muted)] leading-relaxed">{item.detail}</p>
              </div>
            );
          })}
        </div>
      </section>

      <section id="features" className="max-w-6xl mx-auto px-6 py-16 space-y-8 border-b border-[var(--border-hairline)]">
        <div className="max-w-2xl space-y-2">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--text-primary)]">
            Built for creators, editors, and study workflows
          </h2>
          <p className="text-sm text-[var(--text-muted)]">
            Every tool is designed around transparent queues, editable intermediate scripts, and predictable exports.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {BENTO_FEATURES.map((feat) => {
            const Icon = feat.icon;
            return (
              <div
                key={feat.title}
                className={`rounded-xl border border-[var(--border-hairline)] bg-[var(--surface)] p-6 space-y-3 ${feat.span}`}
              >
                <div className="w-8 h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] flex items-center justify-center">
                  <Icon className="w-4 h-4 text-[var(--text-primary)]" />
                </div>
                <h3 className="text-base font-semibold text-[var(--text-primary)]">{feat.title}</h3>
                <p className="text-xs text-[var(--text-muted)] leading-relaxed">{feat.description}</p>
              </div>
            );
          })}
        </div>
      </section>
    </>
  );
}
