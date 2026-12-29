"use client";

import React, { useState } from "react";
import Link from "next/link";
import { ArrowRight, BookOpen, Captions, CheckCircle2, Clock, Film, Users } from "lucide-react";
import { useAuth } from "@/components/auth-provider";

type StudioMode = "pdf" | "video";

const WAVE_HEIGHTS = [32, 68, 48, 88, 60, 96, 44, 78, 52, 84, 40, 72, 56, 90, 38, 64];

export function HeroStudioPreview() {
  const { user, loading } = useAuth();
  const [mode, setMode] = useState<StudioMode>("pdf");

  return (
    <section className="relative border-b border-[var(--border-hairline)] overflow-hidden">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 landing-grid-bg opacity-35 [mask-image:radial-gradient(ellipse_at_center,black_30%,transparent_75%)]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute right-[8%] top-12 w-[420px] h-[420px] rounded-full bg-[var(--accent)]/15 blur-3xl"
      />

      <div className="relative max-w-6xl mx-auto px-6 py-16 lg:py-20 grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
        <div className="lg:col-span-6 space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[var(--surface)] border border-[var(--border-hairline)] text-xs text-[var(--text-muted)]">
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--text-primary)]" />
            <span>BYOK Multi-Modal Audio Workspace</span>
          </div>

          <h1 className="text-4xl sm:text-5xl font-bold tracking-tight text-[var(--text-primary)] leading-[1.08]">
            Narrate every page. Dub every speaker.
          </h1>

          <p className="text-base text-[var(--text-muted)] leading-relaxed max-w-xl">
            Turn PDFs, manga, and multi-speaker videos into synchronized MP4s with distinct male and female voice casting, hardcoded subtitles, and line-level editing.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            {!loading && user ? (
              <Link
                href="/dashboard"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[var(--action-bg)] hover:opacity-90 text-[var(--action-fg)] text-sm font-semibold transition"
              >
                Open Workspace
                <ArrowRight className="w-4 h-4" />
              </Link>
            ) : (
              <>
                <Link
                  href="/register"
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[var(--action-bg)] hover:opacity-90 text-[var(--action-fg)] text-sm font-semibold transition"
                >
                  Get Started Free
                  <ArrowRight className="w-4 h-4" />
                </Link>
                <Link
                  href="/login"
                  className="px-5 py-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface)] hover:bg-[var(--surface-2)] text-[var(--text-primary)] text-sm font-medium transition"
                >
                  Sign In
                </Link>
              </>
            )}
          </div>
        </div>

        <div className="lg:col-span-6">
          <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface)] shadow-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-[var(--border-hairline)] bg-[var(--surface-2)] flex items-center justify-between gap-3 flex-wrap">
              <div
                role="tablist"
                aria-label="Studio mode preview"
                className="inline-flex items-center rounded-lg border border-[var(--border-hairline)] bg-[var(--canvas)] p-0.5"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "pdf"}
                  onClick={() => setMode("pdf")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition ${
                    mode === "pdf"
                      ? "bg-[var(--accent)] text-white"
                      : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  <BookOpen className={`w-3.5 h-3.5 ${mode === "pdf" ? "text-amber-300" : ""}`} />
                  PDF Narration
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "video"}
                  onClick={() => setMode("video")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition ${
                    mode === "video"
                      ? "bg-[var(--accent)] text-white"
                      : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  <Film className={`w-3.5 h-3.5 ${mode === "video" ? "text-cyan-300" : ""}`} />
                  Video Dubbing
                </button>
              </div>

              <span className="text-[11px] font-mono text-[var(--text-muted)]">
                {mode === "pdf" ? "3-Stage Parallel Pipeline" : "Multi-Speaker Sync"}
              </span>
            </div>

            {mode === "pdf" ? (
              <div className="p-5 space-y-4">
                <div className="grid grid-cols-3 gap-2.5">
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--canvas)] p-3">
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">Scripts</div>
                    <div className="text-lg font-semibold text-[var(--text-primary)] mt-0.5">12 / 12</div>
                  </div>
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--canvas)] p-3">
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">Narrated</div>
                    <div className="text-lg font-semibold text-[var(--text-primary)] mt-0.5">12 / 12</div>
                  </div>
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--canvas)] p-3">
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">Videos</div>
                    <div className="text-lg font-semibold text-[var(--text-primary)] mt-0.5">12 / 12</div>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--canvas)] p-3.5 space-y-2">
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">Page 04 · Split View</div>
                    <div className="space-y-1.5 pt-1">
                      <div className="h-2.5 w-4/5 rounded bg-[var(--border-hairline)]" />
                      <div className="h-2.5 w-full rounded bg-[var(--border-hairline)]" />
                      <div className="h-2.5 w-3/4 rounded bg-[var(--border-hairline)]" />
                      <div className="h-12 w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] mt-2 flex items-center justify-center text-[11px] font-mono text-[var(--text-muted)]">
                        Rendered Page Frame
                      </div>
                    </div>
                  </div>

                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--canvas)] p-3.5 space-y-2">
                    <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)]">
                      <span>Thalia · aura-2-thalia-en</span>
                      <CheckCircle2 className="w-3.5 h-3.5 text-[var(--text-primary)]" />
                    </div>
                    <p className="text-xs text-[var(--text-primary)] leading-relaxed">
                      &ldquo;Notice how each chapter builds on the previous diagram before moving into the final synthesis.&rdquo;
                    </p>
                  </div>
                </div>
              </div>
            ) : (
              <div className="p-5 space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--canvas)] p-3 flex items-center justify-between">
                    <div>
                      <div className="text-[11px] font-mono text-[var(--text-muted)]">Speaker 0 · Male</div>
                      <div className="text-xs font-semibold text-[var(--text-primary)] mt-0.5">Apollo (aura-2-apollo-en)</div>
                    </div>
                    <Users className="w-4 h-4 text-[var(--text-muted)]" />
                  </div>
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--canvas)] p-3 flex items-center justify-between">
                    <div>
                      <div className="text-[11px] font-mono text-[var(--text-muted)]">Speaker 1 · Female</div>
                      <div className="text-xs font-semibold text-[var(--text-primary)] mt-0.5">Thalia (aura-2-thalia-en)</div>
                    </div>
                    <Users className="w-4 h-4 text-[var(--text-muted)]" />
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--canvas)] p-4 space-y-2.5">
                  <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)]">
                    <span className="inline-flex items-center gap-1.5">
                      <Captions className="w-3.5 h-3.5 text-[var(--text-primary)]" />
                      Hardcoded ASS Subtitles
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="w-3 h-3" />
                      ~14s remaining
                    </span>
                  </div>
                  <div className="rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] px-3 py-2 text-center text-xs font-medium text-[var(--text-primary)]">
                    &ldquo;I made it in time thanks to you two. Leave the rest to me!&rdquo;
                  </div>
                </div>
              </div>
            )}

            <div className="px-5 py-3 border-t border-[var(--border-hairline)] bg-[var(--surface-2)] flex items-center justify-between gap-4">
              <span className="text-[11px] font-mono text-[var(--text-muted)]">
                {mode === "pdf" ? "48 kHz WAV -> 1080p MP4" : "16 kHz Diarized -> Burned-in MP4"}
              </span>
              <div className="flex items-end gap-1 h-5" aria-hidden="true">
                {WAVE_HEIGHTS.map((h, idx) => (
                  <span
                    key={idx}
                    className="wave-bar w-1 rounded-full bg-[var(--accent)]"
                    style={{
                      height: `${h}%`,
                      animationDelay: `${idx * 75}ms`,
                    }}
                  />
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
