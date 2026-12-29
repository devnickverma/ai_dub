"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { Check, Copy, Download, FileAudio, Loader2, Mic, UploadCloud } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { api, ApiError, Nova3TranscriptOut } from "@/lib/api";

type SttFormatKey = "txt" | "timestamped_txt" | "srt" | "vtt" | "json";

const FORMAT_OPTIONS: {
  key: SttFormatKey;
  label: string;
  ext: string;
  example: string;
}[] = [
  {
    key: "timestamped_txt",
    label: "Timestamped (.txt)",
    ext: "txt",
    example: `[00:00.42 -> 00:05.43] Speaker 0: Welcome back to the studio.\n[00:05.80 -> 00:09.12] Speaker 1: Let's review the results.`,
  },
  {
    key: "txt",
    label: "Plain Text (.txt)",
    ext: "txt",
    example: `[Speaker 0] Welcome back to the studio.\n[Speaker 1] Let's review the results.`,
  },
  {
    key: "srt",
    label: "SubRip (.srt)",
    ext: "srt",
    example: `1\n00:00:00,420 --> 00:00:05,430\n[Speaker 0] Welcome back to the studio.\n\n2\n00:00:05,800 --> 00:00:09,120\n[Speaker 1] Let's review the results.`,
  },
  {
    key: "vtt",
    label: "WebVTT (.vtt)",
    ext: "vtt",
    example: `WEBVTT\n\n00:00:00.420 --> 00:00:05.430\n[Speaker 0] Welcome back to the studio.\n\n00:00:05.800 --> 00:00:09.120\n[Speaker 1] Let's review the results.`,
  },
  {
    key: "json",
    label: "Structured JSON (.json)",
    ext: "json",
    example: `{\n  "utterances": [\n    { "index": 1, "start": 0.42, "end": 5.43, "speaker": "Speaker 0", "text": "Welcome back to the studio." }\n  ]\n}`,
  },
];

function fmtMmSs(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(2).padStart(5, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

export default function SpeechToTextStudioPage() {
  const { cloudAiReady } = useAuth();
  const [sttFile, setSttFile] = useState<File | null>(null);
  const [sttLang, setSttLang] = useState("multi");
  const [sttDiarize, setSttDiarize] = useState(true);
  const [sttLoading, setSttLoading] = useState(false);
  const [sttError, setSttError] = useState<string | null>(null);
  const [sttResult, setSttResult] = useState<Nova3TranscriptOut | null>(null);
  const [selectedFmt, setSelectedFmt] = useState<SttFormatKey>("timestamped_txt");
  const [copied, setCopied] = useState(false);

  async function handleTranscribe(e: React.FormEvent) {
    e.preventDefault();
    if (!sttFile || sttLoading) return;
    setSttError(null);
    setSttLoading(true);
    try {
      const res = await api.audioToText(sttFile, sttDiarize, sttLang);
      setSttResult(res);
    } catch (err) {
      setSttError(err instanceof ApiError ? err.message : "Transcription failed.");
    } finally {
      setSttLoading(false);
    }
  }

  const formattedOutput = useMemo(() => {
    if (!sttResult) return "";
    if (selectedFmt === "srt") return sttResult.srt;
    if (selectedFmt === "vtt") return sttResult.vtt;
    if (selectedFmt === "json") return JSON.stringify(sttResult.utterances, null, 2);
    if (selectedFmt === "timestamped_txt") {
      if (sttResult.timestamped_txt) return sttResult.timestamped_txt;
      return sttResult.utterances
        .map((u) => `[${fmtMmSs(u.start)} -> ${fmtMmSs(u.end)}] ${u.speaker ? `${u.speaker}: ` : ""}${u.text}`)
        .join("\n");
    }
    return sttResult.txt || sttResult.transcript;
  }, [selectedFmt, sttResult]);

  const activeFormatMeta = FORMAT_OPTIONS.find((f) => f.key === selectedFmt) || FORMAT_OPTIONS[0];

  async function handleCopy() {
    if (!formattedOutput) return;
    try {
      await navigator.clipboard.writeText(formattedOutput);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {}
  }

  function handleDownload() {
    if (!formattedOutput) return;
    const blob = new Blob([formattedOutput], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `transcript.${activeFormatMeta.ext}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <AppShell>
      <div className="max-w-6xl mx-auto space-y-5">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <span className="w-10 h-10 rounded-xl pill-stt border flex items-center justify-center shrink-0">
              <Mic className="w-5 h-5" />
            </span>
            <div>
              <h1 className="text-xl font-bold text-[var(--text-primary)] tracking-tight">Speech to Text</h1>
              <p className="text-xs text-[var(--text-muted)]">
                Deepgram Nova-3 transcription with speaker diarization and 5 timestamped export formats.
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

        {/* Centered Horizontal Upload & Settings Bar */}
        <form onSubmit={handleTranscribe} className="glass-card rounded-2xl p-4 space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
            <label className="md:col-span-5 flex items-center gap-3 border border-dashed border-[var(--border-hairline)] hover:border-emerald-500/50 rounded-xl px-4 py-3 bg-[var(--surface-2)]/60 cursor-pointer transition">
              <UploadCloud className="w-5 h-5 text-emerald-400 shrink-0" />
              <div className="min-w-0">
                <div className="text-xs font-medium text-[var(--text-primary)] truncate">
                  {sttFile ? sttFile.name : "Drop or choose audio/video"}
                </div>
                <div className="text-[10px] font-mono text-[var(--text-muted)]">.mp3, .wav, .m4a, .mp4, .webm</div>
              </div>
              <input
                type="file"
                accept="audio/*,video/*"
                className="hidden"
                onChange={(e) => setSttFile(e.target.files?.[0] || null)}
              />
            </label>

            <div className="md:col-span-3">
              <label className="block text-[10px] font-mono text-[var(--text-muted)] mb-1">Language</label>
              <select
                value={sttLang}
                onChange={(e) => setSttLang(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-xs font-mono text-[var(--text-primary)]"
              >
                <option value="multi">Auto (Multilingual)</option>
                <option value="en">English (en)</option>
                <option value="es">Spanish (es)</option>
                <option value="ja">Japanese (ja)</option>
                <option value="zh">Chinese (zh)</option>
                <option value="ar">Arabic (ar)</option>
              </select>
            </div>

            <label className="md:col-span-2 flex items-center gap-2 text-xs text-[var(--text-primary)] cursor-pointer justify-center">
              <input
                type="checkbox"
                checked={sttDiarize}
                onChange={(e) => setSttDiarize(e.target.checked)}
                className="accent-emerald-500 w-4 h-4"
              />
              <span>Diarize</span>
            </label>

            <div className="md:col-span-2">
              <button
                type="submit"
                disabled={!sttFile || sttLoading || !cloudAiReady}
                className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:opacity-95 disabled:opacity-50 text-xs font-semibold text-white transition"
              >
                {sttLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <FileAudio className="w-4 h-4" />}
                {sttLoading ? "Transcribing..." : "Transcribe"}
              </button>
            </div>
          </div>
          {sttError && (
            <div className="px-3 py-2 rounded-lg border border-red-500/40 bg-red-500/10 text-xs text-red-300">
              {sttError}
            </div>
          )}
        </form>

        {/* Format Picker + Live Demo Preview + Output */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-5 glass-card rounded-2xl p-5 space-y-3.5">
            <div>
              <h2 className="text-xs font-mono uppercase tracking-wider text-[var(--text-muted)]">
                Timestamp &amp; Export Format
              </h2>
              <div className="flex flex-wrap gap-1.5 mt-2.5">
                {FORMAT_OPTIONS.map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    onClick={() => setSelectedFmt(opt.key)}
                    className={`px-2.5 py-1.5 rounded-lg text-[11px] font-mono border transition ${
                      selectedFmt === opt.key
                        ? "border-emerald-500 bg-emerald-500/15 text-[var(--text-primary)] font-semibold"
                        : "border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-[11px] font-mono text-emerald-400">
                Format Example ({activeFormatMeta.label})
              </div>
              <pre className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-2)] p-3 text-[11px] font-mono text-[var(--text-muted)] whitespace-pre-wrap leading-relaxed">
                {activeFormatMeta.example}
              </pre>
            </div>
          </div>

          <div className="lg:col-span-7 glass-card rounded-2xl p-5 space-y-3.5">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <h2 className="text-xs font-mono uppercase tracking-wider text-[var(--text-muted)]">
                {sttResult ? `Utterance Timeline (${sttResult.utterances.length} segments)` : "Transcript Output"}
              </h2>
              {sttResult && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleCopy}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] text-xs text-[var(--text-primary)]"
                  >
                    {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    {copied ? "Copied" : "Copy"}
                  </button>
                  <button
                    type="button"
                    onClick={handleDownload}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download .{activeFormatMeta.ext}
                  </button>
                </div>
              )}
            </div>

            {!sttResult ? (
              <div className="h-52 rounded-xl border border-dashed border-[var(--border-hairline)] flex items-center justify-center text-xs text-[var(--text-muted)]">
                Upload an audio or video file above to inspect timestamped utterances.
              </div>
            ) : (
              <div className="space-y-3">
                <div className="max-h-56 overflow-y-auto space-y-2 pr-1">
                  {sttResult.utterances.map((u, idx) => (
                    <div
                      key={`${u.start}-${idx}`}
                      className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-2)]/70 px-3 py-2 space-y-1"
                    >
                      <div className="flex items-center justify-between text-[10px] font-mono">
                        <span className="text-emerald-400 font-semibold">{u.speaker || "Speaker"}</span>
                        <span className="text-[var(--text-muted)]">
                          {fmtMmSs(u.start)} &rarr; {fmtMmSs(u.end)}
                        </span>
                      </div>
                      <p className="text-xs text-[var(--text-primary)] leading-relaxed">{u.text}</p>
                    </div>
                  ))}
                </div>

                <pre className="max-h-40 overflow-y-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-2)] p-3 text-[11px] font-mono text-[var(--text-primary)] whitespace-pre-wrap">
                  {formattedOutput}
                </pre>
              </div>
            )}
          </div>
        </div>
      </div>
    </AppShell>
  );
}
