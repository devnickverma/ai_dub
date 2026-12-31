"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowLeft,
  ArrowRight,
  Cpu,
  Download,
  Film,
  Loader2,
  Lock,
  Pencil,
  Play,
  RefreshCw,
  Square,
  Trash2,
  UploadCloud,
  Volume2,
  Wand2,
} from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { ColabSetupActions } from "@/components/colab-setup-modal";
import { ConfirmDeleteModal } from "@/components/confirm-delete-modal";
import { StudioSelect } from "@/components/ui/studio-select";
import { useVoicePreview } from "@/components/voice-preview-provider";
import {
  api,
  DubTtsEngineOption,
  formatUiError,
  Nova3TranscriptOut,
  TargetLanguageOption,
  VideoJobStatusOut,
  VideoProjectSummaryOut,
  VoiceCatalogEngineOut,
} from "@/lib/api";

const TARGET_LANGUAGES: { code: TargetLanguageOption; label: string }[] = [
  { code: "EN", label: "English (EN)" },
  { code: "ZH", label: "Chinese (ZH)" },
  { code: "JA", label: "Japanese (JA)" },
  { code: "ES", label: "Spanish (ES)" },
  { code: "AR", label: "Arabic (AR)" },
];

function formatDuration(sec: number | null | undefined): string {
  if (!sec || !Number.isFinite(sec)) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function formatEta(sec: number | null | undefined): string | null {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec <= 0) return null;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return m > 0 ? `~${m}m ${s}s remaining` : `~${s}s remaining`;
}

function formatBytes(bytes: number | null | undefined): string | null {
  if (!bytes || !Number.isFinite(bytes)) return null;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function modeBadgeLabel(eng: string | undefined): string {
  if (eng === "colab_indextts" || !eng) return "Colab GPU";
  return "Colab GPU";
}

export default function VideoDubbingStudioPage() {
  const router = useRouter();
  const { cloudAiReady, voiceCloningReady } = useAuth();

  const [projects, setProjects] = useState<VideoProjectSummaryOut[]>([]);
  const [loadingLibrary, setLoadingLibrary] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadTitle, setUploadTitle] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [activeProject, setActiveProject] = useState<VideoProjectSummaryOut | null>(null);
  const [jobStatus, setJobStatus] = useState<VideoJobStatusOut | null>(null);
  const [targetLanguage, setTargetLanguage] = useState<TargetLanguageOption>("EN");
  const [ttsEngine, setTtsEngine] = useState<DubTtsEngineOption>("colab_indextts");
  const [bgVolume, setBgVolume] = useState<number>(0.12);
  const [toneBrief, setToneBrief] = useState<string>("");
  const [includeSubtitles, setIncludeSubtitles] = useState<boolean>(true);
  const [useCustomRange, setUseCustomRange] = useState<boolean>(false);
  const [clipStartSec, setClipStartSec] = useState<number>(0);
  const [clipEndSec, setClipEndSec] = useState<number>(45);
  const [transcribing, setTranscribing] = useState<boolean>(false);
  const [transcriptOut, setTranscriptOut] = useState<Nova3TranscriptOut | null>(null);
  const [transcribeLang, setTranscribeLang] = useState<string>("multi");
  const [voiceCatalog, setVoiceCatalog] = useState<VoiceCatalogEngineOut[]>([]);
  const { playingVoiceId, loadingVoiceId, errorMessage: voicePreviewError, toggleVoice } = useVoicePreview();
  const [videoVersion, setVideoVersion] = useState<number>(() => Date.now());

  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const isRunning = jobStatus?.state === "running";

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const loadLibrary = useCallback(async () => {
    setLoadingLibrary(true);
    try {
      const list = await api.listVideoProjects();
      setProjects(list);
      return list;
    } catch (err) {
      const msg = formatUiError(err, "Failed to load video library.");
      if (msg) setErrorMsg(msg);
      return [];
    } finally {
      setLoadingLibrary(false);
    }
  }, []);

  const startPolling = useCallback(
    (projectId: string) => {
      stopPolling();
      let failCount = 0;
      pollRef.current = setInterval(async () => {
        if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
        try {
          const st = await api.getVideoStatus(projectId);
          failCount = 0;
          setJobStatus(st);
          if (st.state === "completed" || st.state === "failed" || st.state === "cancelled") {
            stopPolling();
            if (st.state === "completed") {
              setVideoVersion(Date.now());
              loadLibrary();
            }
          }
        } catch {
          failCount += 1;
          if (failCount >= 6) {
            stopPolling();
          }
        }
      }, 2000);
    },
    [stopPolling, loadLibrary]
  );

  const openProject = useCallback(
    async (proj: VideoProjectSummaryOut) => {
      setErrorMsg(null);
      setActiveProject(proj);
      try {
        const st = await api.getVideoProject(proj.id);
        setJobStatus(st);
        setTargetLanguage(st.target_language || "EN");
        setTtsEngine("colab_indextts");
        setTranscriptOut(null);
        setBgVolume(typeof st.bg_volume === "number" ? st.bg_volume : 0.12);
        if (st.state === "running") startPolling(proj.id);
      } catch (err) {
        const msg = formatUiError(err, "Failed to open video project.");
        if (msg) setErrorMsg(msg);
      }
    },
    [startPolling]
  );

  useEffect(() => {
    let active = true;
    api
      .listVideoProjects()
      .then((list) => {
        if (!active) return;
        setProjects(list);
        setLoadingLibrary(false);
        if (typeof window !== "undefined") {
          const pid = new URLSearchParams(window.location.search).get("project");
          if (pid) {
            const match = list.find((p) => p.id === pid);
            if (match) {
              setActiveProject(match);
              api.getVideoProject(match.id).then((st) => {
                if (!active) return;
                setJobStatus(st);
                setTargetLanguage(st.target_language || "EN");
                setTtsEngine("colab_indextts");
                setBgVolume(typeof st.bg_volume === "number" ? st.bg_volume : 0.12);
                if (st.state === "running") startPolling(match.id);
              });
            }
          }
        }
      })
      .catch((err) => {
        if (!active) return;
        setLoadingLibrary(false);
        const msg = formatUiError(err, "Failed to load video library.");
        if (msg) setErrorMsg(msg);
      });
    return () => {
      active = false;
      stopPolling();
    };
  }, [startPolling, stopPolling]);

  useEffect(() => {
    let active = true;
    api
      .getVoicesCatalog()
      .then((res) => {
        if (active) setVoiceCatalog(res.engines || []);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  function validateVideoFile(file: File): string | null {
    const lower = file.name.toLowerCase();
    if (![".mp4", ".mov", ".mkv", ".webm"].some((ext) => lower.endsWith(ext))) {
      return "Supported formats: .mp4, .mov, .mkv, .webm.";
    }
    if (file.size > 100 * 1024 * 1024) {
      return "Video exceeds 100 MB limit.";
    }
    return null;
  }

  async function handleUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedFile) return;
    const vErr = validateVideoFile(selectedFile);
    if (vErr) {
      setErrorMsg(vErr);
      return;
    }
    setUploading(true);
    setErrorMsg(null);
    try {
      const created = await api.uploadVideoProject(selectedFile, uploadTitle);
      setSelectedFile(null);
      setUploadTitle("");
      await loadLibrary();
      await openProject(created);
    } catch (err) {
      const msg = formatUiError(err, "Video upload failed.");
      if (msg) setErrorMsg(msg);
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(projectId: string) {
    setErrorMsg(null);
    try {
      await api.deleteVideoProject(projectId);
      if (activeProject?.id === projectId) {
        setActiveProject(null);
        setJobStatus(null);
        stopPolling();
      }
      await loadLibrary();
    } catch (err) {
      const msg = formatUiError(err, "Delete failed.");
      if (msg) setErrorMsg(msg);
    }
  }

  const [deleteTarget, setDeleteTarget] = useState<VideoProjectSummaryOut | null>(null);
  const [deleting, setDeleting] = useState(false);

  async function confirmDeleteVideo() {
    if (!deleteTarget) return;
    setDeleting(true);
    await handleDelete(deleteTarget.id);
    setDeleting(false);
    setDeleteTarget(null);
  }

  async function handleGenerateDub(forceRegenerate = false) {
    if (!activeProject || isRunning) return;
    setErrorMsg(null);
    const maxDur = activeProject.duration_sec ? Math.ceil(activeProject.duration_sec) : undefined;
    if (useCustomRange) {
      if (clipStartSec < 0 || clipEndSec <= clipStartSec) {
        setErrorMsg("End time must be greater than Start time.");
        return;
      }
      if (maxDur && clipEndSec > maxDur) {
        setErrorMsg(`End time exceeds video duration (${formatDuration(activeProject.duration_sec)}).`);
        return;
      }
    }
    try {
      await api.generateDubbedVideo(activeProject.id, {
        target_language: targetLanguage,
        tts_engine: "colab_indextts",
        bg_volume: bgVolume,
        tone_brief: toneBrief.trim() || undefined,
        include_subtitles: includeSubtitles,
        clip_start_sec: useCustomRange ? clipStartSec : undefined,
        clip_end_sec: useCustomRange ? clipEndSec : undefined,
        fast_separation: false,
        force_regenerate: forceRegenerate,
      });
      stopPolling();
      router.push("/library");
    } catch (err) {
      const msg = formatUiError(err, "Could not start video dubbing.");
      if (msg) setErrorMsg(msg);
    }
  }

  return (
    <AppShell>
      <div className="max-w-7xl mx-auto space-y-5">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            {activeProject && (
              <button
                type="button"
                onClick={() => {
                  stopPolling();
                  setActiveProject(null);
                  setJobStatus(null);
                }}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-700 bg-slate-800/70 hover:bg-slate-800 text-xs text-slate-200 transition"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Library
              </button>
            )}
            <div>
              <h1 className="text-xl font-bold text-slate-100">
                {activeProject ? activeProject.title : "Video Dubbing Studio"}
              </h1>
              <p className="text-xs text-slate-400">
                {activeProject
                  ? `${formatDuration(activeProject.duration_sec)} • Multi-speaker dubbing & timing sync`
                  : "Upload a video clip, choose your language and execution mode, and manage jobs in your library."}
              </p>
            </div>
          </div>

          {activeProject && jobStatus?.video_ready && (
            <div className="flex items-center gap-2">
              <Link
                href={`/studio/video/${activeProject.id}/edit`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 transition"
              >
                <Pencil className="w-3.5 h-3.5 text-sky-400" />
                Edit Dubbing
              </Link>
              <a
                href={api.getDubbedVideoUrl(activeProject.id, videoVersion, true)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition"
              >
                <Download className="w-3.5 h-3.5" />
                Download MP4
              </a>
            </div>
          )}
        </div>

        {!cloudAiReady && (
          <div className="border border-amber-800/70 bg-amber-950/30 rounded-xl p-4 flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-3">
              <Lock className="w-4 h-4 text-amber-400 shrink-0" />
              <span className="text-xs text-slate-200">
                Add your API keys in Settings to unlock Video Dubbing.
              </span>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition"
            >
              Configure Keys
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        )}

        {errorMsg && (
          <div className="px-4 py-2.5 rounded-lg border border-red-800 bg-red-950/40 text-xs text-red-200">
            {errorMsg}
          </div>
        )}

        {!activeProject ? (
          <div className="max-w-3xl mx-auto space-y-4">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <span className="text-xs font-mono text-slate-400">UPLOAD VIDEO FOR DUBBING OR TRANSCRIPTION</span>
              <Link href="/library" className="text-xs font-mono text-sky-400 hover:underline">
                View Library &rarr;
              </Link>
            </div>
            <form
              onSubmit={handleUpload}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f) {
                  const vErr = validateVideoFile(f);
                  if (vErr) setErrorMsg(vErr);
                  else {
                    setErrorMsg(null);
                    setSelectedFile(f);
                  }
                }
              }}
              className={`border rounded-xl p-5 space-y-4 transition ${
                dragOver ? "border-sky-500 bg-sky-950/20" : "border-slate-800 bg-[#111827]"
              }`}
            >
              <div className="text-xs font-mono font-semibold text-sky-400">UPLOAD VIDEO CLIP</div>
              <label className="block border border-dashed border-slate-700 hover:border-sky-600 rounded-lg p-6 text-center cursor-pointer bg-[#0b0f17]">
                <UploadCloud className="w-7 h-7 text-slate-400 mx-auto mb-2" />
                <div className="text-xs text-slate-200 font-medium truncate">
                  {selectedFile ? selectedFile.name : "Drop video here or click to browse"}
                </div>
                <div className="text-[11px] text-slate-500 mt-1">.mp4, .mov, .mkv, .webm &bull; Max 100 MB</div>
                <input
                  type="file"
                  accept=".mp4,.mov,.mkv,.webm,video/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      const vErr = validateVideoFile(f);
                      if (vErr) setErrorMsg(vErr);
                      else {
                        setErrorMsg(null);
                        setSelectedFile(f);
                      }
                    }
                  }}
                />
              </label>

              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Project Title (optional)</label>
                <input
                  type="text"
                  value={uploadTitle}
                  onChange={(e) => setUploadTitle(e.target.value)}
                  placeholder="e.g., Product Demo Clip"
                  className="w-full px-3 py-2 rounded-md bg-[#0b0f17] border border-slate-800 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                />
              </div>

              <button
                type="submit"
                disabled={!selectedFile || uploading}
                className="w-full py-2.5 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-xs font-semibold text-white transition"
              >
                {uploading ? "Uploading & Probing..." : "Upload Video"}
              </button>
            </form>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 items-start">
            <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-4">
              <div className="text-xs font-mono font-semibold text-sky-400">DUBBING SETUP</div>

              <StudioSelect
                label="Target Language"
                disabled={isRunning}
                value={targetLanguage}
                options={TARGET_LANGUAGES.map((l) => ({
                  value: l.code,
                  label: l.label,
                }))}
                onChange={(val) => setTargetLanguage(val as TargetLanguageOption)}
              />

              <div>
                <label className="block text-[10px] font-mono text-slate-400 mb-1">Execution Engine</label>
                <div
                  className={`rounded-lg p-2.5 space-y-2 border transition ${
                    voiceCloningReady
                      ? "border-emerald-500/40 bg-emerald-500/10"
                      : "border-red-500/40 bg-red-500/10"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span
                      className={`font-mono font-semibold ${
                        voiceCloningReady ? "text-emerald-300" : "text-red-300"
                      }`}
                    >
                      Colab GPU (IndexTTS-2.5)
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-mono border ${
                        voiceCloningReady
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                          : "border-red-500/40 bg-red-500/15 text-red-300"
                      }`}
                    >
                      {voiceCloningReady ? "Connected" : "Disconnected"}
                    </span>
                  </div>
                  {!voiceCloningReady && (
                    <p className="text-[11px] text-red-200 leading-snug">
                      Colab GPU not linked.{" "}
                      <Link href="/settings" className="underline font-medium">
                        Connect in Settings
                      </Link>
                    </p>
                  )}
                  <ColabSetupActions />
                </div>
              </div>

              <div>
                <label className="block text-[10px] font-mono text-slate-400 mb-1">Clip Range</label>
                <div className="grid grid-cols-2 gap-1.5 mb-2">
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => setUseCustomRange(false)}
                    className={`py-1.5 px-2 rounded-lg text-[11px] font-mono border transition ${
                      !useCustomRange
                        ? "border-sky-500 bg-sky-600/20 text-sky-200 font-semibold"
                        : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Full Video
                  </button>
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => {
                      setUseCustomRange(true);
                      const maxDur = Math.max(1, Math.floor(activeProject.duration_sec || 45));
                      setClipStartSec(0);
                      setClipEndSec(Math.min(45, maxDur));
                    }}
                    className={`py-1.5 px-2 rounded-lg text-[11px] font-mono border transition ${
                      useCustomRange
                        ? "border-sky-500 bg-sky-600/20 text-sky-200 font-semibold"
                        : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Custom Time Frame
                  </button>
                </div>
                {useCustomRange && (() => {
                  const maxDur = Math.max(1, Math.floor(activeProject.duration_sec || 600));
                  const startMin = Math.floor(clipStartSec / 60);
                  const startSecRem = clipStartSec % 60;
                  const endMin = Math.floor(clipEndSec / 60);
                  const endSecRem = clipEndSec % 60;
                  const updateStart = (m: number, s: number) => {
                    const clamped = Math.max(0, Math.min(maxDur - 1, Math.max(0, m) * 60 + Math.max(0, Math.min(59, s))));
                    setClipStartSec(clamped);
                    if (clipEndSec <= clamped) setClipEndSec(Math.min(maxDur, clamped + 1));
                  };
                  const updateEnd = (m: number, s: number) => {
                    const clamped = Math.max(clipStartSec + 1, Math.min(maxDur, Math.max(0, m) * 60 + Math.max(0, Math.min(59, s))));
                    setClipEndSec(clamped);
                  };
                  return (
                    <div className="border border-slate-800 bg-[#0b0f17] rounded-lg p-2.5 space-y-2">
                      <div className="grid grid-cols-2 gap-2.5">
                        <div>
                          <span className="block text-[10px] font-mono text-slate-400 mb-1">Start (Min : Sec)</span>
                          <div className="flex items-center gap-1">
                            <input
                              type="number"
                              aria-label="Start minutes"
                              min={0}
                              max={Math.floor(maxDur / 60)}
                              step={1}
                              disabled={isRunning}
                              value={startMin}
                              onChange={(e) => updateStart(Number(e.target.value || 0), startSecRem)}
                              className="w-full px-1.5 py-1 rounded bg-[#111827] border border-slate-700 text-xs font-mono text-slate-100 text-center"
                            />
                            <span className="text-slate-500 font-mono">:</span>
                            <input
                              type="number"
                              aria-label="Start seconds"
                              min={0}
                              max={59}
                              step={1}
                              disabled={isRunning}
                              value={startSecRem}
                              onChange={(e) => updateStart(startMin, Number(e.target.value || 0))}
                              className="w-full px-1.5 py-1 rounded bg-[#111827] border border-slate-700 text-xs font-mono text-slate-100 text-center"
                            />
                          </div>
                        </div>
                        <div>
                          <span className="block text-[10px] font-mono text-slate-400 mb-1">End (Min : Sec)</span>
                          <div className="flex items-center gap-1">
                            <input
                              type="number"
                              aria-label="End minutes"
                              min={0}
                              max={Math.floor(maxDur / 60)}
                              step={1}
                              disabled={isRunning}
                              value={endMin}
                              onChange={(e) => updateEnd(Number(e.target.value || 0), endSecRem)}
                              className="w-full px-1.5 py-1 rounded bg-[#111827] border border-slate-700 text-xs font-mono text-slate-100 text-center"
                            />
                            <span className="text-slate-500 font-mono">:</span>
                            <input
                              type="number"
                              aria-label="End seconds"
                              min={0}
                              max={59}
                              step={1}
                              disabled={isRunning}
                              value={endSecRem}
                              onChange={(e) => updateEnd(endMin, Number(e.target.value || 0))}
                              className="w-full px-1.5 py-1 rounded bg-[#111827] border border-slate-700 text-xs font-mono text-slate-100 text-center"
                            />
                          </div>
                        </div>
                      </div>
                      <div className="text-[10px] font-mono text-sky-300">
                        Selected: {formatDuration(Math.max(0, clipEndSec - clipStartSec))}
                      </div>
                    </div>
                  );
                })()}
              </div>

              <div className="space-y-2">
                <label className="flex items-center justify-between gap-2 text-xs text-slate-200 cursor-pointer">
                  <span>Subtitles</span>
                  <input
                    type="checkbox"
                    disabled={isRunning}
                    checked={includeSubtitles}
                    onChange={(e) => setIncludeSubtitles(e.target.checked)}
                    className="accent-sky-500 w-4 h-4"
                  />
                </label>
              </div>

              <div>
                <label className="block text-[10px] font-mono text-slate-400 mb-1">Style Brief (optional)</label>
                <input
                  type="text"
                  disabled={isRunning}
                  value={toneBrief}
                  onChange={(e) => setToneBrief(e.target.value)}
                  placeholder="e.g., Natural conversational dubbing"
                  className="w-full px-2.5 py-1.5 rounded-md bg-[#0b0f17] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                />
              </div>

              {isRunning && jobStatus && (
                <div className="border border-sky-800/60 bg-[#0b0f17] rounded-lg p-3 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="inline-flex items-center gap-1.5 text-sky-300 font-medium truncate">
                      <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                      <span className="truncate">{jobStatus.stage}</span>
                    </span>
                    <span className="font-mono text-sky-400 shrink-0">{jobStatus.percent}%</span>
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div className="h-full bg-sky-500 transition-all duration-300" style={{ width: `${jobStatus.percent}%` }} />
                  </div>
                </div>
              )}

              {jobStatus?.warning && (
                <div className="px-3 py-2 rounded-md border border-amber-800 bg-amber-950/35 text-[11px] text-amber-200">
                  {jobStatus.warning}
                </div>
              )}
              {jobStatus?.state === "failed" && jobStatus.error && (
                <div className="px-3 py-2 rounded-md border border-red-800 bg-red-950/40 text-xs text-red-200">
                  {jobStatus.error}
                </div>
              )}

              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!cloudAiReady || isRunning}
                  onClick={() => handleGenerateDub(false)}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 py-2.5 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-xs font-semibold text-white transition"
                >
                  <Wand2 className="w-3.5 h-3.5" />
                  {jobStatus?.video_ready ? "Update Dubbing" : "Generate Dubbed Video"}
                </button>
                {jobStatus?.video_ready && (
                  <button
                    type="button"
                    disabled={isRunning}
                    title="Force re-transcribe & re-dub"
                    onClick={() => handleGenerateDub(true)}
                    className="px-2.5 py-2.5 rounded-md border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 transition"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>

            <div className="lg:col-span-2 border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <span className="inline-flex items-center gap-2 text-xs font-mono font-semibold text-slate-200">
                  <Film className="w-4 h-4 text-sky-400" />
                  {jobStatus?.video_ready ? "DUBBED VIDEO PLAYER" : "SOURCE VIDEO PREVIEW"}
                </span>
                {Object.keys(jobStatus?.speaker_map || {}).length > 0 && (
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-400">
                    <Cpu className="w-3.5 h-3.5 text-emerald-400" />
                    {Object.entries(jobStatus!.speaker_map)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(" • ")}
                  </span>
                )}
              </div>

              <div className="bg-black rounded-lg overflow-hidden border border-slate-800 aspect-video max-w-xl max-h-[300px] mx-auto flex items-center justify-center">
                <video
                  key={`${activeProject.id}-${jobStatus?.video_ready ? "dub" : "src"}-${videoVersion}`}
                  controls
                  preload="metadata"
                  src={
                    jobStatus?.video_ready
                      ? api.getDubbedVideoUrl(activeProject.id, videoVersion)
                      : api.getSourceVideoUrl(activeProject.id)
                  }
                  className="w-full h-full object-contain"
                />
              </div>

              {jobStatus?.segments && jobStatus.segments.length > 0 && (
                <div className="text-[11px] font-mono text-slate-400 flex items-center justify-between">
                  <span>{jobStatus.segments.length} diarized speaker lines synced</span>
                  <Link href={`/studio/video/${activeProject.id}/edit`} className="text-sky-400 hover:underline">
                    Open Line-by-Line Editor &rarr;
                  </Link>
                </div>
              )}

              <div className="border-t border-slate-800 pt-4 space-y-3">
                <div className="flex items-center justify-between flex-wrap gap-2">
                  <div>
                    <h3 className="text-xs font-mono font-semibold text-slate-200">
                      TRANSCRIBE &amp; SUBTITLES (DEEPGRAM NOVA-3)
                    </h3>
                    <p className="text-[11px] text-slate-400">
                      Extract diarized transcript and download .srt, .vtt, or .txt without running Colab GPU.
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <select
                      value={transcribeLang}
                      onChange={(e) => setTranscribeLang(e.target.value)}
                      disabled={transcribing}
                      className="px-2 py-1.5 rounded-md bg-[#0b0f17] border border-slate-700 text-xs font-mono text-slate-200"
                    >
                      <option value="multi">Auto (Multi)</option>
                      <option value="en">English (en)</option>
                      <option value="es">Spanish (es)</option>
                      <option value="ja">Japanese (ja)</option>
                      <option value="zh">Chinese (zh)</option>
                      <option value="ar">Arabic (ar)</option>
                    </select>
                    <button
                      type="button"
                      disabled={transcribing || !cloudAiReady}
                      onClick={async () => {
                        setErrorMsg(null);
                        setTranscribing(true);
                        try {
                          const out = await api.transcribeVideoNova3(activeProject.id, true, transcribeLang);
                          setTranscriptOut(out);
                        } catch (err) {
                          const msg = formatUiError(err, "Transcription failed.");
                          if (msg) setErrorMsg(msg);
                        } finally {
                          setTranscribing(false);
                        }
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-xs font-medium text-white transition"
                    >
                      {transcribing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />}
                      {transcribing ? "Transcribing..." : "Transcribe Video"}
                    </button>
                  </div>
                </div>
                {transcriptOut && (
                  <div className="space-y-2 rounded-lg border border-slate-800 bg-[#0b0f17] p-3">
                    <div className="flex items-center justify-between flex-wrap gap-2">
                      <span className="text-[11px] font-mono text-emerald-300">
                        {transcriptOut.utterances.length} utterances extracted
                      </span>
                      <div className="flex items-center gap-1.5">
                        {(["srt", "vtt", "txt"] as const).map((fmt) => (
                          <a
                            key={fmt}
                            href={api.getVideoTranscriptDownloadUrl(activeProject.id, fmt)}
                            download
                            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-700 bg-slate-800 hover:bg-slate-700 text-[10px] font-mono text-slate-200 uppercase"
                          >
                            <Download className="w-2.5 h-2.5" />.{fmt}
                          </a>
                        ))}
                      </div>
                    </div>
                    <pre className="max-h-40 overflow-y-auto whitespace-pre-wrap text-[11px] font-mono text-slate-300 leading-relaxed">
                      {transcriptOut.txt || transcriptOut.transcript}
                    </pre>
                  </div>
                )}
              </div>

              {voiceCatalog.length > 0 && (
                <div className="border-t border-slate-800 pt-4 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-slate-200">
                      <Volume2 className="w-3.5 h-3.5 text-sky-400" />
                      VOICE &amp; ENGINE SHOWCASE
                    </span>
                    <span className="text-[11px] font-mono text-slate-400">
                      {modeBadgeLabel(ttsEngine)}
                    </span>
                  </div>
                  {(() => {
                    const activeCat = voiceCatalog.find((c) => c.id === ttsEngine) || voiceCatalog[0];
                    if (!activeCat) return null;
                    return (
                      <div className="space-y-2">
                        <p className="text-[11px] text-slate-400">{activeCat.tagline}</p>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-h-48 overflow-y-auto pr-1">
                          {activeCat.voices.map((v) => {
                            const isPlaying = playingVoiceId === v.id;
                            const isLoading = loadingVoiceId === v.id;
                            return (
                              <div
                                key={`${activeCat.id}:${v.id}`}
                                className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg border border-slate-800 bg-[#0b0f17]"
                              >
                                <div className="min-w-0">
                                  <div className="text-xs font-medium text-slate-200 truncate">{v.name}</div>
                                  <div className="text-[10px] text-slate-400 truncate">
                                    {v.gender} • {v.tone}
                                  </div>
                                </div>
                                <button
                                  type="button"
                                  onClick={() => toggleVoice(v.id)}
                                  className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-700 bg-slate-800 hover:bg-slate-700 text-[10px] font-mono text-sky-300 shrink-0 transition"
                                >
                                  {isLoading ? (
                                    <Loader2 className="w-2.5 h-2.5 animate-spin" />
                                  ) : isPlaying ? (
                                    <Square className="w-2.5 h-2.5 fill-current" />
                                  ) : (
                                    <Play className="w-2.5 h-2.5 fill-current" />
                                  )}
                                  {isLoading ? "Loading" : isPlaying ? "Stop" : "Play Demo"}
                                </button>
                              </div>
                            );
                          })}
                        </div>
                        {voicePreviewError && (
                          <p className="text-[11px] text-slate-300">{voicePreviewError}</p>
                        )}
                      </div>
                    );
                  })()}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
      <ConfirmDeleteModal
        open={Boolean(deleteTarget)}
        title={deleteTarget?.title || ""}
        itemLabel="video project"
        busy={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={confirmDeleteVideo}
      />
    </AppShell>
  );
}
