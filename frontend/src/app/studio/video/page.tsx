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
import {
  api,
  ApiError,
  DubTtsEngineOption,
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
  if (eng === "colab_indextts") return "Colab GPU";
  return "Deepgram";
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
  const [ttsEngine, setTtsEngine] = useState<DubTtsEngineOption>("cloud_deepgram");
  const [bgVolume, setBgVolume] = useState<number>(0.12);
  const [toneBrief, setToneBrief] = useState<string>("");
  const [includeSubtitles, setIncludeSubtitles] = useState<boolean>(true);
  const [useCustomRange, setUseCustomRange] = useState<boolean>(false);
  const [clipStartSec, setClipStartSec] = useState<number>(0);
  const [clipEndSec, setClipEndSec] = useState<number>(45);
  const [fastSeparation, setFastSeparation] = useState<boolean>(true);
  const [voiceCatalog, setVoiceCatalog] = useState<VoiceCatalogEngineOut[]>([]);
  const [playingDemoKey, setPlayingDemoKey] = useState<string | null>(null);
  const demoAudioRef = useRef<HTMLAudioElement | null>(null);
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
      setErrorMsg(err instanceof ApiError ? err.message : "Failed to load video library.");
      return [];
    } finally {
      setLoadingLibrary(false);
    }
  }, []);

  const startPolling = useCallback(
    (projectId: string) => {
      stopPolling();
      pollRef.current = setInterval(async () => {
        try {
          const st = await api.getVideoStatus(projectId);
          setJobStatus(st);
          if (st.state === "completed" || st.state === "failed") {
            stopPolling();
            if (st.state === "completed") {
              setVideoVersion(Date.now());
              loadLibrary();
            }
          }
        } catch {
          stopPolling();
        }
      }, 1500);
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
        setTtsEngine(st.tts_engine || "cloud_deepgram");
        setBgVolume(typeof st.bg_volume === "number" ? st.bg_volume : 0.12);
        if (st.state === "running") startPolling(proj.id);
      } catch (err) {
        setErrorMsg(err instanceof ApiError ? err.message : "Failed to open video project.");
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
                setTtsEngine(st.tts_engine || "cloud_deepgram");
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
        setErrorMsg(err instanceof ApiError ? err.message : "Failed to load video library.");
      });
    return () => {
      active = false;
      stopPolling();
      if (demoAudioRef.current) {
        demoAudioRef.current.pause();
        demoAudioRef.current = null;
      }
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

  function toggleVoiceDemo(engine: string, voiceId: string) {
    const key = `${engine}:${voiceId}`;
    if (playingDemoKey === key && demoAudioRef.current) {
      demoAudioRef.current.pause();
      demoAudioRef.current = null;
      setPlayingDemoKey(null);
      return;
    }
    if (demoAudioRef.current) {
      demoAudioRef.current.pause();
      demoAudioRef.current = null;
    }
    const audio = new Audio(api.getVoiceDemoUrl(engine, voiceId));
    demoAudioRef.current = audio;
    setPlayingDemoKey(key);
    audio.onended = () => setPlayingDemoKey(null);
    audio.onerror = () => setPlayingDemoKey(null);
    audio.play().catch(() => setPlayingDemoKey(null));
  }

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
      setErrorMsg(err instanceof ApiError ? err.message : "Video upload failed.");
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
      setErrorMsg(err instanceof ApiError ? err.message : "Delete failed.");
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
        tts_engine: ttsEngine,
        bg_volume: bgVolume,
        tone_brief: toneBrief.trim() || undefined,
        include_subtitles: includeSubtitles,
        clip_start_sec: useCustomRange ? clipStartSec : undefined,
        clip_end_sec: useCustomRange ? clipEndSec : undefined,
        fast_separation: ttsEngine === "cloud_deepgram" ? fastSeparation : false,
        force_regenerate: forceRegenerate,
      });
      stopPolling();
      router.push("/library");
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Could not start video dubbing.");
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
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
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

            <div className="lg:col-span-2 border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <span className="text-xs font-mono font-semibold text-slate-300">DRAFT VIDEO PROJECTS</span>
                <Link href="/library" className="text-xs font-mono text-sky-400 hover:text-sky-300 hover:underline">
                  View completed in Library &rarr;
                </Link>
              </div>
              {(() => {
                const draftVideos = projects.filter(
                  (p) => !p.video_ready && p.queue_status !== "completed"
                );
                if (loadingLibrary) {
                  return <div className="py-12 text-center text-xs text-slate-500 font-mono">Loading videos...</div>;
                }
                if (draftVideos.length === 0) {
                  return (
                    <div className="py-12 text-center text-xs text-slate-400 border border-white/10 rounded-xl bg-black/40">
                      No ungenerated videos waiting here. Upload a new video on the left, or view completed dubs in{" "}
                      <Link href="/library" className="text-sky-400 hover:underline">
                        Library
                      </Link>
                      .
                    </div>
                  );
                }
                return (
                  <div className="space-y-2.5">
                    {draftVideos.slice(0, 8).map((p) => (
                      <div
                        key={p.id}
                        className="border border-white/10 bg-black/40 rounded-xl px-4 py-3 flex items-center justify-between gap-3"
                      >
                        <div className="flex items-start gap-2.5 min-w-0 flex-1">
                          <Film className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
                          <div className="min-w-0 flex-1">
                            <div className="text-xs font-semibold text-white truncate">{p.title}</div>
                            <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                              {formatDuration(p.duration_sec)} &bull; Uploaded {new Date(p.created_at).toLocaleString()}
                            </div>
                          </div>
                        </div>
                        <div className="flex items-center gap-2 shrink-0">
                          <button
                            type="button"
                            onClick={() => openProject(p)}
                            className="px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-xs font-medium text-white transition"
                          >
                            Configure &amp; Dub
                          </button>
                          <button
                            type="button"
                            onClick={() => setDeleteTarget(p)}
                            aria-label="Delete project"
                            className="p-1.5 rounded-lg border border-white/10 hover:border-red-500/50 text-slate-400 hover:text-red-300 transition"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                );
              })()}
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 items-start">
            <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-4">
              <div className="text-xs font-mono font-semibold text-sky-400">DUBBING SETUP</div>

              <div>
                <label className="block text-[10px] font-mono text-slate-400 mb-1">Target Language</label>
                <select
                  disabled={isRunning}
                  value={targetLanguage}
                  onChange={(e) => setTargetLanguage(e.target.value as TargetLanguageOption)}
                  className="w-full px-2.5 py-1.5 rounded-md bg-[#0b0f17] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                >
                  {TARGET_LANGUAGES.map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[10px] font-mono text-slate-400 mb-1">Execution Mode &amp; Voices</label>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => setTtsEngine("cloud_deepgram")}
                    className={`py-2 px-2 rounded-lg text-[11px] font-mono border transition ${
                      ttsEngine === "cloud_deepgram"
                        ? "border-sky-500 bg-sky-600/20 text-sky-200 font-semibold"
                        : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Deepgram
                  </button>
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => setTtsEngine("colab_indextts")}
                    className={`py-2 px-2 rounded-lg text-[11px] font-mono border transition ${
                      ttsEngine === "colab_indextts"
                        ? "border-amber-500 bg-amber-600/20 text-amber-200 font-semibold"
                        : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Colab GPU
                  </button>
                </div>
                {ttsEngine === "colab_indextts" && (
                  <div className="mt-2.5 space-y-2 border border-slate-800 bg-[#0b0f17] rounded-lg p-3">
                    {!voiceCloningReady && (
                      <p className="text-[11px] text-amber-300">
                        Colab GPU not linked yet.{" "}
                        <Link href="/settings" className="underline">
                          Paste your Cloud GPU Connection URL in Settings
                        </Link>
                        .
                      </p>
                    )}
                    <ColabSetupActions />
                  </div>
                )}
                {ttsEngine !== "colab_indextts" && targetLanguage !== "EN" && (
                  <p className="text-[11px] text-amber-300 mt-1.5">
                    Selected mode is optimized for English. Use Google Colab GPU for native {targetLanguage} dubbing.
                  </p>
                )}
              </div>

              <div>
                <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mb-1">
                  <span>Background Audio Mix</span>
                  <span className="text-sky-300">{Math.round(bgVolume * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.25}
                  step={0.01}
                  disabled={isRunning}
                  value={bgVolume}
                  onChange={(e) => setBgVolume(Number(e.target.value))}
                  className="w-full accent-sky-500"
                />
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
                  <span>Include Subtitles (max 2 lines)</span>
                  <input
                    type="checkbox"
                    disabled={isRunning}
                    checked={includeSubtitles}
                    onChange={(e) => setIncludeSubtitles(e.target.checked)}
                    className="accent-sky-500 w-4 h-4"
                  />
                </label>
                {ttsEngine === "cloud_deepgram" && (
                  <label className="flex items-center justify-between gap-2 text-xs text-slate-200 cursor-pointer">
                    <span>Fast Vocal Ducking (10x faster)</span>
                    <input
                      type="checkbox"
                      disabled={isRunning}
                      checked={fastSeparation}
                      onChange={(e) => setFastSeparation(e.target.checked)}
                      className="accent-sky-500 w-4 h-4"
                    />
                  </label>
                )}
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
                            const demoKey = `${activeCat.id}:${v.id}`;
                            const isPlaying = playingDemoKey === demoKey;
                            return (
                              <div
                                key={demoKey}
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
                                  onClick={() => toggleVoiceDemo(activeCat.id, v.id)}
                                  className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-700 bg-slate-800 hover:bg-slate-700 text-[10px] font-mono text-sky-300 shrink-0 transition"
                                >
                                  {isPlaying ? <Square className="w-2.5 h-2.5" /> : <Play className="w-2.5 h-2.5" />}
                                  {isPlaying ? "Stop" : "Play Demo"}
                                </button>
                              </div>
                            );
                          })}
                        </div>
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
