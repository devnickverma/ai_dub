"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  ArrowRight,
  Cpu,
  Download,
  Film,
  Loader2,
  Lock,
  Pencil,
  RefreshCw,
  Trash2,
  UploadCloud,
  Wand2,
} from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import {
  api,
  ApiError,
  DubTtsEngineOption,
  isVerifiedGmail,
  ProjectShareOut,
  TargetLanguageOption,
  VideoJobStatusOut,
  VideoProjectSummaryOut,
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

export default function VideoDubbingStudioPage() {
  const { user, cloudAiReady, voiceCloningReady } = useAuth();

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
  const [videoVersion, setVideoVersion] = useState<number>(() => Date.now());
  const [shares, setShares] = useState<ProjectShareOut[]>([]);
  const [shareEmail, setShareEmail] = useState("");
  const [sharePerm, setSharePerm] = useState<"viewer" | "editor">("viewer");
  const [shareMsg, setShareMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [sharing, setSharing] = useState(false);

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
        api.listProjectShares(proj.id).then(setShares).catch(() => setShares([]));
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
    };
  }, [startPolling, stopPolling]);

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

  async function handleGenerateDub(forceRegenerate = false) {
    if (!activeProject || isRunning) return;
    setErrorMsg(null);
    try {
      const st = await api.generateDubbedVideo(activeProject.id, {
        target_language: targetLanguage,
        tts_engine: ttsEngine,
        bg_volume: bgVolume,
        tone_brief: toneBrief.trim() || undefined,
        force_regenerate: forceRegenerate,
      });
      setJobStatus(st);
      startPolling(activeProject.id);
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
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-slate-700 bg-slate-800/70 hover:bg-slate-800 text-xs text-slate-200 transition"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Library
              </button>
            )}
            <div>
              <h1 className="text-xl font-bold text-slate-100">
                {activeProject ? activeProject.title : "AI Video Dubbing Studio"}
              </h1>
              <p className="text-xs text-slate-400">
                {activeProject
                  ? `${formatDuration(activeProject.duration_sec)} • Deepgram Nova-3 Diarization + Gemini Adaptation`
                  : "Upload a video clip, pick your target language & voice engine, and generate a synced dubbed MP4."}
              </p>
            </div>
          </div>

          {activeProject && jobStatus?.video_ready && (
            <div className="flex items-center gap-2">
              <Link
                href={`/studio/video/${activeProject.id}/edit`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-700 bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 transition"
              >
                <Pencil className="w-3.5 h-3.5 text-sky-400" />
                Edit Dubbing
              </Link>
              <a
                href={api.getDubbedVideoUrl(activeProject.id, videoVersion, true)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition"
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
                Save your Gemini and Deepgram API keys in the BYOK Vault to unlock Video Dubbing.
              </span>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition"
            >
              Go to BYOK Vault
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
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono font-semibold text-slate-300">YOUR VIDEO PROJECTS</span>
                <span className="text-[11px] font-mono text-slate-500">{projects.length} total</span>
              </div>
              {loadingLibrary ? (
                <div className="py-12 text-center text-xs text-slate-500 font-mono">Loading videos...</div>
              ) : projects.length === 0 ? (
                <div className="py-12 text-center text-xs text-slate-500">
                  No videos uploaded yet. Upload an MP4 on the left to start dubbing.
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {projects.map((p) => (
                    <div
                      key={p.id}
                      className="border border-slate-800 bg-[#0b0f17] rounded-lg p-3.5 flex flex-col justify-between gap-3"
                    >
                      <div className="flex items-start gap-2.5">
                        <Film className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-semibold text-slate-100 truncate">{p.title}</div>
                          <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                            {formatDuration(p.duration_sec)} &bull; {p.segment_count} lines
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <button
                          type="button"
                          onClick={() => openProject(p)}
                          className="flex-1 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 transition"
                        >
                          {p.video_ready ? "Open Dubbed Video" : "Open & Dub"}
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(p.id)}
                          aria-label="Delete project"
                          className="p-1.5 rounded border border-slate-800 hover:border-red-800 text-slate-400 hover:text-red-300 transition"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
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
                <label className="block text-[10px] font-mono text-slate-400 mb-1">Execution Mode &amp; TTS Engine</label>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => setTtsEngine("cloud_deepgram")}
                    className={`py-2 px-2 rounded text-[11px] font-mono border transition ${
                      ttsEngine === "cloud_deepgram"
                        ? "border-sky-500 bg-sky-600/20 text-sky-200 font-semibold"
                        : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Local CPU (Pocket TTS) / Cloud
                  </button>
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => setTtsEngine("colab_indextts")}
                    className={`py-2 px-2 rounded text-[11px] font-mono border transition ${
                      ttsEngine === "colab_indextts"
                        ? "border-amber-500 bg-amber-600/20 text-amber-200 font-semibold"
                        : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Google Colab GPU (Direct Upload URL)
                  </button>
                </div>
                {ttsEngine === "colab_indextts" && !voiceCloningReady && (
                  <p className="text-[11px] text-amber-300 mt-1.5">
                    Worker not connected.{" "}
                    <Link href="/settings" className="underline">
                      Connect Colab GPU Worker in Settings
                    </Link>
                    .
                  </p>
                )}
                {ttsEngine === "cloud_deepgram" && targetLanguage !== "EN" && (
                  <p className="text-[11px] text-amber-300 mt-1.5">
                    Deepgram Flux is English-only. Use Colab IndexTTS-2.5 for native {targetLanguage} & voice cloning.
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

              <div className="bg-black rounded-lg overflow-hidden border border-slate-800 aspect-video flex items-center justify-center">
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

              {/* Share Project (OTP + @gmail.com gated) */}
              <div className="border-t border-slate-800 pt-4 space-y-2.5">
                <div className="flex items-center justify-between flex-wrap gap-2">
                  <span className="text-[11px] font-mono font-semibold text-slate-300 uppercase tracking-wider">
                    Share Project (@gmail.com)
                  </span>
                  {!user?.is_email_verified && (
                    <Link href="/settings" className="text-[11px] font-mono text-amber-300 hover:underline">
                      Verify your Gmail OTP in Settings to share &rarr;
                    </Link>
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  <input
                    type="email"
                    value={shareEmail}
                    onChange={(e) => setShareEmail(e.target.value)}
                    placeholder="collaborator@gmail.com"
                    disabled={!user?.is_email_verified || sharing}
                    className="flex-1 min-w-[180px] bg-[#0b0f17] border border-slate-700 rounded-md px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-sky-500 disabled:opacity-50"
                  />
                  <select
                    value={sharePerm}
                    onChange={(e) => setSharePerm(e.target.value as "viewer" | "editor")}
                    disabled={!user?.is_email_verified || sharing}
                    className="bg-[#0b0f17] border border-slate-700 rounded-md px-2 py-1.5 text-xs text-slate-200 disabled:opacity-50"
                  >
                    <option value="viewer">Viewer</option>
                    <option value="editor">Editor</option>
                  </select>
                  <button
                    type="button"
                    disabled={!user?.is_email_verified || sharing}
                    onClick={async () => {
                      setShareMsg(null);
                      if (!isVerifiedGmail(shareEmail)) {
                        setShareMsg({ type: "err", text: "Only @gmail.com recipient emails are allowed." });
                        return;
                      }
                      setSharing(true);
                      try {
                        const created = await api.shareProject(activeProject.id, {
                          recipient_email: shareEmail.trim().toLowerCase(),
                          permission: sharePerm,
                        });
                        setShares((prev) => [...prev.filter((s) => s.id !== created.id), created]);
                        setShareEmail("");
                        setShareMsg({ type: "ok", text: `Shared with ${created.recipient_email} (${created.permission}).` });
                      } catch (err) {
                        setShareMsg({ type: "err", text: err instanceof ApiError ? err.message : "Share failed." });
                      } finally {
                        setSharing(false);
                      }
                    }}
                    className="px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-xs font-semibold text-white transition"
                  >
                    {sharing ? "Sharing..." : "Share"}
                  </button>
                </div>
                {shareMsg && (
                  <p className={`text-[11px] ${shareMsg.type === "ok" ? "text-emerald-300" : "text-red-300"}`}>
                    {shareMsg.text}
                  </p>
                )}
                {shares.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {shares.map((s) => (
                      <span
                        key={s.id}
                        className="px-2 py-0.5 rounded bg-[#0b0f17] border border-slate-800 text-[11px] font-mono text-slate-300"
                      >
                        {s.recipient_email} ({s.permission})
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </AppShell>
  );
}
