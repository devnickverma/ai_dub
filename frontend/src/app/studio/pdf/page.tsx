"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileText,
  Loader2,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
  UploadCloud,
  Volume2,
} from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { PdfCanvasViewer } from "@/components/pdf-canvas-viewer";
import {
  api,
  ApiError,
  PdfPageOut,
  PdfProjectDetailOut,
  PdfProjectSummaryOut,
  PdfVoicesOut,
} from "@/lib/api";

type EngineMode = "gemini_flash" | "gemini_lite" | "deepgram_flux";

const STYLE_PRESETS = [
  "warm, clear, engaging audiobook narrator",
  "calm, scholarly documentary voice",
  "dramatic, expressive storytelling tone",
  "upbeat, conversational podcast host",
];

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export default function PdfStudioPage() {
  const { cloudAiReady } = useAuth();

  // Library & upload state
  const [projects, setProjects] = useState<PdfProjectSummaryOut[]>([]);
  const [loadingLibrary, setLoadingLibrary] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [uploadTitle, setUploadTitle] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);

  // Active reader state
  const [activeProject, setActiveProject] = useState<PdfProjectDetailOut | null>(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [pageData, setPageData] = useState<PdfPageOut | null>(null);
  const [loadingPage, setLoadingPage] = useState(false);

  // Voice & narration controls
  const [voices, setVoices] = useState<PdfVoicesOut | null>(null);
  const [engineMode, setEngineMode] = useState<EngineMode>("gemini_flash");
  const [voiceId, setVoiceId] = useState<string>("Kore");
  const [emotionStyle, setEmotionStyle] = useState<string>(STYLE_PRESETS[0]);
  const [emotionalCues, setEmotionalCues] = useState<boolean>(true);
  const [expressivity, setExpressivity] = useState<number>(0);

  // Script & raw text
  const [scriptDraft, setScriptDraft] = useState<string>("");
  const [scriptDirty, setScriptDirty] = useState<boolean>(false);
  const [showRawText, setShowRawText] = useState<boolean>(false);
  const [preparingScript, setPreparingScript] = useState<boolean>(false);
  const [savingScript, setSavingScript] = useState<boolean>(false);
  const [generatingAudio, setGeneratingAudio] = useState<boolean>(false);

  // Audio playback & prefetch
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [audioSrc, setAudioSrc] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);
  const [playbackRate, setPlaybackRate] = useState<number>(1.0);
  const [autoAdvance, setAutoAdvance] = useState<boolean>(true);
  const [prefetchEnabled, setPrefetchEnabled] = useState<boolean>(true);
  const [prefetchingPage, setPrefetchingPage] = useState<number | null>(null);
  const prefetchedPagesRef = useRef<Set<string>>(new Set());

  const loadLibrary = useCallback(async () => {
    try {
      const [projList, voiceList] = await Promise.all([
        api.listPdfProjects(),
        api.getPdfVoices(),
      ]);
      setProjects(projList);
      setVoices(voiceList);
      if (voiceList.preferred_tts_provider === "deepgram_flux") {
        setEngineMode("deepgram_flux");
        setVoiceId(voiceList.deepgram_voices[0]?.id || "flux-haley-en");
      } else {
        setEngineMode("gemini_flash");
        setVoiceId(voiceList.gemini_voices[0]?.id || "Kore");
      }
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "Failed to load PDF library.");
    } finally {
      setLoadingLibrary(false);
    }
  }, []);

  useEffect(() => {
    if (!cloudAiReady) return;
    let cancelled = false;
    async function init() {
      if (!cancelled) {
        await loadLibrary();
      }
    }
    init();
    return () => {
      cancelled = true;
    };
  }, [cloudAiReady, loadLibrary]);

  const activeVoiceOptions = useMemo(() => {
    if (!voices) return [];
    return engineMode === "deepgram_flux" ? voices.deepgram_voices : voices.gemini_voices;
  }, [voices, engineMode]);

  const effectiveVoiceId = useMemo(() => {
    if (activeVoiceOptions.length === 0) return voiceId;
    return activeVoiceOptions.some((v) => v.id === voiceId) ? voiceId : activeVoiceOptions[0].id;
  }, [activeVoiceOptions, voiceId]);

  function handleEngineChange(nextMode: EngineMode) {
    setEngineMode(nextMode);
    if (voices) {
      const pool = nextMode === "deepgram_flux" ? voices.deepgram_voices : voices.gemini_voices;
      if (pool.length > 0 && !pool.some((v) => v.id === voiceId)) {
        setVoiceId(pool[0].id);
      }
    }
  }

  const loadPage = useCallback(async (projectId: string, targetPage: number) => {
    setLoadingPage(true);
    setBannerError(null);
    setIsPlaying(false);
    setCurrentTime(0);
    try {
      const pg = await api.getPdfPage(projectId, targetPage);
      setPageData(pg);
      setScriptDraft(pg.narration_script || pg.raw_text || "");
      setScriptDirty(false);
      if (pg.emotion_style) setEmotionStyle(pg.emotion_style);
      if (pg.voice_id) setVoiceId(pg.voice_id);
      setAudioSrc(pg.audio_url ? `${pg.audio_url}?t=${Date.now()}` : null);
      setDuration(pg.duration_sec || 0);
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "Failed to load page.");
    } finally {
      setLoadingPage(false);
    }
  }, []);

  async function openProject(projectId: string) {
    setBannerError(null);
    try {
      const detail = await api.getPdfProject(projectId);
      setActiveProject(detail);
      setPageNumber(1);
      prefetchedPagesRef.current.clear();
      await loadPage(projectId, 1);
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "Failed to open project.");
    }
  }

  async function handlePageChange(nextPage: number) {
    if (!activeProject) return;
    const clamped = Math.max(1, Math.min(activeProject.page_count, nextPage));
    setPageNumber(clamped);
    await loadPage(activeProject.id, clamped);
  }

  async function handleUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedFile) return;
    if (!selectedFile.name.toLowerCase().endsWith(".pdf")) {
      setBannerError("Please choose a valid .pdf file.");
      return;
    }
    if (selectedFile.size > 25 * 1024 * 1024) {
      setBannerError("PDF exceeds the 25 MB limit.");
      return;
    }
    setUploading(true);
    setBannerError(null);
    try {
      const created = await api.uploadPdfProject(selectedFile, uploadTitle);
      setSelectedFile(null);
      setUploadTitle("");
      await loadLibrary();
      await openProject(created.id);
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "PDF upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleDeleteProject(projectId: string) {
    setBannerError(null);
    try {
      await api.deletePdfProject(projectId);
      if (activeProject?.id === projectId) {
        setActiveProject(null);
        setPageData(null);
      }
      await loadLibrary();
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "Delete failed.");
    }
  }

  async function handlePrepareScript() {
    if (!activeProject) return;
    setPreparingScript(true);
    setBannerError(null);
    try {
      const updated = await api.preparePdfPageScript(activeProject.id, pageNumber, {
        emotional_cues: engineMode !== "deepgram_flux" && emotionalCues,
        tone_hint: emotionStyle,
      });
      setPageData(updated);
      setScriptDraft(updated.narration_script || "");
      setScriptDirty(false);
      if (updated.emotion_style) setEmotionStyle(updated.emotion_style);
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "Script preparation failed.");
    } finally {
      setPreparingScript(false);
    }
  }

  async function handleSaveScript(invalidateAudio = false) {
    if (!activeProject || !scriptDraft.trim()) return;
    setSavingScript(true);
    setBannerError(null);
    try {
      const updated = await api.updatePdfPageScript(activeProject.id, pageNumber, {
        narration_script: scriptDraft.trim(),
        emotion_style: emotionStyle,
        voice_id: voiceId,
        invalidate_audio: invalidateAudio,
      });
      setPageData(updated);
      setScriptDirty(false);
      if (invalidateAudio) setAudioSrc(null);
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "Failed to save script.");
    } finally {
      setSavingScript(false);
    }
  }

  const triggerPrefetchNextPage = useCallback(
    async (project: PdfProjectDetailOut, currentPg: number) => {
      if (!prefetchEnabled) return;
      const nextPg = currentPg + 1;
      if (nextPg > project.page_count) return;
      const cacheKey = `${project.id}:${nextPg}`;
      if (prefetchedPagesRef.current.has(cacheKey)) return;
      const alreadyCached = project.pages.some((p) => p.page_number === nextPg && p.has_audio);
      if (alreadyCached) {
        prefetchedPagesRef.current.add(cacheKey);
        return;
      }

      prefetchedPagesRef.current.add(cacheKey);
      setPrefetchingPage(nextPg);
      try {
        await api.narratePdfPage(project.id, nextPg, {
          provider: engineMode === "deepgram_flux" ? "deepgram_flux" : "gemini_tts",
          model: engineMode === "gemini_lite" ? "gemini-3.8-flash-lite-tts" : "gemini-3.8-flash-tts",
          voice_id: voiceId,
          emotion_style: emotionStyle,
          expressivity: engineMode === "deepgram_flux" ? expressivity : undefined,
          emotional_cues: engineMode !== "deepgram_flux" && emotionalCues,
        });
        const refreshed = await api.getPdfProject(project.id);
        setActiveProject(refreshed);
      } catch {
        // Prefetch failures must never interrupt active playback
      } finally {
        setPrefetchingPage((prev) => (prev === nextPg ? null : prev));
      }
    },
    [prefetchEnabled, engineMode, voiceId, emotionStyle, expressivity, emotionalCues]
  );

  async function handleGenerateAndPlay(forceRegenerate = false) {
    if (!activeProject) return;
    setGeneratingAudio(true);
    setBannerError(null);
    try {
      if (scriptDirty && scriptDraft.trim()) {
        await api.updatePdfPageScript(activeProject.id, pageNumber, {
          narration_script: scriptDraft.trim(),
          emotion_style: emotionStyle,
          voice_id: voiceId,
          invalidate_audio: forceRegenerate,
        });
        setScriptDirty(false);
      }

      const updated = await api.narratePdfPage(activeProject.id, pageNumber, {
        provider: engineMode === "deepgram_flux" ? "deepgram_flux" : "gemini_tts",
        model: engineMode === "gemini_lite" ? "gemini-3.8-flash-lite-tts" : "gemini-3.8-flash-tts",
        voice_id: voiceId,
        emotion_style: emotionStyle,
        expressivity: engineMode === "deepgram_flux" ? expressivity : undefined,
        emotional_cues: engineMode !== "deepgram_flux" && emotionalCues,
        force_regenerate: forceRegenerate,
      });

      setPageData(updated);
      if (updated.narration_script) setScriptDraft(updated.narration_script);
      setDuration(updated.duration_sec || 0);

      const url = updated.audio_url ? `${updated.audio_url}?t=${Date.now()}` : null;
      setAudioSrc(url);

      // Refresh project cache summary
      api.getPdfProject(activeProject.id).then(setActiveProject).catch(() => {});

      if (url && audioRef.current) {
        audioRef.current.src = url;
        audioRef.current.playbackRate = playbackRate;
        await audioRef.current.play();
        setIsPlaying(true);
      }

      // Kick off silent next-page prefetch
      triggerPrefetchNextPage(activeProject, pageNumber);
    } catch (err) {
      setBannerError(err instanceof ApiError ? err.message : "Audio synthesis failed.");
    } finally {
      setGeneratingAudio(false);
    }
  }

  function togglePlayPause() {
    const audio = audioRef.current;
    if (!audio || !audioSrc) {
      handleGenerateAndPlay(false);
      return;
    }
    if (audio.paused) {
      audio.playbackRate = playbackRate;
      audio.play().then(() => setIsPlaying(true)).catch(() => {});
      if (activeProject) triggerPrefetchNextPage(activeProject, pageNumber);
    } else {
      audio.pause();
      setIsPlaying(false);
    }
  }

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  async function handleAudioEnded() {
    setIsPlaying(false);
    if (!autoAdvance || !activeProject) return;
    if (pageNumber < activeProject.page_count) {
      const nextPg = pageNumber + 1;
      setPageNumber(nextPg);
      setLoadingPage(true);
      try {
        const pg = await api.getPdfPage(activeProject.id, nextPg);
        setPageData(pg);
        setScriptDraft(pg.narration_script || pg.raw_text || "");
        setScriptDirty(false);
        setDuration(pg.duration_sec || 0);
        if (pg.audio_url && audioRef.current) {
          const url = `${pg.audio_url}?t=${Date.now()}`;
          setAudioSrc(url);
          audioRef.current.src = url;
          audioRef.current.playbackRate = playbackRate;
          await audioRef.current.play();
          setIsPlaying(true);
          triggerPrefetchNextPage(activeProject, nextPg);
        } else {
          setAudioSrc(null);
        }
      } finally {
        setLoadingPage(false);
      }
    }
  }

  return (
    <AppShell>
      <div className="max-w-7xl mx-auto space-y-5">
        {/* Header */}
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            {activeProject && (
              <button
                type="button"
                onClick={() => {
                  setActiveProject(null);
                  setPageData(null);
                  setAudioSrc(null);
                  setIsPlaying(false);
                  loadLibrary();
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-xs text-slate-200 transition"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Library
              </button>
            )}
            <div>
              <h1 className="text-xl font-bold text-slate-100">
                {activeProject ? activeProject.title : "Split-Screen PDF Narration Reader"}
              </h1>
              <p className="text-xs text-slate-400 mt-0.5">
                {activeProject
                  ? `Page ${pageNumber} of ${activeProject.page_count} • ${activeProject.generated_pages_count} / ${activeProject.page_count} pages cached`
                  : "PDF.js client-side canvas + lazy PyMuPDF extraction + Gemini 3.5 script prep + Gemini 3.8 / Deepgram Flux TTS"}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {prefetchingPage !== null && (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono bg-sky-950/60 text-sky-300 border border-sky-800/70">
                <Loader2 className="w-3 h-3 animate-spin" />
                Prefetching Page {prefetchingPage}...
              </span>
            )}
            {activeProject && pageData && (
              <span
                className={`px-2.5 py-1 rounded text-[11px] font-mono border ${
                  pageData.audio_url
                    ? "bg-emerald-950/50 text-emerald-300 border-emerald-700/60"
                    : pageData.status === "script_ready"
                    ? "bg-amber-950/50 text-amber-300 border-amber-700/60"
                    : "bg-slate-800 text-slate-300 border-slate-700"
                }`}
              >
                {pageData.audio_url
                  ? "AUDIO CACHED"
                  : pageData.status === "script_ready"
                  ? "SCRIPT READY"
                  : "EXTRACTED"}
              </span>
            )}
          </div>
        </div>

        {bannerError && (
          <div className="border border-red-800/80 bg-red-950/40 text-red-200 rounded-lg px-4 py-2.5 text-xs flex items-center justify-between">
            <span>{bannerError}</span>
            <button type="button" onClick={() => setBannerError(null)} className="text-red-300 hover:text-white font-mono">
              Dismiss
            </button>
          </div>
        )}

        {!cloudAiReady ? (
          <div className="border border-amber-800/70 bg-amber-950/30 rounded-xl p-6 flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-3">
              <Lock className="w-5 h-5 text-amber-400 shrink-0" />
              <div className="text-xs text-slate-200">
                <strong>Locked:</strong> Save your Gemini and Deepgram API keys in the BYOK Vault to unlock PDF Narration.
              </div>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition"
            >
              Go to BYOK Vault
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        ) : !activeProject ? (
          /* LIBRARY & UPLOAD VIEW */
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Upload Card */}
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
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) setSelectedFile(dropped);
              }}
              className={`border rounded-xl p-5 bg-[#111827] space-y-4 transition ${
                dragOver ? "border-emerald-500 bg-emerald-950/20" : "border-slate-800"
              }`}
            >
              <div className="flex items-center gap-2 text-xs font-mono text-emerald-400">
                <UploadCloud className="w-4 h-4" />
                UPLOAD PDF DOCUMENT
              </div>

              <label className="block border border-dashed border-slate-700 hover:border-emerald-600 rounded-lg p-6 text-center cursor-pointer bg-[#0b0f17] transition">
                <input
                  type="file"
                  accept="application/pdf,.pdf"
                  className="hidden"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
                <FileText className="w-7 h-7 text-slate-400 mx-auto mb-2" />
                <p className="text-xs text-slate-200 font-medium">
                  {selectedFile ? selectedFile.name : "Drop PDF here or click to browse"}
                </p>
                <p className="text-[11px] text-slate-500 mt-1">
                  .pdf up to 25 MB &bull; Lazy page-by-page extraction
                </p>
              </label>

              <div>
                <label className="block text-[11px] font-mono text-slate-400 mb-1">
                  Optional Title
                </label>
                <input
                  type="text"
                  value={uploadTitle}
                  onChange={(e) => setUploadTitle(e.target.value)}
                  placeholder="e.g. Designing Data-Intensive Applications"
                  className="w-full px-3 py-2 rounded-md bg-[#0b0f17] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-emerald-500"
                />
              </div>

              <button
                type="submit"
                disabled={!selectedFile || uploading}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white text-xs font-semibold transition"
              >
                {uploading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <UploadCloud className="w-3.5 h-3.5" />}
                {uploading ? "Uploading PDF..." : "Upload & Open Reader"}
              </button>
            </form>

            {/* Project Library */}
            <div className="lg:col-span-2 border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div className="text-xs font-mono text-slate-400">YOUR PDF LIBRARY</div>
                <span className="text-[11px] font-mono text-slate-500">{projects.length} documents</span>
              </div>

              {loadingLibrary ? (
                <div className="py-12 flex items-center justify-center gap-2 text-xs text-slate-400">
                  <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                  Loading PDF projects...
                </div>
              ) : projects.length === 0 ? (
                <div className="py-12 text-center space-y-2 border border-slate-800/80 rounded-lg bg-[#0b0f17]">
                  <BookOpen className="w-7 h-7 text-slate-500 mx-auto" />
                  <p className="text-xs text-slate-300">No PDFs uploaded yet.</p>
                  <p className="text-[11px] text-slate-500">Upload a PDF on the left to launch the split-screen reader.</p>
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {projects.map((p) => (
                    <div
                      key={p.id}
                      className="border border-slate-800 bg-[#0b0f17] rounded-lg p-4 flex flex-col justify-between gap-3"
                    >
                      <div className="space-y-1">
                        <h3 className="text-sm font-semibold text-slate-100 line-clamp-1">{p.title}</h3>
                        <p className="text-[11px] font-mono text-slate-400">
                          {p.page_count} pages &bull; {p.generated_pages_count} / {p.page_count} audio cached
                        </p>
                      </div>
                      <div className="flex items-center justify-between gap-2 pt-1">
                        <button
                          type="button"
                          onClick={() => openProject(p.id)}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium transition"
                        >
                          <BookOpen className="w-3.5 h-3.5" />
                          Open Reader
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteProject(p.id)}
                          className="p-1.5 rounded border border-slate-800 hover:border-red-800 hover:bg-red-950/40 text-slate-400 hover:text-red-300 transition"
                          title="Delete project"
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
          /* SPLIT-SCREEN READER WORKSPACE */
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
            {/* LEFT PANE: PDF.js Canvas */}
            <PdfCanvasViewer
              projectId={activeProject.id}
              pageNumber={pageNumber}
              pageCount={activeProject.page_count}
              onPageChange={handlePageChange}
            />

            {/* RIGHT PANE: Narration Console */}
            <div className="border border-slate-800 bg-[#111827] rounded-xl flex flex-col overflow-hidden">
              {/* Engine & Voice Controls */}
              <div className="p-4 border-b border-slate-800 space-y-3 bg-[#0d1320]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-mono text-emerald-400">NARRATION ENGINE</span>
                  <div className="inline-flex rounded-md border border-slate-700 bg-[#0b0f17] p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => handleEngineChange("gemini_flash")}
                      className={`px-2.5 py-1 rounded transition ${
                        engineMode === "gemini_flash"
                          ? "bg-emerald-600 text-white font-medium"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Gemini 3.8 Flash
                    </button>
                    <button
                      type="button"
                      onClick={() => handleEngineChange("gemini_lite")}
                      className={`px-2.5 py-1 rounded transition ${
                        engineMode === "gemini_lite"
                          ? "bg-emerald-600 text-white font-medium"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Gemini 3.8 Lite
                    </button>
                    <button
                      type="button"
                      onClick={() => handleEngineChange("deepgram_flux")}
                      className={`px-2.5 py-1 rounded transition ${
                        engineMode === "deepgram_flux"
                          ? "bg-sky-600 text-white font-medium"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Deepgram Flux
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] font-mono text-slate-400 mb-1">Voice</label>
                    <select
                      value={effectiveVoiceId}
                      onChange={(e) => setVoiceId(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-md bg-[#0b0f17] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-emerald-500"
                    >
                      {activeVoiceOptions.map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.name} — {v.trait}
                        </option>
                      ))}
                    </select>
                  </div>

                  {engineMode === "deepgram_flux" ? (
                    <div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-1">
                        <span>Expressivity Dial</span>
                        <span className="text-sky-300">{expressivity > 0 ? `+${expressivity}` : expressivity}</span>
                      </div>
                      <input
                        type="range"
                        min={-2}
                        max={2}
                        step={1}
                        value={expressivity}
                        onChange={(e) => setExpressivity(Number(e.target.value))}
                        className="w-full accent-sky-500"
                      />
                    </div>
                  ) : (
                    <div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-1">
                        <span>Acting Style (speech_metadata)</span>
                        <label className="inline-flex items-center gap-1 text-[10px] text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={emotionalCues}
                            onChange={(e) => setEmotionalCues(e.target.checked)}
                            className="accent-emerald-500"
                          />
                          Inline cues
                        </label>
                      </div>
                      <input
                        type="text"
                        value={emotionStyle}
                        onChange={(e) => setEmotionStyle(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-md bg-[#0b0f17] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-emerald-500"
                      />
                    </div>
                  )}
                </div>

                {engineMode !== "deepgram_flux" && (
                  <div className="flex flex-wrap gap-1.5">
                    {STYLE_PRESETS.map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        onClick={() => setEmotionStyle(preset)}
                        className={`px-2 py-0.5 rounded text-[10px] border transition ${
                          emotionStyle === preset
                            ? "border-emerald-600 bg-emerald-950/50 text-emerald-300"
                            : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {preset}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {/* Script Actions + Editable Textarea */}
              <div className="p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={preparingScript || loadingPage}
                      onClick={handlePrepareScript}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 disabled:opacity-40 text-xs text-slate-200 transition"
                    >
                      {preparingScript ? <Loader2 className="w-3.5 h-3.5 animate-spin text-emerald-400" /> : <Sparkles className="w-3.5 h-3.5 text-emerald-400" />}
                      Prepare Script (Gemini)
                    </button>

                    <button
                      type="button"
                      disabled={savingScript || !scriptDirty}
                      onClick={() => handleSaveScript(false)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 disabled:opacity-40 text-xs text-slate-200 transition"
                    >
                      {savingScript ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
                      Save Edits
                    </button>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={generatingAudio || loadingPage}
                      onClick={() => handleGenerateAndPlay(false)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white text-xs font-semibold transition"
                    >
                      {generatingAudio ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Volume2 className="w-3.5 h-3.5" />}
                      {pageData?.audio_url ? "Play Cached" : "Generate & Play"}
                    </button>

                    {pageData?.audio_url && (
                      <button
                        type="button"
                        disabled={generatingAudio}
                        onClick={() => handleGenerateAndPlay(true)}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-xs text-slate-300 transition"
                        title="Regenerate audio with current script/voice"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        Regenerate
                      </button>
                    )}
                  </div>
                </div>

                {loadingPage ? (
                  <div className="h-56 flex items-center justify-center gap-2 text-xs text-slate-400 border border-slate-800 rounded-lg bg-[#0b0f17]">
                    <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                    Extracting Page {pageNumber}...
                  </div>
                ) : (
                  <textarea
                    value={scriptDraft}
                    onChange={(e) => {
                      setScriptDraft(e.target.value);
                      setScriptDirty(true);
                    }}
                    rows={11}
                    placeholder="Narration script for this page..."
                    className="w-full p-3 rounded-lg bg-[#0b0f17] border border-slate-800 focus:border-emerald-500 focus:outline-none text-xs leading-relaxed text-slate-200 font-mono resize-y"
                  />
                )}

                {/* Collapsible Raw Extracted Text */}
                <div className="border border-slate-800 rounded-lg bg-[#0b0f17]">
                  <button
                    type="button"
                    onClick={() => setShowRawText((v) => !v)}
                    className="w-full px-3 py-2 flex items-center justify-between text-[11px] font-mono text-slate-400 hover:text-slate-200"
                  >
                    <span>RAW EXTRACTED TEXT (PyMuPDF)</span>
                    {showRawText ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                  </button>
                  {showRawText && (
                    <pre className="px-3 pb-3 text-[11px] text-slate-400 whitespace-pre-wrap max-h-40 overflow-auto border-t border-slate-800/80 pt-2">
                      {pageData?.raw_text || "No extracted text."}
                    </pre>
                  )}
                </div>
              </div>

              {/* Sticky Bottom Playback Bar */}
              <div className="mt-auto border-t border-slate-800 bg-[#0d1320] p-4 space-y-3">
                <audio
                  ref={audioRef}
                  src={audioSrc || undefined}
                  onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                  onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || pageData?.duration_sec || 0)}
                  onEnded={handleAudioEnded}
                  onPause={() => setIsPlaying(false)}
                  onPlay={() => setIsPlaying(true)}
                />

                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={togglePlayPause}
                    disabled={generatingAudio}
                    className="w-9 h-9 rounded-full bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white flex items-center justify-center shrink-0 transition"
                    title={isPlaying ? "Pause" : "Play"}
                  >
                    {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
                  </button>

                  <div className="flex-1 space-y-1">
                    <input
                      type="range"
                      min={0}
                      max={duration || 1}
                      step={0.1}
                      value={Math.min(currentTime, duration || 1)}
                      disabled={!audioSrc}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setCurrentTime(val);
                        if (audioRef.current) audioRef.current.currentTime = val;
                      }}
                      className="w-full accent-emerald-500"
                    />
                    <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
                      <span>{formatTime(currentTime)}</span>
                      <span>{audioSrc ? formatTime(duration) : "Not synthesized yet"}</span>
                    </div>
                  </div>

                  <select
                    value={playbackRate}
                    onChange={(e) => setPlaybackRate(Number(e.target.value))}
                    className="px-2 py-1 rounded bg-[#0b0f17] border border-slate-700 text-[11px] font-mono text-slate-200"
                    title="Playback speed"
                  >
                    {[0.8, 1.0, 1.15, 1.25, 1.5].map((r) => (
                      <option key={r} value={r}>
                        {r}x
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 text-[11px] text-slate-300">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={autoAdvance}
                      onChange={(e) => setAutoAdvance(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    Auto-advance to next page
                  </label>

                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={prefetchEnabled}
                      onChange={(e) => setPrefetchEnabled(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    Prefetch Page N+1 in background
                  </label>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </AppShell>
  );
}
