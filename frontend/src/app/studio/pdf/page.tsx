"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Download,
  FileText,
  Film,
  Loader2,
  Lock,
  Pencil,
  Play,
  RefreshCw,
  Square,
  Trash2,
  UploadCloud,
  Wand2,
} from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { ConfirmDeleteModal } from "@/components/confirm-delete-modal";
import { StudioSelect } from "@/components/ui/studio-select";
import { VoicePicker } from "@/components/ui/voice-picker";
import { useVoicePreview } from "@/components/voice-preview-provider";
import {
  api,
  ApiError,
  DocProfileSummaryOut,
  DocTypeOption,
  DetailLevelOption,
  PdfJobStatusOut,
  PdfProjectDetailOut,
  PdfProjectSummaryOut,
  PdfVoicesOut,
  VideoQualityOption,
} from "@/lib/api";

const DOC_STYLE_OPTIONS: { id: DocTypeOption; label: string }[] = [
  { id: "auto", label: "Auto (Detect Document & Tone)" },
  { id: "manga_comic", label: "Manga / Comic / Graphic Novel" },
  { id: "fiction_storybook", label: "Fiction / Storybook / Novel" },
  { id: "educational_textbook", label: "Educational / Textbook / Course" },
  { id: "notes_study", label: "Personal Notes / Handwritten / Study" },
  { id: "research_report", label: "Research Paper / Report / Article" },
  { id: "business_slides", label: "Business Slides / Pitch Deck" },
  { id: "qa_worksheet", label: "Q&A / Quiz / Flashcards" },
  { id: "exact_verbatim", label: "Exact Word-for-Word" },
  { id: "other_custom", label: "Other (Custom Description)" },
];

function formatProfilePill(prof: DocProfileSummaryOut | null | undefined): string | null {
  if (!prof) return null;
  const typeLabelMap: Record<string, string> = {
    manga_comic: "Manga / Comic",
    fiction_storybook: "Storybook",
    educational_textbook: "Educational",
    notes_study: "Study Notes",
    research_report: "Research Report",
    business_slides: "Slides",
    qa_worksheet: "Q&A",
    exact_verbatim: "Exact",
    other_custom: "Custom",
    mixed_other: "Adaptive",
  };
  const typeLabel = typeLabelMap[prof.doc_type] || prof.doc_type;
  const prefix = prof.source === "auto_ai" || prof.source === "heuristic_fallback" ? "Auto → " : "";
  const toneLabel = prof.tone.replace(/_/g, " ");
  return `${prefix}${typeLabel} • ${toneLabel} • ${prof.reading_order.toUpperCase()}`;
}

const EXPRESSIVITY_LEVELS: { value: number; short: string; label: string }[] = [
  { value: -2, short: "-2", label: "Calm" },
  { value: -1, short: "-1", label: "Soft" },
  { value: 0, short: "0", label: "Natural" },
  { value: 1, short: "+1", label: "Lively" },
  { value: 2, short: "+2", label: "Animated" },
];

const DETAIL_LEVEL_OPTIONS: { value: DetailLevelOption; label: string; description: string }[] = [
  {
    value: "concise",
    label: "Concise",
    description: "Only the essential points and key moments—fast and direct.",
  },
  {
    value: "moderate",
    label: "Moderate",
    description: "Balanced coverage in a natural medium-length flow.",
  },
  {
    value: "descriptive",
    label: "Descriptive",
    description: "Full detail, context, and visual explanation—use Skip Pages to omit filler.",
  },
];

const SPEED_OPTIONS: number[] = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.15];
const QUICK_SPEED_PRESETS: number[] = [0.95, 1.0, 1.05, 1.15];

const QUALITY_OPTIONS: { value: VideoQualityOption; label: string; description: string }[] = [
  { value: "draft", label: "Draft (Fast)", description: "Fastest encode, lighter text detail" },
  { value: "balanced", label: "Balanced (Sharp)", description: "1440px source, fast Render-safe encode" },
  { value: "crisp", label: "Crisp (Default)", description: "Lossless 1920px PNG + CRF 18 for sharp text" },
  { value: "master", label: "Master (Local Demo)", description: "2560px PNG + CRF 16 for maximum clarity" },
];

function countSkippedInRange(raw: string, start: number, end: number): number {
  const trimmed = raw.trim();
  if (!trimmed) return 0;
  const set = new Set<number>();
  for (const token of trimmed.split(",")) {
    const part = token.trim();
    if (!part) continue;
    if (part.includes("-")) {
      const [aStr, bStr] = part.split("-");
      const a = Number(aStr?.trim());
      const b = Number(bStr?.trim());
      if (Number.isInteger(a) && Number.isInteger(b) && a >= 1 && b >= a) {
        for (let p = a; p <= b; p++) {
          if (p >= start && p <= end) set.add(p);
        }
      }
    } else {
      const p = Number(part);
      if (Number.isInteger(p) && p >= start && p <= end) set.add(p);
    }
  }
  return set.size;
}

function formatDuration(sec: number | null | undefined): string {
  if (!sec || !Number.isFinite(sec)) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export default function PdfStudioPage() {
  const { cloudAiReady } = useAuth();
  const router = useRouter();
  const { playingVoiceId, loadingVoiceId, errorMessage: voicePreviewError, toggleVoice } = useVoicePreview();

  // Library & upload state
  const [projects, setProjects] = useState<PdfProjectSummaryOut[]>([]);
  const [loadingLibrary, setLoadingLibrary] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [uploadTitle, setUploadTitle] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Active project & video job state
  const [activeProject, setActiveProject] = useState<PdfProjectDetailOut | null>(null);
  const [jobStatus, setJobStatus] = useState<PdfJobStatusOut | null>(null);
  const [voices, setVoices] = useState<PdfVoicesOut | null>(null);

  // Setup controls
  const [startPage, setStartPage] = useState<number>(1);
  const [endPage, setEndPage] = useState<number>(1);
  const [skipPages, setSkipPages] = useState<string>("");
  const [autoSkipBoilerplate, setAutoSkipBoilerplate] = useState<boolean>(false);
  const [includeSubtitles, setIncludeSubtitles] = useState<boolean>(true);
  const [docType, setDocType] = useState<DocTypeOption>("auto");
  const [detailLevel, setDetailLevel] = useState<DetailLevelOption>("moderate");
  const [customBrief, setCustomBrief] = useState<string>("");
  const [voiceId, setVoiceId] = useState<string>("aura-2-thalia-en");
  const [speed, setSpeed] = useState<number>(1.0);
  const [expressivity, setExpressivity] = useState<number | null>(0);
  const [quality, setQuality] = useState<VideoQualityOption>("crisp");
  const [videoVersion, setVideoVersion] = useState<number>(() => Date.now());
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const pollFailCountRef = useRef<number>(0);
  const generatingLockRef = useRef<boolean>(false);

  const deepgramVoices = useMemo(() => voices?.deepgram_voices || [], [voices]);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const refreshStatus = useCallback(
    async (projectId: string) => {
      try {
        const st = await api.getPdfProjectStatus(projectId);
        pollFailCountRef.current = 0;
        setJobStatus(st);
        if (st.state !== "running") {
          stopPolling();
          if (st.state === "completed") {
            setVideoVersion(Date.now());
            api.getPdfProject(projectId).then(setActiveProject).catch(() => {});
          }
          if (st.state === "failed" && st.error) {
            setErrorMsg(st.error);
          }
        }
      } catch (err) {
        pollFailCountRef.current += 1;
        if (pollFailCountRef.current >= 6) {
          stopPolling();
          setErrorMsg(err instanceof ApiError ? err.message : "Failed to fetch job status.");
        }
      }
    },
    [stopPolling]
  );

  const startPolling = useCallback(
    (projectId: string) => {
      stopPolling();
      pollRef.current = setInterval(() => {
        if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
        void refreshStatus(projectId).catch(() => {});
      }, 2000);
    },
    [stopPolling, refreshStatus]
  );

  useEffect(() => {
    return () => stopPolling();
  }, [stopPolling]);

  const openProject = useCallback(
    async (projectId: string) => {
      setErrorMsg(null);
      try {
        const [detail, st] = await Promise.all([
          api.getPdfProject(projectId),
          api.getPdfProjectStatus(projectId),
        ]);
        setActiveProject(detail);
        setJobStatus(st);
        setStartPage(st.start_page || 1);
        setEndPage(st.end_page || detail.page_count);
        setVideoVersion(Date.now());
        if (st.state === "running") {
          startPolling(projectId);
        }
      } catch (err) {
        setErrorMsg(err instanceof ApiError ? err.message : "Failed to open project.");
      }
    },
    [startPolling]
  );

  const loadLibrary = useCallback(async () => {
    try {
      const [projList, voiceList] = await Promise.all([
        api.listPdfProjects(),
        api.getPdfVoices(),
      ]);
      setProjects(projList);
      setVoices(voiceList);
      if (voiceList.deepgram_voices.length > 0) {
        setVoiceId((prev) =>
          voiceList.deepgram_voices.some((v) => v.id === prev) ? prev : voiceList.deepgram_voices[0].id
        );
      }
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Failed to load PDF library.");
    } finally {
      setLoadingLibrary(false);
    }
  }, []);

  useEffect(() => {
    if (!cloudAiReady) return;
    let cancelled = false;
    async function init() {
      if (cancelled) return;
      await loadLibrary();
      const params = new URLSearchParams(window.location.search);
      const pid = params.get("project");
      if (pid && !cancelled) {
        await openProject(pid);
      }
    }
    init();
    return () => {
      cancelled = true;
    };
  }, [cloudAiReady, loadLibrary, openProject]);

  async function handleUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedFile) return;
    if (!selectedFile.name.toLowerCase().endsWith(".pdf")) {
      setErrorMsg("Please choose a valid .pdf file.");
      return;
    }
    if (selectedFile.size > 50 * 1024 * 1024) {
      setErrorMsg("PDF exceeds the 50 MB limit.");
      return;
    }
    setUploading(true);
    setErrorMsg(null);
    try {
      const created = await api.uploadPdfProject(selectedFile, uploadTitle);
      setSelectedFile(null);
      setUploadTitle("");
      await loadLibrary();
      await openProject(created.id);
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "PDF upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleDeleteProject(projectId: string) {
    setErrorMsg(null);
    try {
      await api.deletePdfProject(projectId);
      if (activeProject?.id === projectId) {
        stopPolling();
        setActiveProject(null);
        setJobStatus(null);
      }
      await loadLibrary();
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Delete failed.");
    }
  }

  const [deleteTarget, setDeleteTarget] = useState<PdfProjectSummaryOut | null>(null);
  const [deleting, setDeleting] = useState(false);

  async function confirmDeleteProject() {
    if (!deleteTarget) return;
    setDeleting(true);
    await handleDeleteProject(deleteTarget.id);
    setDeleting(false);
    setDeleteTarget(null);
  }

  async function handleGenerateVideo(forceRegenerate = false) {
    if (!activeProject || generatingLockRef.current || isRunning) return;
    if (docType === "other_custom" && !customBrief.trim()) {
      setErrorMsg("Please describe the document in the Custom Description field, or choose Auto.");
      return;
    }
    generatingLockRef.current = true;
    setErrorMsg(null);
    const s = Math.max(1, Math.min(activeProject.page_count, startPage));
    const e = Math.max(s, Math.min(activeProject.page_count, endPage));
    try {
      await api.generatePdfVideo(activeProject.id, {
        start_page: s,
        end_page: e,
        voice_id: voiceId,
        expressivity,
        speed,
        doc_type: docType,
        detail_level: detailLevel,
        quality,
        skip_pages: skipPages.trim() || undefined,
        auto_skip_boilerplate: autoSkipBoilerplate,
        include_subtitles: includeSubtitles,
        custom_brief: docType === "other_custom" ? customBrief.trim() : undefined,
        force_regenerate: forceRegenerate,
      });
      stopPolling();
      router.push("/library");
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Could not start video generation.");
    } finally {
      generatingLockRef.current = false;
    }
  }

  async function handleRetryFailed() {
    if (!activeProject || generatingLockRef.current || isRunning) return;
    generatingLockRef.current = true;
    setErrorMsg(null);
    const s = Math.max(1, Math.min(activeProject.page_count, startPage));
    const e = Math.max(s, Math.min(activeProject.page_count, endPage));
    try {
      const next = await api.retryFailedPdfPages(activeProject.id, {
        start_page: s,
        end_page: e,
        voice_id: voiceId,
        expressivity,
        speed,
        doc_type: docType,
        detail_level: detailLevel,
        quality,
        skip_pages: skipPages.trim() || undefined,
        auto_skip_boilerplate: autoSkipBoilerplate,
        include_subtitles: includeSubtitles,
        custom_brief: docType === "other_custom" ? customBrief.trim() : undefined,
      });
      setJobStatus(next);
      startPolling(activeProject.id);
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Could not retry failed pages.");
    } finally {
      generatingLockRef.current = false;
    }
  }

  async function handleRebuildVideo() {
    if (!activeProject) return;
    setErrorMsg(null);
    try {
      const st = await api.rebuildPdfVideo(activeProject.id);
      setJobStatus(st);
      startPolling(activeProject.id);
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Could not rebuild video.");
    }
  }

  const isRunning = jobStatus?.state === "running";
  const videoReady = Boolean(jobStatus?.video_ready);
  const profilePill = formatProfilePill(jobStatus?.doc_profile);

  return (
    <AppShell>
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Compact Header */}
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3 min-w-0">
            {activeProject && (
              <button
                type="button"
                onClick={() => {
                  stopPolling();
                  setActiveProject(null);
                  setJobStatus(null);
                  setErrorMsg(null);
                  router.replace("/studio/pdf");
                  loadLibrary();
                }}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-xs text-slate-200 transition shrink-0"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Library
              </button>
            )}
            <div className="min-w-0">
              <h1 className="text-xl font-bold text-slate-100 truncate">
                {activeProject ? activeProject.title : "PDF Video Narration Studio"}
              </h1>
              <p className="text-xs text-slate-400 mt-0.5">
                {activeProject
                  ? `${activeProject.page_count} pages`
                  : "Upload any PDF (books, reports, manga, scans) and generate a narrated MP4 video"}
              </p>
            </div>
          </div>

          {activeProject && jobStatus && (
            <div className="flex items-center gap-2 flex-wrap">
              {profilePill && (
                <span className="px-2.5 py-1 rounded text-[11px] font-mono bg-slate-900 text-slate-300 border border-slate-700 capitalize">
                  {profilePill}
                </span>
              )}
              <span
                className={`px-2.5 py-1 rounded text-[11px] font-mono border ${
                  jobStatus.state === "running"
                    ? "bg-sky-950/60 text-sky-300 border-sky-700/70"
                    : jobStatus.video_stale
                    ? "bg-amber-950/50 text-amber-300 border-amber-700/60"
                    : jobStatus.video_ready
                    ? "bg-emerald-950/50 text-emerald-300 border-emerald-700/60"
                    : "bg-slate-800 text-slate-300 border-slate-700"
                }`}
              >
                {jobStatus.state === "running"
                  ? `GENERATING ${jobStatus.percent}%`
                  : jobStatus.video_stale
                  ? "REBUILD PENDING"
                  : jobStatus.video_ready
                  ? `VIDEO READY (${formatDuration(jobStatus.video_duration_sec)})`
                  : "READY"}
              </span>
            </div>
          )}
        </div>

        {!cloudAiReady ? (
          <div className="border border-amber-800/70 bg-amber-950/30 rounded-xl p-6 flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-3">
              <Lock className="w-5 h-5 text-amber-400 shrink-0" />
              <div className="text-xs text-slate-200">
                <strong>Locked:</strong> Add your API keys in Settings to unlock PDF Narration.
              </div>
            </div>
            <Link
              href="/settings"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition"
            >
              Configure Keys
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        ) : !activeProject ? (
          /* CENTERED UPLOAD STUDIO */
          <div className="max-w-3xl mx-auto space-y-4">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <span className="text-xs font-mono text-[var(--text-muted)]">UPLOAD PDF FOR NARRATION</span>
              <Link href="/library" className="text-xs font-mono text-indigo-400 hover:underline">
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

              {errorMsg && (
                <div className="border border-red-800/80 bg-red-950/40 text-red-200 rounded px-3 py-2 text-xs">
                  {errorMsg}
                </div>
              )}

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
                  .pdf up to 50 MB &bull; Books, reports, manga &amp; scans
                </p>
              </label>

              <div>
                <label className="block text-[11px] font-mono text-slate-400 mb-1">Optional Title</label>
                <input
                  type="text"
                  value={uploadTitle}
                  onChange={(e) => setUploadTitle(e.target.value)}
                  placeholder="e.g. Solo Leveling Vol. 1 or System Design Notes"
                  className="w-full px-3 py-2 rounded-md bg-[#0b0f17] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-emerald-500"
                />
              </div>

              <button
                type="submit"
                disabled={!selectedFile || uploading}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white text-xs font-semibold transition"
              >
                {uploading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <UploadCloud className="w-3.5 h-3.5" />}
                {uploading ? "Uploading PDF..." : "Upload & Open Studio"}
              </button>
            </form>
          </div>
        ) : videoReady ? (
          /* VIDEO RESULT VIEW */
          <div className="max-w-5xl mx-auto glass-card rounded-2xl p-6 space-y-4">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <span className="text-xs font-mono text-emerald-400">GENERATED NARRATION VIDEO</span>
              {jobStatus?.model_used && (
                <span className="text-[11px] font-mono text-[var(--text-muted)]">Reader: {jobStatus.model_used}</span>
              )}
            </div>

            <video
              key={videoVersion}
              controls
              playsInline
              src={`/api/pdf/projects/${activeProject.id}/video?t=${videoVersion}`}
              className="w-full max-w-2xl max-h-[360px] mx-auto block rounded-xl bg-black border border-[var(--border-hairline)]"
            />

            <div className="flex flex-wrap items-center gap-2.5 pt-1">
              {!isRunning && (jobStatus?.failed_pages?.length ?? 0) > 0 && (
                <button
                  type="button"
                  onClick={handleRetryFailed}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-amber-500/40 bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 text-xs font-semibold transition"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Retry {jobStatus?.failed_pages?.length} Failed Page(s)
                </button>
              )}

              <Link
                href={`/studio/pdf/${activeProject.id}/edit`}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[var(--accent)] text-white text-xs font-semibold transition"
              >
                <Pencil className="w-3.5 h-3.5" />
                Edit Generation
              </Link>

              <a
                href={`/api/pdf/projects/${activeProject.id}/video?download=1`}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-primary)] text-xs font-medium transition"
              >
                <Download className="w-3.5 h-3.5" />
                Download MP4
              </a>

              {jobStatus?.video_stale && (
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={handleRebuildVideo}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Rebuild Video
                </button>
              )}

              <button
                type="button"
                disabled={isRunning}
                onClick={() => handleGenerateVideo(true)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] disabled:opacity-40 text-[var(--text-muted)] hover:text-[var(--text-primary)] text-xs transition ml-auto"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Generate New
              </button>
            </div>
          </div>
        ) : (
          /* HORIZONTAL SINGLE-SCREEN SETUP (NO DUPLICATE AUDITION PANEL) */
          (() => {
            const totalSelected = Math.max(0, endPage - startPage + 1 - countSkippedInRange(skipPages, startPage, endPage));
            const estMinutes = Math.max(1, Math.round((totalSelected * 0.75) / Math.max(0.5, speed)));
            return (
              <div className="max-w-6xl mx-auto space-y-3.5">
                {/* Top Slim Glassmorphic Summary Bar */}
                <div className="glass-card rounded-2xl px-4 py-3 flex items-center justify-between flex-wrap gap-3">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-mono border pill-pdf shrink-0">PDF</span>
                    <span className="text-sm font-semibold text-[var(--text-primary)] truncate">{activeProject.title}</span>
                  </div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="px-2.5 py-1 rounded-full text-[11px] font-mono bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-primary)]">
                      Pages: {totalSelected}/{activeProject.page_count}
                    </span>
                    <span className="px-2.5 py-1 rounded-full text-[11px] font-mono bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-primary)]">
                      Est. ~{estMinutes} min
                    </span>
                    <span className="px-2.5 py-1 rounded-full text-[11px] font-mono bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-muted)] capitalize">
                      {detailLevel} &bull; {speed.toFixed(2)}x
                    </span>
                    <Link href="/library" className="text-xs font-mono text-indigo-400 hover:underline ml-1">
                      &larr; Library
                    </Link>
                  </div>
                </div>

                {/* Main 3-Column Horizontal Grid */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-stretch">
                  {/* Column 1: Page Range & Options */}
                  <div className="glass-card rounded-2xl p-4 space-y-3">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-violet-400">1. Page Range</div>
                    <div className="grid grid-cols-2 gap-2.5">
                      <div>
                        <label className="block text-[11px] font-medium text-[var(--text-muted)] mb-1">From</label>
                        <input
                          type="number"
                          min={1}
                          max={activeProject.page_count}
                          disabled={isRunning}
                          value={startPage}
                          onChange={(e) => setStartPage(Math.max(1, Number(e.target.value) || 1))}
                          className="w-full px-3 py-1.5 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-xs font-mono text-[var(--text-primary)]"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] font-medium text-[var(--text-muted)] mb-1">To</label>
                        <input
                          type="number"
                          min={startPage}
                          max={activeProject.page_count}
                          disabled={isRunning}
                          value={endPage}
                          onChange={(e) => setEndPage(Math.min(activeProject.page_count, Number(e.target.value) || activeProject.page_count))}
                          className="w-full px-3 py-1.5 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-xs font-mono text-[var(--text-primary)]"
                        />
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] font-medium text-[var(--text-muted)] mb-1">Skip Pages</label>
                      <input
                        type="text"
                        disabled={isRunning}
                        value={skipPages}
                        onChange={(e) => setSkipPages(e.target.value)}
                        placeholder="e.g., 3, 5, 12-14"
                        className="w-full px-3 py-1.5 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-xs font-mono text-[var(--text-primary)]"
                      />
                    </div>
                    <div className="space-y-2 pt-1">
                      <label className="flex items-center gap-2 text-xs text-[var(--text-primary)] cursor-pointer select-none">
                        <input
                          type="checkbox"
                          disabled={isRunning}
                          checked={autoSkipBoilerplate}
                          onChange={(e) => setAutoSkipBoilerplate(e.target.checked)}
                          className="rounded accent-[var(--accent)]"
                        />
                        <span>Auto-skip cover / legal / references</span>
                      </label>
                      <label className="flex items-center gap-2 text-xs text-[var(--text-primary)] cursor-pointer select-none">
                        <input
                          type="checkbox"
                          disabled={isRunning}
                          checked={includeSubtitles}
                          onChange={(e) => setIncludeSubtitles(e.target.checked)}
                          className="rounded accent-[var(--accent)]"
                        />
                        <span>Include Subtitles (max 2 lines)</span>
                      </label>
                    </div>
                  </div>

                  {/* Column 2: Detail, Style & Quality */}
                  <div className="glass-card rounded-2xl p-4 space-y-3">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-violet-400">2. Style &amp; Quality</div>
                    <div>
                      <label className="block text-[11px] font-medium text-[var(--text-muted)] mb-1">Detail Level</label>
                      <div className="grid grid-cols-3 gap-1 p-1 rounded-xl bg-[var(--surface-2)] border border-[var(--border-hairline)]">
                        {DETAIL_LEVEL_OPTIONS.map((opt) => (
                          <button
                            key={opt.value}
                            type="button"
                            title={opt.description}
                            disabled={isRunning}
                            onClick={() => setDetailLevel(opt.value)}
                            className={`py-1.5 rounded-lg text-xs font-medium transition ${
                              detailLevel === opt.value
                                ? "bg-[var(--accent)] text-white shadow-sm"
                                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                            }`}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>
                    </div>
                    <StudioSelect
                      label="Document Style"
                      disabled={isRunning}
                      value={docType}
                      options={DOC_STYLE_OPTIONS.map((opt) => ({ value: opt.id, label: opt.label }))}
                      onChange={(val) => setDocType(val)}
                    />
                    {docType === "other_custom" && (
                      <textarea
                        rows={2}
                        maxLength={500}
                        disabled={isRunning}
                        value={customBrief}
                        onChange={(e) => setCustomBrief(e.target.value)}
                        placeholder="Custom narration style brief..."
                        className="w-full p-2 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-xs text-[var(--text-primary)] resize-none"
                      />
                    )}
                    <StudioSelect
                      label="Render Quality"
                      disabled={isRunning}
                      value={quality}
                      options={QUALITY_OPTIONS}
                      onChange={(val) => setQuality(val)}
                    />
                  </div>

                  {/* Column 3: Voice, Speed & Expressivity */}
                  <div className="glass-card rounded-2xl p-4 space-y-3">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-violet-400">3. Voice &amp; Pacing</div>
                    <VoicePicker
                      label="Narrator Voice"
                      disabled={isRunning}
                      value={voiceId}
                      voices={deepgramVoices}
                      onChange={(id) => setVoiceId(id)}
                      previewSpeed={speed}
                      previewExpressivity={expressivity ?? 0}
                    />
                    <div className="space-y-1.5">
                      <StudioSelect
                        label="Playback Speed"
                        disabled={isRunning}
                        value={String(speed)}
                        options={SPEED_OPTIONS.map((sp) => ({
                          value: String(sp),
                          label: `${sp.toFixed(2)}x${sp === 1.0 ? " (Recommended)" : ""}`,
                        }))}
                        onChange={(val) => setSpeed(Number(val))}
                      />
                      <div className="flex items-center gap-1">
                        {QUICK_SPEED_PRESETS.map((sp) => (
                          <button
                            key={sp}
                            type="button"
                            disabled={isRunning}
                            onClick={() => setSpeed(sp)}
                            className={`px-2 py-0.5 rounded-md text-[10px] font-mono border transition ${
                              Math.abs(speed - sp) < 1e-6
                                ? "border-transparent bg-[var(--accent)] text-white font-semibold"
                                : "border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                            }`}
                          >
                            {sp.toFixed(2)}x
                          </button>
                        ))}
                      </div>
                    </div>
                    <div>
                      <div className="flex items-center justify-between gap-2 mb-1">
                        <span className="text-[11px] font-medium text-[var(--text-muted)]">Expressivity</span>
                        <span className="text-[10px] font-mono text-[var(--text-muted)]">Flux / Auto</span>
                      </div>
                      <div className="grid grid-cols-5 gap-1 p-1 rounded-xl bg-[var(--surface-2)] border border-[var(--border-hairline)]">
                        {EXPRESSIVITY_LEVELS.map((tick) => {
                          const active = expressivity === tick.value;
                          return (
                            <button
                              key={tick.value}
                              type="button"
                              disabled={isRunning}
                              onClick={() => setExpressivity(tick.value)}
                              className={`py-1 rounded-lg text-[10px] font-medium transition text-center ${
                                active ? "bg-[var(--accent)] text-white shadow-sm" : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                              }`}
                            >
                              {tick.short}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                </div>

                {voicePreviewError && (
                  <div className="text-[11px] text-[var(--text-primary)] bg-[var(--surface-2)] border border-[var(--border-hairline)] rounded-lg px-3 py-2">
                    {voicePreviewError}
                  </div>
                )}

                {isRunning && jobStatus && (
                  <div className="glass-card rounded-xl p-3 space-y-1.5">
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

                {errorMsg && (
                  <div className="border border-red-800/80 bg-red-950/40 text-red-200 rounded-lg px-3 py-2 text-xs flex items-center justify-between gap-2">
                    <span>{errorMsg}</span>
                    <button type="button" onClick={() => setErrorMsg(null)} className="text-red-300 hover:text-white font-mono shrink-0">
                      Dismiss
                    </button>
                  </div>
                )}

                {/* Bottom Full-Width Horizontal Action Bar */}
                <div className="glass-card rounded-2xl p-3 flex items-center justify-between gap-4 flex-wrap">
                  <span className="text-xs text-[var(--text-muted)]">
                    Ready to narrate {totalSelected} page(s) with <span className="font-mono text-[var(--text-primary)]">{voiceId}</span>
                  </span>
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => handleGenerateVideo(false)}
                    className="inline-flex items-center justify-center gap-2 px-6 py-2.5 rounded-xl bg-[var(--accent)] hover:bg-[var(--accent-hover)] disabled:opacity-40 text-white text-xs font-semibold transition"
                  >
                    {isRunning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
                    {isRunning ? "Generating Video..." : "Generate Video"}
                  </button>
                </div>
              </div>
            );
          })()
        )}
      </div>
      <ConfirmDeleteModal
        open={Boolean(deleteTarget)}
        title={deleteTarget?.title || ""}
        itemLabel="PDF project"
        busy={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={confirmDeleteProject}
      />
    </AppShell>
  );
}
