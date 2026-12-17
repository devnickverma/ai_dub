"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  EyeOff,
  Loader2,
  PlusCircle,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import {
  api,
  ApiError,
  PdfJobStatusOut,
  PdfPageStatusOut,
  PdfProjectDetailOut,
  PdfVoicesOut,
} from "@/lib/api";

const EXPRESSIVITY_TICKS: { value: number; label: string }[] = [
  { value: -2, label: "-2 Calm" },
  { value: -1, label: "-1 Soft" },
  { value: 0, label: "0 Natural" },
  { value: 1, label: "+1 Lively" },
  { value: 2, label: "+2 Animated" },
];

export default function EditPdfGenerationPage() {
  const { cloudAiReady } = useAuth();
  const params = useParams<{ projectId: string }>();
  const router = useRouter();
  const projectId = params.projectId;

  const [project, setProject] = useState<PdfProjectDetailOut | null>(null);
  const [status, setStatus] = useState<PdfJobStatusOut | null>(null);
  const [voices, setVoices] = useState<PdfVoicesOut | null>(null);
  const [loading, setLoading] = useState(true);
  const [globalError, setGlobalError] = useState<string | null>(null);
  const [rebuilding, setRebuilding] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  // Per-page prompt, voice, expressivity & feedback state
  const [prompts, setPrompts] = useState<Record<number, string>>({});
  const [pageVoices, setPageVoices] = useState<Record<number, string>>({});
  const [pageExpr, setPageExpr] = useState<Record<number, number>>({});
  const [busyPage, setBusyPage] = useState<Record<number, boolean>>({});
  const [pageErrors, setPageErrors] = useState<Record<number, string | null>>({});
  const [pageSuccess, setPageSuccess] = useState<Record<number, string | null>>({});
  const [pendingPages, setPendingPages] = useState<Record<number, boolean>>({});

  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), 4000);
  }, []);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      stopPolling();
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, [stopPolling]);

  const loadData = useCallback(async () => {
    if (!projectId) return;
    try {
      const [detail, st, voiceList] = await Promise.all([
        api.getPdfProject(projectId),
        api.getPdfProjectStatus(projectId),
        api.getPdfVoices(),
      ]);
      setProject(detail);
      setStatus(st);
      setVoices(voiceList);

      const vMap: Record<number, string> = {};
      const eMap: Record<number, number> = {};
      for (const pg of st.pages) {
        if (pg.voice_id) vMap[pg.page_number] = pg.voice_id;
        eMap[pg.page_number] = pg.expressivity;
      }
      setPageVoices(vMap);
      setPageExpr(eMap);
    } catch (err) {
      setGlobalError(err instanceof ApiError ? err.message : "Failed to load project pages.");
    } finally {
      setLoading(false);
    }
  }, [projectId]);

  useEffect(() => {
    if (!cloudAiReady) return;
    loadData();
  }, [cloudAiReady, loadData]);

  const deepgramVoices = useMemo(() => voices?.deepgram_voices || [], [voices]);

  const pagesList = useMemo(() => status?.pages || [], [status]);
  const includedCount = useMemo(
    () => pagesList.filter((p) => !p.skipped).length,
    [pagesList]
  );

  async function handleRegeneratePage(pg: PdfPageStatusOut) {
    const instruction = (prompts[pg.page_number] || "").trim();
    if (!instruction) {
      setPageErrors((prev) => ({
        ...prev,
        [pg.page_number]: "Enter a prompt telling AI what to say and how to say it.",
      }));
      return;
    }

    setBusyPage((prev) => ({ ...prev, [pg.page_number]: true }));
    setPageErrors((prev) => ({ ...prev, [pg.page_number]: null }));
    setPageSuccess((prev) => ({ ...prev, [pg.page_number]: null }));
    try {
      const updated = await api.regeneratePdfPage(projectId, pg.page_number, {
        instruction,
        voice_id: pageVoices[pg.page_number] || pg.voice_id || deepgramVoices[0]?.id || "flux-haley-en",
        expressivity: pageExpr[pg.page_number] ?? pg.expressivity,
        speed: pg.speed ?? 1.0,
      });

      setStatus((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          video_stale: true,
          pages: prev.pages.map((item) => (item.page_number === pg.page_number ? updated : item)),
        };
      });
      if (updated.voice_id) {
        setPageVoices((prev) => ({ ...prev, [pg.page_number]: updated.voice_id! }));
      }
      setPageExpr((prev) => ({ ...prev, [pg.page_number]: updated.expressivity }));
      setPrompts((prev) => ({ ...prev, [pg.page_number]: "" }));
      setPendingPages((prev) => ({ ...prev, [pg.page_number]: true }));

      const msg = updated.message || "Regenerated";
      setPageSuccess((prev) => ({ ...prev, [pg.page_number]: msg }));
      showToast(`Page ${pg.page_number}: ${msg}`);
    } catch (err) {
      setPageErrors((prev) => ({
        ...prev,
        [pg.page_number]: err instanceof ApiError ? err.message : "Page regeneration failed.",
      }));
    } finally {
      setBusyPage((prev) => ({ ...prev, [pg.page_number]: false }));
    }
  }

  async function handleToggleSkip(pg: PdfPageStatusOut) {
    const nextSkipped = !pg.skipped;
    setBusyPage((prev) => ({ ...prev, [pg.page_number]: true }));
    setPageErrors((prev) => ({ ...prev, [pg.page_number]: null }));
    setPageSuccess((prev) => ({ ...prev, [pg.page_number]: null }));
    try {
      const updated = await api.toggleSkipPdfPage(projectId, pg.page_number, {
        skipped: nextSkipped,
      });
      setStatus((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          video_stale: true,
          pages: prev.pages.map((item) => (item.page_number === pg.page_number ? updated : item)),
        };
      });
      setPendingPages((prev) => ({ ...prev, [pg.page_number]: true }));
      const msg = updated.message || (nextSkipped ? "Skipped (excluded from video)" : "Included in video");
      setPageSuccess((prev) => ({ ...prev, [pg.page_number]: msg }));
      showToast(`Page ${pg.page_number}: ${msg}`);
    } catch (err) {
      setPageErrors((prev) => ({
        ...prev,
        [pg.page_number]: err instanceof ApiError ? err.message : "Failed to update skip status.",
      }));
    } finally {
      setBusyPage((prev) => ({ ...prev, [pg.page_number]: false }));
    }
  }

  async function handleRebuildFinalVideo() {
    if (!projectId || includedCount === 0) return;
    setRebuilding(true);
    setGlobalError(null);
    try {
      const st = await api.rebuildPdfVideo(projectId);
      setStatus(st);
      stopPolling();
      pollRef.current = setInterval(async () => {
        try {
          const next = await api.getPdfProjectStatus(projectId);
          setStatus(next);
          if (next.state === "completed") {
            stopPolling();
            setRebuilding(false);
            router.push(`/studio/pdf?project=${projectId}`);
          } else if (next.state === "failed") {
            stopPolling();
            setRebuilding(false);
            setGlobalError(next.error || "Video rebuild failed.");
          }
        } catch (err) {
          stopPolling();
          setRebuilding(false);
          setGlobalError(err instanceof ApiError ? err.message : "Status polling failed.");
        }
      }, 1000);
    } catch (err) {
      setRebuilding(false);
      setGlobalError(err instanceof ApiError ? err.message : "Failed to start video rebuild.");
    }
  }

  return (
    <AppShell>
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Corner Toast */}
        {toast && (
          <div className="fixed bottom-5 right-5 z-50 border border-emerald-700 bg-emerald-950/95 text-emerald-100 px-4 py-2.5 rounded-lg shadow-xl text-xs font-medium flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            <span>{toast}</span>
          </div>
        )}

        {/* Sticky Header */}
        <div className="sticky top-0 z-20 bg-[#0b0f17]/95 backdrop-blur border-b border-slate-800 py-3 flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <Link
              href={`/studio/pdf?project=${projectId}`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-xs text-slate-200 transition shrink-0"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Video
            </Link>
            <div className="min-w-0">
              <h1 className="text-lg font-bold text-slate-100 truncate">
                Edit Generation{project ? ` — ${project.title}` : ""}
              </h1>
              <p className="text-xs text-slate-400">
                Prompt pages or toggle Skip, then rebuild the final MP4 ({includedCount} of {pagesList.length} pages included).
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5 flex-wrap">
            {status?.doc_profile && (
              <span className="px-2.5 py-1 rounded text-[11px] font-mono bg-slate-900 text-slate-300 border border-slate-700 capitalize">
                {status.doc_profile.doc_type.replace(/_/g, " ")} &bull; {status.doc_profile.tone.replace(/_/g, " ")} &bull; {status.doc_profile.reading_order.toUpperCase()}
              </span>
            )}
            {status?.video_stale && (
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-mono bg-amber-950/60 text-amber-300 border border-amber-700/70">
                <AlertTriangle className="w-3 h-3" />
                Changes pending rebuild
              </span>
            )}
            <button
              type="button"
              disabled={rebuilding || includedCount === 0}
              onClick={handleRebuildFinalVideo}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white text-xs font-semibold transition"
            >
              {rebuilding ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
              {rebuilding
                ? `Rebuilding (${status?.percent ?? 0}%)`
                : `Rebuild Final Video (${includedCount} of ${pagesList.length} pages)`}
            </button>
          </div>
        </div>

        {globalError && (
          <div className="border border-red-800/80 bg-red-950/40 text-red-200 rounded-lg px-4 py-2.5 text-xs">
            {globalError}
          </div>
        )}

        {includedCount === 0 && !loading && (
          <div className="border border-amber-800/80 bg-amber-950/40 text-amber-200 rounded-lg px-4 py-2.5 text-xs">
            All pages are currently skipped. Include at least one page before rebuilding the final video.
          </div>
        )}

        {loading ? (
          <div className="py-20 flex items-center justify-center gap-2 text-xs text-slate-400">
            <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
            Loading generated pages...
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {pagesList.map((pg) => {
              const isBusy = Boolean(busyPage[pg.page_number]);
              const pgErr = pageErrors[pg.page_number];
              const pgOk = pageSuccess[pg.page_number];
              const isPending = Boolean(pendingPages[pg.page_number]);

              return (
                <div
                  key={pg.page_number}
                  className={`border rounded-xl p-4 flex flex-col sm:flex-row gap-4 transition ${
                    pg.skipped
                      ? "border-slate-800/60 bg-[#0d121d] opacity-75"
                      : isPending
                      ? "border-amber-700/70 bg-[#111827]"
                      : "border-slate-800 bg-[#111827]"
                  }`}
                >
                  {/* Full-page fitted preview image */}
                  <div className="w-full sm:w-36 h-48 rounded-lg bg-[#0b0f17] border border-slate-800 flex items-center justify-center overflow-hidden shrink-0">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={`/api/pdf/projects/${projectId}/pages/${pg.page_number}/image`}
                      alt={`Page ${pg.page_number}`}
                      className="max-w-full max-h-full object-contain"
                      loading="lazy"
                    />
                  </div>

                  {/* Prompt-based controls (NO raw script textarea) */}
                  <div className="flex-1 min-w-0 flex flex-col justify-between gap-3">
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <span className="text-xs font-mono font-semibold text-slate-100">
                          Page {pg.page_number}
                          {!pg.skipped && pg.duration_sec ? ` • ${pg.duration_sec.toFixed(1)}s` : ""}
                        </span>

                        <div className="flex items-center gap-1.5">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                              pg.skipped
                                ? "bg-slate-800 text-slate-400 border-slate-700"
                                : isPending
                                ? "bg-amber-950/60 text-amber-300 border-amber-700/70"
                                : "bg-emerald-950/50 text-emerald-300 border-emerald-800/70"
                            }`}
                          >
                            {pg.skipped ? "Skipped" : isPending ? "Pending rebuild" : "Included"}
                          </span>
                          {pg.model_used && (
                            <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-slate-300 border border-slate-700">
                              {pg.model_used}
                            </span>
                          )}
                        </div>
                      </div>

                      {pgOk && (
                        <div className="text-[11px] text-emerald-200 bg-emerald-950/50 border border-emerald-700/70 rounded px-2.5 py-1.5 flex items-center gap-1.5">
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                          <span>{pgOk}</span>
                        </div>
                      )}

                      {pg.last_prompt && (
                        <div className="text-[10px] font-mono text-sky-300/90 bg-sky-950/30 border border-sky-900/60 rounded px-2 py-1 truncate">
                          Last prompt: {pg.last_prompt}
                        </div>
                      )}

                      <textarea
                        rows={3}
                        disabled={isBusy}
                        value={prompts[pg.page_number] || ""}
                        onChange={(e) =>
                          setPrompts((prev) => ({ ...prev, [pg.page_number]: e.target.value }))
                        }
                        placeholder="Tell AI what to say and how to say it for this page (e.g., 'Skip credits and jump to the story', or exact lines)..."
                        className="w-full p-2.5 rounded-md bg-[#0b0f17] border border-slate-700 focus:border-sky-500 focus:outline-none text-xs text-slate-100 resize-none"
                      />

                      <div className="grid grid-cols-2 gap-2">
                        <select
                          disabled={isBusy}
                          value={pageVoices[pg.page_number] ?? pg.voice_id ?? deepgramVoices[0]?.id ?? "flux-haley-en"}
                          onChange={(e) =>
                            setPageVoices((prev) => ({ ...prev, [pg.page_number]: e.target.value }))
                          }
                          className="px-2 py-1.5 rounded bg-[#0b0f17] border border-slate-700 text-[11px] text-slate-100"
                        >
                          {deepgramVoices.map((v) => (
                            <option key={v.id} value={v.id}>
                              {v.name}
                            </option>
                          ))}
                        </select>

                        <select
                          disabled={isBusy}
                          value={pageExpr[pg.page_number] ?? pg.expressivity}
                          onChange={(e) =>
                            setPageExpr((prev) => ({
                              ...prev,
                              [pg.page_number]: Number(e.target.value),
                            }))
                          }
                          className="px-2 py-1.5 rounded bg-[#0b0f17] border border-slate-700 text-[11px] font-mono text-slate-100"
                        >
                          {EXPRESSIVITY_TICKS.map((t) => (
                            <option key={t.value} value={t.value}>
                              {t.label}
                            </option>
                          ))}
                        </select>
                      </div>

                      {pgErr && (
                        <div className="text-[11px] text-red-300 bg-red-950/40 border border-red-800/70 rounded px-2 py-1">
                          {pgErr}
                        </div>
                      )}
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleRegeneratePage(pg)}
                        className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-white text-xs font-semibold transition"
                      >
                        {isBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                        {isBusy ? "Working..." : "Regenerate Page"}
                      </button>

                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleToggleSkip(pg)}
                        className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border text-xs font-medium transition ${
                          pg.skipped
                            ? "border-emerald-700 bg-emerald-950/50 hover:bg-emerald-900/60 text-emerald-200"
                            : "border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-300"
                        }`}
                      >
                        {pg.skipped ? <PlusCircle className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                        {pg.skipped ? "Include" : "Skip"}
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </AppShell>
  );
}
