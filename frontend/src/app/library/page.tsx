"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { BookOpen, Download, Film, FolderOpen, Loader2, Pencil, Trash2 } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { ConfirmDeleteModal } from "@/components/confirm-delete-modal";
import { api, ApiError, PdfProjectSummaryOut, VideoProjectSummaryOut } from "@/lib/api";

type StatusTab = "all" | "active" | "completed" | "stopped_failed";
type TypeFilter = "all" | "pdf" | "video";

interface UnifiedItem {
  kind: "pdf" | "video";
  id: string;
  title: string;
  description: string;
  metaLine: string;
  badgeText: string;
  queueStatus: string;
  queuePosition: number | null;
  progressPct: number;
  stageLabel: string | null;
  etaSeconds: number | null;
  error: string | null;
  ready: boolean;
  createdAt: string;
}

function formatEta(sec: number | null): string | null {
  if (!sec || !Number.isFinite(sec) || sec <= 0) return null;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return m > 0 ? `~${m}m ${s}s remaining` : `~${s}s remaining`;
}

function formatBytes(bytes: number | null | undefined): string | null {
  if (!bytes || !Number.isFinite(bytes)) return null;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDuration(sec: number | null | undefined): string {
  if (!sec || !Number.isFinite(sec)) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function modeLabel(eng: string | undefined): string {
  if (eng === "colab_indextts") return "Colab GPU";
  return "Deepgram";
}

function toUnified(pdfs: PdfProjectSummaryOut[], videos: VideoProjectSummaryOut[]): UnifiedItem[] {
  const out: UnifiedItem[] = [];
  for (const p of pdfs) {
    const qst = p.queue_status || "idle";
    const sz = formatBytes(p.file_size_bytes);
    out.push({
      kind: "pdf",
      id: p.id,
      title: p.title,
      description: p.description || `${p.page_count} pages`,
      metaLine: [
        `${p.page_count} pages`,
        sz,
        `${p.generated_pages_count} narrated`,
        new Date(p.created_at).toLocaleDateString(),
      ]
        .filter(Boolean)
        .join(" • "),
      badgeText: "PDF",
      queueStatus: qst,
      queuePosition: p.queue_position ?? null,
      progressPct: p.progress_pct ?? 0,
      stageLabel: p.stage_label ?? null,
      etaSeconds: p.eta_seconds ?? null,
      error: p.error ?? null,
      ready: qst === "completed",
      createdAt: p.created_at,
    });
  }
  for (const v of videos) {
    const qst = v.queue_status || (v.video_ready ? "completed" : "idle");
    const sz = formatBytes(v.file_size_bytes);
    out.push({
      kind: "video",
      id: v.id,
      title: v.title,
      description: v.description || "Uploaded video project",
      metaLine: [
        formatDuration(v.duration_sec),
        sz,
        `${v.segment_count} lines`,
        v.target_language || "EN",
        new Date(v.created_at).toLocaleDateString(),
      ]
        .filter(Boolean)
        .join(" • "),
      badgeText: `Video • ${modeLabel(v.tts_engine)}`,
      queueStatus: qst,
      queuePosition: v.queue_position ?? null,
      progressPct: v.progress_pct ?? (v.video_ready ? 100 : 0),
      stageLabel: v.stage_label ?? null,
      etaSeconds: v.eta_seconds ?? null,
      error: v.error ?? null,
      ready: v.video_ready,
      createdAt: v.created_at,
    });
  }
  out.sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime());
  return out;
}

export default function UnifiedLibraryPage() {
  const [items, setItems] = useState<UnifiedItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusTab, setStatusTab] = useState<StatusTab>("all");
  const [typeFilter, setTypeFilter] = useState<TypeFilter>("all");

  const loadAll = useCallback(async () => {
    try {
      const [pdfs, videos] = await Promise.all([api.listPdfProjects(), api.listVideoProjects()]);
      setItems(toUnified(pdfs, videos));
      setErrorMsg(null);
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Failed to load library.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  useEffect(() => {
    const hasActive = items.some((i) => i.queueStatus === "pending" || i.queueStatus === "processing");
    if (!hasActive) return;
    const pollTimer = setInterval(loadAll, 1500);
    const etaTimer = setInterval(() => {
      setItems((prev) =>
        prev.map((it) =>
          it.queueStatus === "processing" && it.etaSeconds && it.etaSeconds > 1
            ? { ...it, etaSeconds: it.etaSeconds - 1 }
            : it
        )
      );
    }, 1000);
    return () => {
      clearInterval(pollTimer);
      clearInterval(etaTimer);
    };
  }, [items, loadAll]);

  async function handleCancel(item: UnifiedItem) {
    setErrorMsg(null);
    try {
      if (item.kind === "pdf") await api.cancelPdfJob(item.id);
      else await api.cancelVideoJob(item.id);
      await loadAll();
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Could not stop job.");
    }
  }

  async function handleDelete(item: UnifiedItem) {
    setErrorMsg(null);
    try {
      if (item.kind === "pdf") await api.deletePdfProject(item.id);
      else await api.deleteVideoProject(item.id);
      await loadAll();
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Delete failed.");
    }
  }

  const [deleteTarget, setDeleteTarget] = useState<UnifiedItem | null>(null);
  const [deleting, setDeleting] = useState(false);

  async function confirmDeleteItem() {
    if (!deleteTarget) return;
    setDeleting(true);
    await handleDelete(deleteTarget);
    setDeleting(false);
    setDeleteTarget(null);
  }

  const filtered = useMemo(() => {
    return items.filter((it) => {
      if (typeFilter !== "all" && it.kind !== typeFilter) return false;
      if (statusTab === "active") return it.queueStatus === "pending" || it.queueStatus === "processing";
      if (statusTab === "completed") return it.ready || it.queueStatus === "completed";
      if (statusTab === "stopped_failed") return it.queueStatus === "cancelled" || it.queueStatus === "failed";
      return true;
    });
  }, [items, statusTab, typeFilter]);

  return (
    <AppShell>
      <div className="max-w-5xl mx-auto space-y-5">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div>
            <h1 className="text-2xl font-bold text-slate-100">Project Library &amp; Queue</h1>
            <p className="text-xs text-slate-400 mt-0.5">
              Track active PDF narrations and video dubbing jobs, manage the queue, and open finished media.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Link
              href="/studio/pdf"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition"
            >
              <BookOpen className="w-3.5 h-3.5" />
              New PDF
            </Link>
            <Link
              href="/studio/video"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold transition"
            >
              <Film className="w-3.5 h-3.5" />
              New Video
            </Link>
          </div>
        </div>

        <div className="flex items-center justify-between flex-wrap gap-3 border border-slate-800 bg-[#111827] rounded-xl p-3">
          <div className="flex items-center gap-1.5 flex-wrap">
            {(
              [
                { id: "all", label: "All" },
                { id: "active", label: "Active / Pending" },
                { id: "completed", label: "Completed" },
                { id: "stopped_failed", label: "Stopped / Failed" },
              ] as { id: StatusTab; label: string }[]
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setStatusTab(t.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                  statusTab === t.id
                    ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1">
            {(
              [
                { id: "all", label: "All Types" },
                { id: "pdf", label: "PDF" },
                { id: "video", label: "Video" },
              ] as { id: TypeFilter; label: string }[]
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setTypeFilter(f.id)}
                className={`px-2.5 py-1 rounded-md text-[11px] font-mono border transition ${
                  typeFilter === f.id
                    ? "border-sky-500/50 bg-sky-500/15 text-sky-300"
                    : "border-slate-800 bg-[#0b0f17] text-slate-400 hover:text-slate-200"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {errorMsg && (
          <div className="px-4 py-2.5 rounded-lg border border-red-800 bg-red-950/40 text-xs text-red-200">
            {errorMsg}
          </div>
        )}

        {loading ? (
          <div className="py-16 text-center text-xs font-mono text-slate-400 flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
            Loading library...
          </div>
        ) : filtered.length === 0 ? (
          <div className="border border-slate-800 bg-[#111827] rounded-xl py-14 text-center space-y-2">
            <FolderOpen className="w-8 h-8 text-slate-500 mx-auto" />
            <p className="text-xs text-slate-300">No projects match this filter.</p>
          </div>
        ) : (
          <div className="space-y-3">
            {filtered.map((item) => {
              const isProc = item.queueStatus === "processing";
              const isPend = item.queueStatus === "pending";
              const isAct = isProc || isPend;
              const etaTxt = formatEta(item.etaSeconds);
              const openHref = item.kind === "pdf" ? `/studio/pdf?project=${item.id}` : `/studio/video?project=${item.id}`;
              const editHref = item.kind === "pdf" ? `/studio/pdf/${item.id}/edit` : `/studio/video/${item.id}/edit`;
              const dlHref =
                item.kind === "pdf"
                  ? `/api/pdf/projects/${item.id}/video?download=1`
                  : api.getDubbedVideoUrl(item.id, undefined, true);

              return (
                <div key={`${item.kind}-${item.id}`} className="border border-slate-800 bg-[#111827] rounded-xl p-4 space-y-3">
                  <div className="flex items-start justify-between gap-3 flex-wrap">
                    <div className="flex items-start gap-2.5 min-w-0 flex-1">
                      {item.kind === "pdf" ? (
                        <BookOpen className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                      ) : (
                        <Film className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
                      )}
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-semibold text-slate-100 truncate">{item.title}</span>
                          <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-slate-300 border border-slate-700">
                            {item.badgeText}
                          </span>
                        </div>
                        <p className="text-xs text-slate-400 mt-0.5">{item.description}</p>
                        <div className="text-[11px] font-mono text-slate-400 mt-1">
                          {item.metaLine} &bull; Uploaded {new Date(item.createdAt).toLocaleString()}
                        </div>
                      </div>
                    </div>

                    <span
                      className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono border shrink-0 ${
                        isProc
                          ? "bg-sky-950/60 border-sky-700 text-sky-300"
                          : isPend
                          ? "bg-amber-950/60 border-amber-700 text-amber-300"
                          : item.queueStatus === "cancelled"
                          ? "bg-slate-900 border-slate-700 text-slate-400"
                          : item.queueStatus === "failed"
                          ? "bg-red-950/60 border-red-800 text-red-300"
                          : item.ready
                          ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                          : "bg-slate-900 border-slate-700 text-slate-400"
                      }`}
                    >
                      {isProc
                        ? item.kind === "pdf"
                          ? "Narrating PDF"
                          : "Video Generating"
                        : isPend
                        ? `Pending (Queue #${item.queuePosition ?? 1})`
                        : item.queueStatus === "cancelled"
                        ? "Stopped"
                        : item.queueStatus === "failed"
                        ? "Failed"
                        : item.ready
                        ? "Ready"
                        : "Uploaded"}
                    </span>
                  </div>

                  {isAct && (
                    <div className="space-y-1.5 bg-[#0b0f17] border border-slate-800/80 rounded-lg p-3">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="inline-flex items-center gap-1.5 text-sky-300 font-medium">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          {item.stageLabel || (isPend ? "Waiting in queue..." : "Processing...")}
                        </span>
                        <span className="font-mono text-slate-300">
                          {item.progressPct}%{etaTxt ? ` • ${etaTxt}` : ""}
                        </span>
                      </div>
                      <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-sky-500 transition-all duration-300"
                          style={{ width: `${item.progressPct}%` }}
                        />
                      </div>
                    </div>
                  )}

                  {item.error && item.queueStatus === "failed" && (
                    <div className="text-xs text-red-300 bg-red-950/30 border border-red-900/60 rounded-lg px-3 py-2">
                      {item.error}
                    </div>
                  )}

                  <div className="flex items-center justify-end gap-2 flex-wrap">
                    {isAct ? (
                      <button
                        type="button"
                        onClick={() => handleCancel(item)}
                        className="px-3 py-1.5 rounded-lg border border-red-800/80 bg-red-950/40 hover:bg-red-900/50 text-xs font-semibold text-red-200 transition"
                      >
                        {isProc ? "Stop Generation" : "Cancel"}
                      </button>
                    ) : (
                      <>
                        <Link
                          href={openHref}
                          className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-100 transition"
                        >
                          {item.ready ? "Preview" : "Open & Configure"}
                        </Link>
                        {item.ready && (
                          <>
                            <Link
                              href={editHref}
                              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-700 hover:bg-slate-800 text-xs text-slate-200 transition"
                            >
                              <Pencil className="w-3 h-3" />
                              Edit
                            </Link>
                            <a
                              href={dlHref}
                              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition"
                            >
                              <Download className="w-3 h-3" />
                              Download
                            </a>
                          </>
                        )}
                        <button
                          type="button"
                          onClick={() => setDeleteTarget(item)}
                          aria-label="Delete project"
                          className="p-1.5 rounded-lg border border-white/10 hover:border-red-500/50 text-slate-400 hover:text-red-300 transition"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
      <ConfirmDeleteModal
        open={Boolean(deleteTarget)}
        title={deleteTarget?.title || ""}
        itemLabel={deleteTarget?.kind === "pdf" ? "PDF project" : "video project"}
        busy={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={confirmDeleteItem}
      />
    </AppShell>
  );
}
