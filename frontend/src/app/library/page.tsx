"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  BookOpen,
  Download,
  ExternalLink,
  Film,
  FolderOpen,
  Loader2,
  MoreVertical,
  Pencil,
  Play,
  Trash2,
  Type,
} from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { ConfirmDeleteModal } from "@/components/confirm-delete-modal";
import { MediaPreviewModal, PreviewGalleryItem } from "@/components/media-preview-modal";
import { RenameProjectModal } from "@/components/rename-project-modal";
import { api, formatUiError, PdfProjectSummaryOut, VideoProjectSummaryOut } from "@/lib/api";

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
  completedAt?: string | null;
  scriptsDone?: number;
  audioDone?: number;
  clipsDone?: number;
  totalPages?: number;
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
  return "Colab GPU";
}

function isActiveQueueStatus(status: string | null | undefined): boolean {
  const s = (status || "").toLowerCase();
  return s === "pending" || s === "queued" || s === "processing" || s === "generating" || s === "running";
}

function formatTimestamp(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) +
    " • " +
    d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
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
      metaLine: [`${p.page_count} pages`, sz, `${p.generated_pages_count} narrated`].filter(Boolean).join(" • "),
      badgeText: "PDF",
      queueStatus: qst,
      queuePosition: p.queue_position ?? null,
      progressPct: p.progress_pct ?? 0,
      stageLabel: p.stage_label ?? null,
      etaSeconds: p.eta_seconds ?? null,
      error: p.error ?? null,
      ready: qst === "completed",
      createdAt: p.created_at,
      completedAt: p.completed_at ?? null,
      scriptsDone: p.scripts_done ?? 0,
      audioDone: p.audio_done ?? p.generated_pages_count ?? 0,
      clipsDone: p.clips_done ?? 0,
      totalPages: p.total_pages ?? p.page_count,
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
      metaLine: [formatDuration(v.duration_sec), sz, `${v.segment_count} lines`, v.target_language || "EN"]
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
      completedAt: v.completed_at ?? null,
    });
  }
  out.sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime());
  return out;
}

export default function UnifiedLibraryPage() {
  const router = useRouter();
  const [items, setItems] = useState<UnifiedItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusTab, setStatusTab] = useState<StatusTab>("all");
  const [typeFilter, setTypeFilter] = useState<TypeFilter>("all");
  const [openMenuKey, setOpenMenuKey] = useState<string | null>(null);
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const pollFailCountRef = useRef(0);

  const loadAll = useCallback(async () => {
    try {
      const [pdfRes, videoRes] = await Promise.allSettled([
        api.listPdfProjects(),
        api.listVideoProjects(),
      ]);
      const pdfs = pdfRes.status === "fulfilled" ? pdfRes.value : [];
      const videos = videoRes.status === "fulfilled" ? videoRes.value : [];
      if (pdfRes.status === "rejected" && videoRes.status === "rejected") {
        throw pdfRes.reason;
      }
      pollFailCountRef.current = 0;
      setItems(toUnified(pdfs, videos));
      setErrorMsg(null);
    } catch (err) {
      pollFailCountRef.current += 1;
      if (pollFailCountRef.current >= 5) {
        const msg = formatUiError(err, "Failed to load library.");
        if (msg) setErrorMsg(msg);
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const hasActiveJobs = useMemo(
    () => items.some((i) => isActiveQueueStatus(i.queueStatus)),
    [items]
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const pollTimer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void loadAll().catch(() => {});
    }, 2500);
    const etaTimer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      setItems((prev) =>
        prev.map((it) => {
          if (it.queueStatus !== "processing" || !it.etaSeconds) return it;
          if (it.etaSeconds <= 5) {
            return { ...it, etaSeconds: 10 };
          }
          return { ...it, etaSeconds: it.etaSeconds - 1 };
        })
      );
    }, 1000);
    return () => {
      clearInterval(pollTimer);
      clearInterval(etaTimer);
    };
  }, [hasActiveJobs, loadAll]);

  async function handleCancel(item: UnifiedItem) {
    setErrorMsg(null);
    try {
      if (item.kind === "pdf") await api.cancelPdfJob(item.id);
      else await api.cancelVideoJob(item.id);
      await loadAll();
    } catch (err) {
      const msg = formatUiError(err, "Could not stop job.");
      if (msg) setErrorMsg(msg);
    }
  }

  async function handleDelete(item: UnifiedItem) {
    setErrorMsg(null);
    try {
      if (item.kind === "pdf") await api.deletePdfProject(item.id);
      else await api.deleteVideoProject(item.id);
      await loadAll();
    } catch (err) {
      const msg = formatUiError(err, "Delete failed.");
      if (msg) setErrorMsg(msg);
    }
  }

  const [deleteTarget, setDeleteTarget] = useState<UnifiedItem | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [renameTarget, setRenameTarget] = useState<UnifiedItem | null>(null);
  const [renaming, setRenaming] = useState(false);
  const [renameError, setRenameError] = useState<string | null>(null);

  useEffect(() => {
    if (!openMenuKey) return;
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest("[data-card-menu-root]")) return;
      setOpenMenuKey(null);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpenMenuKey(null);
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [openMenuKey]);

  async function confirmDeleteItem() {
    if (!deleteTarget) return;
    setDeleting(true);
    await handleDelete(deleteTarget);
    setDeleting(false);
    setDeleteTarget(null);
  }

  async function confirmRenameItem(nextTitle: string) {
    if (!renameTarget) return;
    setRenaming(true);
    setRenameError(null);
    try {
      const updated =
        renameTarget.kind === "pdf"
          ? await api.renamePdfProject(renameTarget.id, nextTitle)
          : await api.renameVideoProject(renameTarget.id, nextTitle);
      setItems((prev) =>
        prev.map((it) =>
          it.kind === renameTarget.kind && it.id === renameTarget.id ? { ...it, title: updated.title } : it
        )
      );
      setRenameTarget(null);
    } catch (err) {
      const msg = formatUiError(err, "Failed to rename project.");
      if (msg) setRenameError(msg);
    } finally {
      setRenaming(false);
    }
  }

  const filtered = useMemo(() => {
    return items.filter((it) => {
      if (typeFilter !== "all" && it.kind !== typeFilter) return false;
      if (statusTab === "active") return isActiveQueueStatus(it.queueStatus);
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
            <h1 className="text-2xl font-bold text-[var(--text-primary)] tracking-tight">Project Library &amp; Queue</h1>
            <p className="text-xs text-[var(--text-muted)] mt-0.5">
              Track active PDF narrations and video dubbing jobs, click any ready project to preview, or use the menu to edit, rename, download, or delete.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Link
              href="/studio/pdf"
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border pill-pdf text-xs font-semibold transition hover:opacity-90"
            >
              <BookOpen className="w-3.5 h-3.5" />
              New PDF
            </Link>
            <Link
              href="/studio/video"
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-white text-xs font-semibold transition"
            >
              <Film className="w-3.5 h-3.5" />
              New Video
            </Link>
          </div>
        </div>

        <div className="flex items-center justify-between flex-wrap gap-3 border border-[var(--border-hairline)] bg-[var(--surface)] rounded-xl p-3">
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
                    ? "bg-[var(--accent)] text-white"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--surface-2)]"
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
                    ? "border-[var(--accent)]/50 bg-[var(--accent)]/15 text-[var(--text-primary)]"
                    : "border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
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
          <div className="py-16 text-center text-xs font-mono text-[var(--text-muted)] flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-[var(--text-primary)]" />
            Loading library...
          </div>
        ) : filtered.length === 0 ? (
          <div className="border border-[var(--border-hairline)] bg-[var(--surface)] rounded-xl py-14 text-center space-y-2">
            <FolderOpen className="w-8 h-8 text-[var(--text-muted)] mx-auto" />
            <p className="text-xs text-[var(--text-muted)]">No projects match this filter.</p>
          </div>
        ) : (
          <div className="space-y-3">
            {filtered.map((item) => {
              const itemKey = `${item.kind}-${item.id}`;
              const isAct = isActiveQueueStatus(item.queueStatus);
              const isPend = item.queueStatus === "pending" || item.queueStatus === "queued";
              const isProc = isAct && !isPend;
              const etaTxt = formatEta(item.etaSeconds);
              const openHref = item.kind === "pdf" ? `/studio/pdf?project=${item.id}` : `/studio/video?project=${item.id}`;
              const editHref = item.kind === "pdf" ? `/studio/pdf/${item.id}/edit` : `/studio/video/${item.id}/edit`;
              const dlHref =
                item.kind === "pdf"
                  ? `/api/pdf/projects/${item.id}/video?download=1`
                  : api.getDubbedVideoUrl(item.id, undefined, true);
              const menuOpen = openMenuKey === itemKey;

              const readyItems: PreviewGalleryItem[] = filtered
                .filter((x) => x.ready)
                .map((x) => ({
                  kind: x.kind,
                  id: x.id,
                  title: x.title,
                  description: x.description,
                  metaLine: x.metaLine,
                }));
              const readyIdx = readyItems.findIndex((x) => x.kind === item.kind && x.id === item.id);

              return (
                <div
                  key={itemKey}
                  role={item.ready ? "button" : undefined}
                  tabIndex={item.ready ? 0 : undefined}
                  onClick={
                    item.ready
                      ? () => {
                          setOpenMenuKey(null);
                          if (readyIdx >= 0) setPreviewIndex(readyIdx);
                        }
                      : undefined
                  }
                  onKeyDown={
                    item.ready
                      ? (e) => {
                          if (e.target !== e.currentTarget) return;
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            setOpenMenuKey(null);
                            if (readyIdx >= 0) setPreviewIndex(readyIdx);
                          }
                        }
                      : undefined
                  }
                  className={`group border border-[var(--border-hairline)] bg-[var(--surface)] rounded-xl p-4 space-y-3 transition ${
                    item.ready
                      ? "cursor-pointer hover:border-[var(--border-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
                      : ""
                  }`}
                >
                  <div className="flex items-start justify-between gap-3 flex-wrap">
                    <div className="flex items-start gap-3 min-w-0 flex-1">
                      <div
                        className={`relative w-9 h-9 rounded-lg border flex items-center justify-center shrink-0 mt-0.5 ${
                          item.kind === "pdf" ? "pill-pdf" : "pill-video"
                        }`}
                      >
                        {item.kind === "pdf" ? (
                          <BookOpen
                            className={`w-4 h-4 transition-opacity ${item.ready ? "group-hover:opacity-0" : ""}`}
                          />
                        ) : (
                          <Film
                            className={`w-4 h-4 transition-opacity ${item.ready ? "group-hover:opacity-0" : ""}`}
                          />
                        )}
                        {item.ready && (
                          <Play className="w-4 h-4 fill-current absolute opacity-0 group-hover:opacity-100 transition-opacity" />
                        )}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-semibold text-[var(--text-primary)] truncate">
                            {item.title}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                              item.kind === "pdf" ? "pill-pdf" : "pill-video"
                            }`}
                          >
                            {item.badgeText}
                          </span>
                        </div>
                        <p className="text-xs text-[var(--text-muted)] mt-0.5">{item.description}</p>
                        <div className="text-[11px] font-mono text-[var(--text-muted)] mt-1">
                          {item.metaLine} &bull; Uploaded {formatTimestamp(item.createdAt)}
                          {item.ready ? ` • Completed ${formatTimestamp(item.completedAt || item.createdAt)}` : ""}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <span
                        className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                          item.queueStatus === "failed"
                            ? "pill-failed"
                            : isAct
                            ? "pill-active"
                            : item.ready
                            ? "pill-ready"
                            : "bg-[var(--surface-2)] border-[var(--border-hairline)] text-[var(--text-muted)]"
                        }`}
                      >
                        {item.ready && !isAct && item.queueStatus !== "failed" && (
                          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                        )}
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

                      {!isAct && (
                        <div
                          className="relative"
                          data-card-menu-root
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            aria-label={`Actions for ${item.title}`}
                            aria-haspopup="menu"
                            aria-expanded={menuOpen}
                            onClick={() => setOpenMenuKey(menuOpen ? null : itemKey)}
                            className="p-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] hover:border-[var(--border-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
                          >
                            <MoreVertical className="w-4 h-4" />
                          </button>

                          {menuOpen && (
                            <div
                              role="menu"
                              aria-label={`Menu for ${item.title}`}
                              className="absolute right-0 mt-1.5 w-48 rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-2)] shadow-2xl p-1 z-30 space-y-0.5"
                            >
                              {item.ready ? (
                                <button
                                  type="button"
                                  role="menuitem"
                                  onClick={() => {
                                    setOpenMenuKey(null);
                                    if (readyIdx >= 0) setPreviewIndex(readyIdx);
                                  }}
                                  className="w-full flex items-center gap-2 px-3 py-2 text-xs text-[var(--text-primary)] hover:bg-[var(--surface-2)] transition text-left"
                                >
                                  <Play className="w-3.5 h-3.5" />
                                  <span>Preview</span>
                                </button>
                              ) : (
                                <Link
                                  role="menuitem"
                                  href={openHref}
                                  onClick={() => setOpenMenuKey(null)}
                                  className="flex items-center gap-2 px-3 py-2 text-xs text-[var(--text-primary)] hover:bg-[var(--surface-2)] transition"
                                >
                                  <ExternalLink className="w-3.5 h-3.5" />
                                  <span>Open &amp; Configure</span>
                                </Link>
                              )}

                              {item.ready && (
                                <Link
                                  role="menuitem"
                                  href={editHref}
                                  onClick={() => setOpenMenuKey(null)}
                                  className="flex items-center gap-2 px-3 py-2 text-xs text-[var(--text-primary)] hover:bg-[var(--surface-2)] transition"
                                >
                                  <Pencil className="w-3.5 h-3.5" />
                                  <span>Edit</span>
                                </Link>
                              )}

                              <button
                                type="button"
                                role="menuitem"
                                onClick={() => {
                                  setOpenMenuKey(null);
                                  setRenameError(null);
                                  setRenameTarget(item);
                                }}
                                className="w-full flex items-center gap-2 px-3 py-2 text-xs text-[var(--text-primary)] hover:bg-[var(--surface-2)] transition text-left"
                              >
                                <Type className="w-3.5 h-3.5" />
                                <span>Rename</span>
                              </button>

                              {item.ready && (
                                <a
                                  role="menuitem"
                                  href={dlHref}
                                  onClick={() => setOpenMenuKey(null)}
                                  className="flex items-center gap-2 px-3 py-2 text-xs text-[var(--text-primary)] hover:bg-[var(--surface-2)] transition"
                                >
                                  <Download className="w-3.5 h-3.5" />
                                  <span>Download</span>
                                </a>
                              )}

                              <div className="my-1 border-t border-[var(--border-hairline)]" />

                              <button
                                type="button"
                                role="menuitem"
                                onClick={() => {
                                  setOpenMenuKey(null);
                                  setDeleteTarget(item);
                                }}
                                className="w-full flex items-center gap-2 px-3 py-2 text-xs text-red-400 hover:bg-red-950/40 transition text-left"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                                <span>Delete</span>
                              </button>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>

                  {isAct && (
                    <div className="space-y-1.5 bg-[var(--surface-2)] border border-[var(--border-hairline)] rounded-lg p-3">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="inline-flex items-center gap-1.5 text-[var(--text-primary)] font-medium">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          {item.stageLabel || (isPend ? "Waiting in queue..." : "Processing...")}
                        </span>
                        <span className="font-mono text-[var(--text-muted)]">
                          {item.progressPct}%{etaTxt ? ` • ${etaTxt}` : ""}
                        </span>
                      </div>
                      <div className="w-full h-1.5 rounded-full bg-[var(--border-hairline)] overflow-hidden">
                        <div
                          className="h-full bg-[var(--text-primary)] transition-all duration-300"
                          style={{ width: `${item.progressPct}%` }}
                        />
                      </div>
                      {item.kind === "pdf" && (item.totalPages || 0) > 0 && (
                        <div className="flex items-center gap-3 text-[10px] font-mono text-[var(--text-muted)] pt-0.5">
                          <span>Scripts {item.scriptsDone ?? 0}/{item.totalPages}</span>
                          <span>Narrated {item.audioDone ?? 0}/{item.totalPages}</span>
                          <span>Videos {item.clipsDone ?? 0}/{item.totalPages}</span>
                        </div>
                      )}
                    </div>
                  )}

                  {item.error && item.queueStatus === "failed" && (
                    <div className="text-xs text-red-300 bg-red-950/30 border border-red-900/60 rounded-lg px-3 py-2">
                      {item.error}
                    </div>
                  )}

                  {isAct && (
                    <div className="flex items-center justify-end gap-2">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleCancel(item);
                        }}
                        className="px-3 py-1.5 rounded-lg border border-red-800/80 bg-red-950/40 hover:bg-red-900/50 text-xs font-semibold text-red-200 transition"
                      >
                        {isProc ? "Stop Generation" : "Cancel"}
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
      <RenameProjectModal
        open={Boolean(renameTarget)}
        initialTitle={renameTarget?.title || ""}
        itemLabel={renameTarget?.kind === "pdf" ? "PDF project" : "video project"}
        busy={renaming}
        error={renameError}
        onCancel={() => {
          if (!renaming) {
            setRenameError(null);
            setRenameTarget(null);
          }
        }}
        onConfirm={confirmRenameItem}
      />
      <ConfirmDeleteModal
        open={Boolean(deleteTarget)}
        title={deleteTarget?.title || ""}
        itemLabel={deleteTarget?.kind === "pdf" ? "PDF project" : "video project"}
        busy={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={confirmDeleteItem}
      />
      {previewIndex !== null && (
        <MediaPreviewModal
          items={filtered
            .filter((x) => x.ready)
            .map((x) => ({
              kind: x.kind,
              id: x.id,
              title: x.title,
              description: x.description,
              metaLine: x.metaLine,
            }))}
          currentIndex={previewIndex}
          onSelectIndex={setPreviewIndex}
          onClose={() => setPreviewIndex(null)}
        />
      )}
    </AppShell>
  );
}
