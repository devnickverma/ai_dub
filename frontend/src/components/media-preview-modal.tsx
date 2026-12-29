"use client";

import React, { useEffect } from "react";
import Link from "next/link";
import { ChevronLeft, ChevronRight, Download, Pencil, X } from "lucide-react";
import { api } from "@/lib/api";

export interface PreviewGalleryItem {
  kind: "pdf" | "video";
  id: string;
  title: string;
  description: string;
  metaLine: string;
}

interface MediaPreviewModalProps {
  items: PreviewGalleryItem[];
  currentIndex: number;
  onSelectIndex: (index: number) => void;
  onClose: () => void;
}

export function MediaPreviewModal({
  items,
  currentIndex,
  onSelectIndex,
  onClose,
}: MediaPreviewModalProps) {
  const item = items[currentIndex] || null;

  useEffect(() => {
    if (!item) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "ArrowLeft" && items.length > 1) {
        onSelectIndex((currentIndex - 1 + items.length) % items.length);
      }
      if (e.key === "ArrowRight" && items.length > 1) {
        onSelectIndex((currentIndex + 1) % items.length);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [item, items.length, currentIndex, onSelectIndex, onClose]);

  if (!item) return null;

  const videoSrc =
    item.kind === "pdf"
      ? `/api/pdf/projects/${item.id}/video`
      : api.getDubbedVideoUrl(item.id);

  const downloadHref =
    item.kind === "pdf"
      ? `/api/pdf/projects/${item.id}/video?download=1`
      : api.getDubbedVideoUrl(item.id, undefined, true);

  const regenerateHref =
    item.kind === "pdf"
      ? `/studio/pdf?project=${encodeURIComponent(item.id)}`
      : `/studio/video?project=${encodeURIComponent(item.id)}`;

  const lineEditHref =
    item.kind === "pdf"
      ? `/studio/pdf/${item.id}/edit`
      : `/studio/video/${item.id}/edit`;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Preview ${item.title}`}
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-4xl rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface)] shadow-2xl overflow-hidden flex flex-col"
      >
        <div className="px-5 py-3.5 border-b border-[var(--border-hairline)] flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-mono border uppercase ${
                  item.kind === "pdf" ? "pill-pdf" : "pill-video"
                }`}
              >
                {item.kind === "pdf" ? "PDF" : "Video"}
              </span>
              <h2 className="text-sm font-semibold text-[var(--text-primary)] truncate">{item.title}</h2>
            </div>
            <p className="text-[11px] font-mono text-[var(--text-muted)] truncate mt-0.5">{item.metaLine}</p>
          </div>
          <button
            type="button"
            aria-label="Close preview"
            onClick={onClose}
            className="p-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="bg-black flex items-center justify-center max-h-[65vh]">
          <video
            key={`${item.kind}-${item.id}`}
            controls
            autoPlay
            playsInline
            src={videoSrc}
            className="w-full max-h-[65vh] object-contain"
          />
        </div>

        <div className="px-5 py-3.5 border-t border-[var(--border-hairline)] flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={items.length <= 1}
              onClick={() => onSelectIndex((currentIndex - 1 + items.length) % items.length)}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] text-xs text-[var(--text-primary)] disabled:opacity-40"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              Prev
            </button>
            <span className="text-[11px] font-mono text-[var(--text-muted)]">
              {currentIndex + 1} / {items.length}
            </span>
            <button
              type="button"
              disabled={items.length <= 1}
              onClick={() => onSelectIndex((currentIndex + 1) % items.length)}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] text-xs text-[var(--text-primary)] disabled:opacity-40"
            >
              Next
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <Link
              href={lineEditHref}
              onClick={onClose}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] hover:border-[var(--border-hover)] text-xs font-medium text-[var(--text-primary)] transition"
            >
              <Pencil className="w-3.5 h-3.5" />
              Edit Lines
            </Link>
            <Link
              href={regenerateHref}
              onClick={onClose}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-2)] hover:border-[var(--border-hover)] text-xs font-medium text-[var(--text-primary)] transition"
            >
              Edit / Regenerate
            </Link>
            <a
              href={downloadHref}
              download
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[var(--accent)] hover:opacity-90 text-xs font-semibold text-white transition"
            >
              <Download className="w-3.5 h-3.5" />
              Download MP4
            </a>
          </div>
        </div>
      </div>
    </div>
  );
}
