"use client";

import React, { useEffect, useRef, useState } from "react";
import { Loader2, Pencil, X } from "lucide-react";

interface RenameProjectModalProps {
  open: boolean;
  initialTitle: string;
  itemLabel?: string;
  busy?: boolean;
  error?: string | null;
  onCancel: () => void;
  onConfirm: (nextTitle: string) => void;
}

export function RenameProjectModal({
  open,
  initialTitle,
  itemLabel = "project",
  busy = false,
  error = null,
  onCancel,
  onConfirm,
}: RenameProjectModalProps) {
  const [title, setTitle] = useState(initialTitle);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setTitle(initialTitle);
    const id = requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });
    return () => cancelAnimationFrame(id);
  }, [open, initialTitle]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) {
        onCancel();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, busy, onCancel]);

  if (!open) return null;

  const trimmed = title.trim();

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!trimmed || busy) return;
    onConfirm(trimmed);
  }

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={() => {
        if (!busy) onCancel();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="rename-project-title"
        onClick={(e) => e.stopPropagation()}
        className="max-w-md w-full rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface)] shadow-2xl overflow-hidden"
      >
        <div className="px-5 py-4 border-b border-[var(--border-hairline)] flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="p-1.5 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-[var(--text-primary)]">
              <Pencil className="w-4 h-4" />
            </div>
            <h3 id="rename-project-title" className="text-sm font-semibold text-[var(--text-primary)]">
              Rename {itemLabel}
            </h3>
          </div>
          <button
            type="button"
            disabled={busy}
            aria-label="Close rename dialog"
            onClick={onCancel}
            className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--surface-2)] transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="p-5 space-y-3">
            <label htmlFor="rename-project-input" className="block text-xs font-medium text-[var(--text-muted)]">
              Project title
            </label>
            <input
              ref={inputRef}
              id="rename-project-input"
              type="text"
              required
              maxLength={255}
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              disabled={busy}
              className="w-full bg-[var(--canvas)] border border-[var(--border-hairline)] rounded-lg px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-zinc-400 transition"
            />
            {error && (
              <p className="text-xs text-red-400">{error}</p>
            )}
          </div>

          <div className="px-5 py-3.5 border-t border-[var(--border-hairline)] bg-[var(--surface-2)] flex items-center justify-end gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={onCancel}
              className="px-3.5 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface)] hover:bg-[var(--surface-2)] text-xs font-medium text-[var(--text-primary)] transition"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy || !trimmed}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-[var(--action-bg)] hover:opacity-90 disabled:opacity-50 text-xs font-semibold text-[var(--action-fg)] transition"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
              {busy ? "Saving..." : "Save Name"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
