"use client";

import React, { useEffect, useId, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

export interface StudioSelectOption<T extends string = string> {
  value: T;
  label: string;
  description?: string;
  icon?: React.ReactNode;
}

interface StudioSelectProps<T extends string = string> {
  label?: string;
  value: T;
  options: StudioSelectOption<T>[];
  onChange: (value: T) => void;
  disabled?: boolean;
  placeholder?: string;
  className?: string;
}

export function StudioSelect<T extends string = string>({
  label,
  value,
  options,
  onChange,
  disabled = false,
  placeholder = "Select an option",
  className = "",
}: StudioSelectProps<T>) {
  const [open, setOpen] = useState(false);
  const [highlightedIndex, setHighlightedIndex] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const listId = useId();
  const labelId = useId();

  const selectedIndex = options.findIndex((o) => o.value === value);
  const selected = selectedIndex >= 0 ? options[selectedIndex] : undefined;

  useEffect(() => {
    if (!open) return;
    setHighlightedIndex(selectedIndex >= 0 ? selectedIndex : 0);

    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setHighlightedIndex((prev) => (prev + 1) % Math.max(1, options.length));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setHighlightedIndex((prev) => (prev - 1 + Math.max(1, options.length)) % Math.max(1, options.length));
      } else if (e.key === "Enter") {
        e.preventDefault();
        const opt = options[highlightedIndex];
        if (opt) {
          onChange(opt.value);
          setOpen(false);
        }
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open, options, highlightedIndex, selectedIndex, onChange]);

  return (
    <div ref={rootRef} className={`relative ${className}`}>
      {label && (
        <span id={labelId} className="block text-[11px] font-medium text-[var(--text-muted)] mb-1.5">
          {label}
        </span>
      )}
      <button
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-labelledby={label ? labelId : undefined}
        aria-controls={open ? listId : undefined}
        onClick={() => !disabled && setOpen((v) => !v)}
        className="w-full flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] hover:border-[var(--border-hover)] disabled:opacity-50 text-xs text-[var(--text-primary)] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
      >
        <span className="flex items-center gap-2 min-w-0 truncate">
          {selected?.icon}
          <span className="truncate font-medium">{selected ? selected.label : placeholder}</span>
        </span>
        <ChevronDown
          className={`w-3.5 h-3.5 text-[var(--text-muted)] shrink-0 transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>

      {open && (
        <div
          id={listId}
          role="listbox"
          className="absolute left-0 right-0 mt-1.5 z-40 max-h-64 overflow-y-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-2)] shadow-2xl p-1 space-y-0.5"
        >
          {options.map((opt, idx) => {
            const isSelected = opt.value === value;
            const isActive = idx === highlightedIndex;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={isSelected}
                onMouseEnter={() => setHighlightedIndex(idx)}
                onClick={() => {
                  onChange(opt.value);
                  setOpen(false);
                }}
                className={`w-full flex items-start justify-between gap-2.5 px-3 py-2 rounded-lg text-left transition ${
                  isSelected
                    ? "bg-[var(--accent)]/15 text-[var(--text-primary)]"
                    : isActive
                    ? "bg-[var(--surface)] text-[var(--text-primary)]"
                    : "text-[var(--text-primary)] hover:bg-[var(--surface)]"
                }`}
              >
                <div className="flex items-start gap-2 min-w-0">
                  {opt.icon && <span className="mt-0.5 shrink-0">{opt.icon}</span>}
                  <div className="min-w-0">
                    <div className="text-xs font-medium truncate">{opt.label}</div>
                    {opt.description && (
                      <div className="text-[11px] text-[var(--text-muted)] leading-snug mt-0.5">
                        {opt.description}
                      </div>
                    )}
                  </div>
                </div>
                {isSelected && <Check className="w-3.5 h-3.5 text-[var(--accent)] shrink-0 mt-0.5" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
