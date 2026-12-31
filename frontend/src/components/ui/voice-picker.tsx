"use client";

import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, Loader2, Play, Search, Square } from "lucide-react";
import { useVoicePreview } from "@/components/voice-preview-provider";

export interface VoicePickerOption {
  id: string;
  name: string;
  trait: string;
}

interface VoicePickerProps {
  label?: string;
  value: string;
  voices: VoicePickerOption[];
  onChange: (voiceId: string) => void;
  disabled?: boolean;
  previewSpeed?: number;
  previewExpressivity?: number;
}

const RECOMMENDED_IDS = new Set(["aura-2-thalia-en", "aura-2-apollo-en"]);
const FEMALE_IDS = new Set([
  "aura-2-thalia-en",
  "aura-2-luna-en",
  "aura-2-asteria-en",
  "aura-2-athena-en",
  "aura-2-hera-en",
  "aura-2-andromeda-en",
]);

function inferGender(v: VoicePickerOption): "Female" | "Male" {
  if (FEMALE_IDS.has(v.id) || v.name.toLowerCase().includes("female")) return "Female";
  return "Male";
}

function shortVoiceName(v: VoicePickerOption): string {
  return v.name.split("—")[0]?.trim() || v.name;
}

function extractAccent(v: VoicePickerOption): string {
  const parts = v.name.split("—");
  if (parts[1]) return parts[1].replace(/\b(Female|Male)\b/gi, "").trim();
  return "";
}

export function VoicePicker({
  label = "Narrator Voice",
  value,
  voices,
  onChange,
  disabled = false,
  previewSpeed = 1.0,
  previewExpressivity = 0,
}: VoicePickerProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const rootRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const listId = useId();
  const { playingVoiceId, loadingVoiceId, toggleVoice } = useVoicePreview();

  const selected = voices.find((v) => v.id === value) || voices[0];

  useEffect(() => {
    if (!open) return;
    setQuery("");
    const raf = requestAnimationFrame(() => searchRef.current?.focus());
    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      cancelAnimationFrame(raf);
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? voices.filter(
          (v) =>
            v.name.toLowerCase().includes(q) ||
            v.trait.toLowerCase().includes(q) ||
            v.id.toLowerCase().includes(q)
        )
      : voices;

    const recommended = filtered.filter((v) => RECOMMENDED_IDS.has(v.id));
    const female = filtered.filter((v) => !RECOMMENDED_IDS.has(v.id) && inferGender(v) === "Female");
    const male = filtered.filter((v) => !RECOMMENDED_IDS.has(v.id) && inferGender(v) === "Male");

    return [
      { title: "Recommended", items: recommended },
      { title: "Female", items: female },
      { title: "Male", items: male },
    ].filter((g) => g.items.length > 0);
  }, [voices, query]);

  const selectedPlaying = selected ? playingVoiceId === selected.id : false;
  const selectedLoading = selected ? loadingVoiceId === selected.id : false;

  return (
    <div ref={rootRef} className="relative">
      <div className="flex items-center justify-between mb-1.5">
        <span className="block text-[11px] font-medium text-[var(--text-muted)]">{label}</span>
      </div>

      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={disabled}
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-controls={open ? listId : undefined}
          onClick={() => !disabled && setOpen((v) => !v)}
          className="flex-1 min-w-0 flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] hover:border-[var(--border-hover)] disabled:opacity-50 text-xs text-[var(--text-primary)] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        >
          <span className="flex items-center gap-2 min-w-0 truncate">
            <span className="font-medium truncate">{selected ? shortVoiceName(selected) : "Select voice"}</span>
            {selected && (
              <span className="text-[11px] text-[var(--text-muted)] truncate hidden sm:inline">
                {selected.trait}
              </span>
            )}
          </span>
          <ChevronDown
            className={`w-3.5 h-3.5 text-[var(--text-muted)] shrink-0 transition-transform ${open ? "rotate-180" : ""}`}
          />
        </button>

        {selected && (
          <button
            type="button"
            aria-label={selectedPlaying ? `Stop ${shortVoiceName(selected)}` : `Audition ${shortVoiceName(selected)}`}
            onClick={() =>
              toggleVoice(selected.id, {
                speed: previewSpeed,
                expressivity: previewExpressivity,
              })
            }
            className={`inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg border text-xs font-medium shrink-0 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
              selectedPlaying
                ? "bg-[var(--accent)] border-transparent text-white"
                : "bg-[var(--surface-2)] border-[var(--border-hairline)] hover:border-[var(--border-hover)] text-[var(--text-primary)]"
            }`}
          >
            {selectedLoading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : selectedPlaying ? (
              <Square className="w-3.5 h-3.5 fill-current" />
            ) : (
              <Play className="w-3.5 h-3.5 fill-current" />
            )}
            <span className="hidden sm:inline">{selectedLoading ? "Loading" : selectedPlaying ? "Stop" : "Speak"}</span>
          </button>
        )}
      </div>

      {open && (
        <div
          id={listId}
          role="listbox"
          className="absolute left-0 right-0 mt-1.5 z-40 rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-2)] shadow-2xl overflow-hidden"
        >
          <div className="p-2 border-b border-[var(--border-hairline)] bg-[var(--surface)]">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                ref={searchRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search voices by name or style..."
                className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-[var(--surface-2)] border border-[var(--border-hairline)] text-xs text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]"
              />
            </div>
          </div>

          <div className="max-h-72 overflow-y-auto p-1.5 space-y-2">
            {groups.length === 0 ? (
              <div className="py-6 text-center text-xs text-[var(--text-muted)]">No voices match &ldquo;{query}&rdquo;</div>
            ) : (
              groups.map((grp) => (
                <div key={grp.title} className="space-y-1">
                  <div className="px-2.5 py-1 text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
                    {grp.title}
                  </div>
                  {grp.items.map((v) => {
                    const isSelected = v.id === value;
                    const isPlaying = playingVoiceId === v.id;
                    const isLoading = loadingVoiceId === v.id;
                    const accent = extractAccent(v);
                    const gender = inferGender(v);
                    return (
                      <div
                        key={v.id}
                        className={`flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg transition ${
                          isSelected ? "bg-[var(--accent)]/15" : "hover:bg-[var(--surface)]"
                        }`}
                      >
                        <button
                          type="button"
                          role="option"
                          aria-selected={isSelected}
                          onClick={() => {
                            onChange(v.id);
                            setOpen(false);
                          }}
                          className="flex-1 min-w-0 flex items-center gap-2 text-left"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span className="text-xs font-semibold text-[var(--text-primary)]">
                                {shortVoiceName(v)}
                              </span>
                              {accent && (
                                <span className="px-1.5 py-0.5 rounded text-[10px] font-mono border border-[var(--border-hairline)] bg-[var(--surface)] text-[var(--text-muted)]">
                                  {accent}
                                </span>
                              )}
                              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono border border-[var(--border-hairline)] bg-[var(--surface)] text-[var(--text-muted)]">
                                {gender}
                              </span>
                            </div>
                            <div className="text-[11px] text-[var(--text-muted)] truncate mt-0.5">{v.trait}</div>
                          </div>
                          {isSelected && <Check className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />}
                        </button>

                        <button
                          type="button"
                          aria-label={isPlaying ? `Stop ${shortVoiceName(v)}` : `Audition ${shortVoiceName(v)}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleVoice(v.id, {
                              speed: previewSpeed,
                              expressivity: previewExpressivity,
                            });
                          }}
                          className={`inline-flex items-center gap-1 px-2 py-1 rounded-md border text-[10px] font-mono shrink-0 transition ${
                            isPlaying
                              ? "bg-[var(--accent)] border-transparent text-white"
                              : "border-[var(--border-hairline)] bg-[var(--surface)] hover:border-[var(--border-hover)] text-[var(--text-primary)]"
                          }`}
                        >
                          {isLoading ? (
                            <Loader2 className="w-3 h-3 animate-spin" />
                          ) : isPlaying ? (
                            <Square className="w-3 h-3 fill-current" />
                          ) : (
                            <Play className="w-3 h-3 fill-current" />
                          )}
                          <span>{isLoading ? "..." : isPlaying ? "Stop" : "Play"}</span>
                        </button>
                      </div>
                    );
                  })}
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}
