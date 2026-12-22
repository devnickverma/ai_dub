"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft, Loader2, RefreshCw, Sparkles, Video } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { api, ApiError, VideoJobStatusOut, VoiceOptionOut } from "@/lib/api";

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

export default function EditDubbingSegmentsPage() {
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId || "";

  const [status, setStatus] = useState<VideoJobStatusOut | null>(null);
  const [voices, setVoices] = useState<VoiceOptionOut[]>([]);
  const [prompts, setPrompts] = useState<Record<string, string>>({});
  const [voiceMap, setVoiceMap] = useState<Record<string, string>>({});
  const [busySeg, setBusySeg] = useState<string | null>(null);
  const [rebuilding, setRebuilding] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);

  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => {
    if (!projectId) return;
    let active = true;
    Promise.all([api.getVideoStatus(projectId), api.getPdfVoices()])
      .then(([st, vData]) => {
        if (!active) return;
        setStatus(st);
        setVoices(vData.deepgram_voices || []);
        const vInit: Record<string, string> = {};
        for (const seg of st.segments) {
          if (seg.voice_id) vInit[seg.id] = seg.voice_id;
        }
        setVoiceMap((prev) => ({ ...vInit, ...prev }));
      })
      .catch((err) => {
        if (active) setErrorMsg(err instanceof ApiError ? err.message : "Failed to load dubbing segments.");
      });
    return () => {
      active = false;
      stopPolling();
    };
  }, [projectId, stopPolling]);

  async function handleRegenerateLine(segId: string) {
    const instr = (prompts[segId] || "").trim();
    if (!instr) {
      setErrorMsg("Enter a prompt telling the AI how to rephrase or deliver this line.");
      return;
    }
    setErrorMsg(null);
    setInfoMsg(null);
    setBusySeg(segId);
    try {
      const updated = await api.regenerateVideoSegment(projectId, segId, {
        instruction: instr,
        voice_id: voiceMap[segId] || undefined,
      });
      setStatus((prev) =>
        prev
          ? {
              ...prev,
              video_stale: true,
              segments: prev.segments.map((s) => (s.id === segId ? updated : s)),
            }
          : prev
      );
      setInfoMsg("Segment updated. Click 'Rebuild Dubbed Video' when ready.");
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : "Segment regeneration failed.");
    } finally {
      setBusySeg(null);
    }
  }

  async function handleRebuild() {
    setErrorMsg(null);
    setInfoMsg(null);
    setRebuilding(true);
    try {
      await api.rebuildDubbedVideo(projectId);
      stopPolling();
      pollRef.current = setInterval(async () => {
        try {
          const st = await api.getVideoStatus(projectId);
          setStatus(st);
          if (st.state === "completed" || st.state === "failed") {
            stopPolling();
            setRebuilding(false);
            if (st.state === "completed") setInfoMsg("Dubbed video rebuilt cleanly.");
          }
        } catch {
          stopPolling();
          setRebuilding(false);
        }
      }, 1000);
    } catch (err) {
      setRebuilding(false);
      setErrorMsg(err instanceof ApiError ? err.message : "Rebuild failed.");
    }
  }

  return (
    <AppShell>
      <div className="max-w-5xl mx-auto space-y-5">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <Link
              href={`/studio/video?project=${projectId}`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-700 bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 transition"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Video
            </Link>
            <div>
              <h1 className="text-xl font-bold text-slate-100">Edit Dubbing Segments</h1>
              <p className="text-xs text-slate-400">
                Tell the AI how to rephrase or re-deliver any speaker line, then rebuild the final MP4.
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={rebuilding || status?.state === "running"}
            onClick={handleRebuild}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-xs font-semibold text-white transition"
          >
            {rebuilding ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Video className="w-3.5 h-3.5" />}
            Rebuild Dubbed Video
          </button>
        </div>

        {status?.video_stale && (
          <div className="px-4 py-2 rounded-lg border border-amber-800 bg-amber-950/35 text-xs text-amber-200">
            One or more lines changed—click <strong>Rebuild Dubbed Video</strong> to update the final MP4.
          </div>
        )}
        {infoMsg && (
          <div className="px-4 py-2 rounded-lg border border-emerald-800 bg-emerald-950/35 text-xs text-emerald-200">
            {infoMsg}
          </div>
        )}
        {errorMsg && (
          <div className="px-4 py-2 rounded-lg border border-red-800 bg-red-950/40 text-xs text-red-200">
            {errorMsg}
          </div>
        )}

        {Object.keys(status?.speaker_map || {}).length > 0 && (
          <div className="border border-slate-800 bg-[#111827] rounded-xl p-4 flex flex-wrap items-center gap-4">
            <span className="text-[11px] font-mono text-slate-400">SPEAKER VOICES (APPLY TO ALL LINES):</span>
            {Object.entries(status?.speaker_map || {}).map(([spk, defaultVoice]) => (
              <div key={spk} className="flex items-center gap-2 text-xs">
                <span className="font-mono text-slate-200">{spk}:</span>
                <select
                  defaultValue={defaultVoice}
                  onChange={(e) => {
                    const nextV = e.target.value;
                    setVoiceMap((prev) => {
                      const updated = { ...prev };
                      for (const seg of status?.segments || []) {
                        if (seg.speaker_label === spk) updated[seg.id] = nextV;
                      }
                      return updated;
                    });
                  }}
                  className="px-2.5 py-1 rounded bg-[#0b0f17] border border-slate-700 text-xs text-slate-200"
                >
                  {voices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </div>
            ))}
          </div>
        )}

        <div className="space-y-3">
          {(status?.segments || []).map((seg) => (
            <div key={seg.id} className="border border-slate-800 bg-[#111827] rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div className="flex items-center gap-2 text-xs font-mono">
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-sky-300">
                    {fmtTime(seg.start_sec)} &rarr; {fmtTime(seg.end_sec)}
                  </span>
                  <span className="font-semibold text-slate-200">{seg.speaker_label}</span>
                </div>

                <select
                  value={voiceMap[seg.id] || seg.voice_id || "flux-cliff-en"}
                  onChange={(e) => setVoiceMap((prev) => ({ ...prev, [seg.id]: e.target.value }))}
                  className="px-2.5 py-1 rounded bg-[#0b0f17] border border-slate-700 text-xs text-slate-200"
                >
                  {voices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                <div className="bg-[#0b0f17] border border-slate-800/80 rounded-lg p-2.5">
                  <div className="text-[10px] font-mono text-slate-500 mb-1">ORIGINAL</div>
                  <div className="text-slate-300">{seg.source_text}</div>
                </div>
                <div className="bg-[#0b0f17] border border-slate-800/80 rounded-lg p-2.5">
                  <div className="text-[10px] font-mono text-emerald-500 mb-1">DUBBED LINE</div>
                  <div className="text-slate-100">{seg.adapted_text}</div>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={prompts[seg.id] || ""}
                  onChange={(e) => setPrompts((prev) => ({ ...prev, [seg.id]: e.target.value }))}
                  placeholder="Tell AI what to say or how to deliver this line..."
                  className="flex-1 px-3 py-1.5 rounded-md bg-[#0b0f17] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                />
                <button
                  type="button"
                  disabled={busySeg === seg.id}
                  onClick={() => handleRegenerateLine(seg.id)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-xs font-semibold text-white transition"
                >
                  {busySeg === seg.id ? (
                    <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="w-3.5 h-3.5" />
                  )}
                  Regenerate Line
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    </AppShell>
  );
}
