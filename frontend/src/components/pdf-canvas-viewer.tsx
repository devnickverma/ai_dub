"use client";

import React, { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Loader2, Maximize2, ZoomIn, ZoomOut } from "lucide-react";

interface PdfCanvasViewerProps {
  projectId: string;
  pageNumber: number;
  pageCount: number;
  onPageChange: (nextPage: number) => void;
}

export function PdfCanvasViewer({
  projectId,
  pageNumber,
  pageCount,
  onPageChange,
}: PdfCanvasViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const jumpInputRef = useRef<HTMLInputElement | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const pdfDocRef = useRef<any>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const renderTaskRef = useRef<any>(null);

  const [loadedProjectId, setLoadedProjectId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState<number>(1.0);
  const [fitWidth, setFitWidth] = useState<boolean>(true);
  const [rendering, setRendering] = useState<boolean>(false);

  const docReady = loadedProjectId === projectId;
  const loadingDoc = !docReady && !error;

  // Load PDF document once per projectId
  useEffect(() => {
    let cancelled = false;
    pdfDocRef.current = null;

    async function loadPdf() {
      try {
        const pdfjs = await import("pdfjs-dist");
        pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

        const res = await fetch(`/api/pdf/projects/${projectId}/file`, {
          credentials: "include",
          cache: "no-store",
        });
        if (!res.ok) {
          throw new Error(`Failed to fetch PDF (${res.status})`);
        }
        const buffer = await res.arrayBuffer();
        if (cancelled) return;

        const loadingTask = pdfjs.getDocument({ data: new Uint8Array(buffer) });
        const doc = await loadingTask.promise;
        if (cancelled) {
          await (doc as { destroy?: () => Promise<void> }).destroy?.();
          return;
        }
        pdfDocRef.current = doc;
        setError(null);
        setLoadedProjectId(projectId);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Could not render PDF.");
        }
      }
    }

    loadPdf();
    return () => {
      cancelled = true;
      if (renderTaskRef.current) {
        try {
          renderTaskRef.current.cancel();
        } catch {
          // ignore
        }
      }
      if (pdfDocRef.current) {
        try {
          pdfDocRef.current.destroy();
        } catch {
          // ignore
        }
      }
    };
  }, [projectId]);

  // Render active page onto HiDPI canvas
  useEffect(() => {
    if (!docReady || !pdfDocRef.current || !canvasRef.current) return;

    let cancelled = false;

    async function renderPage() {
      try {
        setRendering(true);
        if (renderTaskRef.current) {
          try {
            renderTaskRef.current.cancel();
          } catch {
            // ignore
          }
        }

        const doc = pdfDocRef.current;
        const clampedPage = Math.max(1, Math.min(doc.numPages, pageNumber));
        const page = await doc.getPage(clampedPage);
        if (cancelled) return;

        const baseViewport = page.getViewport({ scale: 1 });
        let effectiveScale = zoom;
        if (fitWidth && containerRef.current) {
          const availWidth = Math.max(280, containerRef.current.clientWidth - 32);
          effectiveScale = availWidth / baseViewport.width;
        }

        const viewport = page.getViewport({ scale: effectiveScale });
        const canvas = canvasRef.current;
        if (!canvas || cancelled) return;

        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        const task = page.render({ canvasContext: ctx, viewport });
        renderTaskRef.current = task;
        await task.promise;
      } catch (err) {
        const name = err instanceof Error ? err.name : "";
        if (!cancelled && name !== "RenderingCancelledException") {
          setError(err instanceof Error ? err.message : "Failed to render page.");
        }
      } finally {
        if (!cancelled) setRendering(false);
      }
    }

    renderPage();
    return () => {
      cancelled = true;
      if (renderTaskRef.current) {
        try {
          renderTaskRef.current.cancel();
        } catch {
          // ignore
        }
      }
    };
  }, [docReady, pageNumber, zoom, fitWidth]);

  function handleJumpSubmit(e: React.FormEvent) {
    e.preventDefault();
    const raw = jumpInputRef.current?.value ?? String(pageNumber);
    const parsed = parseInt(raw, 10);
    if (!Number.isNaN(parsed)) {
      const clamped = Math.max(1, Math.min(pageCount, parsed));
      onPageChange(clamped);
    }
  }

  return (
    <div className="flex flex-col h-full border border-slate-800 bg-[#111827] rounded-xl overflow-hidden">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-slate-800 bg-[#0d1320]">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={pageNumber <= 1}
            onClick={() => onPageChange(Math.max(1, pageNumber - 1))}
            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 disabled:opacity-40 text-xs text-slate-200 transition"
            title="Previous page"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            Prev
          </button>

          <form onSubmit={handleJumpSubmit} className="inline-flex items-center gap-1.5 text-xs text-slate-400">
            <span>Page</span>
            <input
              key={pageNumber}
              ref={jumpInputRef}
              type="text"
              inputMode="numeric"
              defaultValue={String(pageNumber)}
              onBlur={handleJumpSubmit}
              className="w-11 px-1.5 py-0.5 text-center font-mono text-xs bg-[#0b0f17] border border-slate-700 rounded text-slate-100 focus:outline-none focus:border-emerald-500"
            />
            <span className="font-mono">/ {pageCount}</span>
          </form>

          <button
            type="button"
            disabled={pageNumber >= pageCount}
            onClick={() => onPageChange(Math.min(pageCount, pageNumber + 1))}
            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 disabled:opacity-40 text-xs text-slate-200 transition"
            title="Next page"
          >
            Next
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => {
              setFitWidth(false);
              setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))));
            }}
            className="p-1.5 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-300 transition"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setFitWidth(false);
              setZoom(1.0);
            }}
            className={`px-2 py-1 rounded border text-[11px] font-mono transition ${
              !fitWidth && Math.abs(zoom - 1.0) < 0.01
                ? "border-emerald-600 bg-emerald-950/50 text-emerald-300"
                : "border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            100%
          </button>
          <button
            type="button"
            onClick={() => {
              setFitWidth(false);
              setZoom((z) => Math.min(2.5, Number((z + 0.15).toFixed(2))));
            }}
            className="p-1.5 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-300 transition"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setFitWidth(true)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded border text-[11px] font-mono transition ${
              fitWidth
                ? "border-emerald-600 bg-emerald-950/50 text-emerald-300"
                : "border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
            title="Fit width"
          >
            <Maximize2 className="w-3 h-3" />
            Fit
          </button>
        </div>
      </div>

      {/* Canvas Viewport */}
      <div
        ref={containerRef}
        className="flex-1 overflow-auto bg-[#0b0f17] p-4 flex items-start justify-center min-h-[420px] max-h-[75vh]"
      >
        {loadingDoc ? (
          <div className="flex flex-col items-center justify-center py-24 text-xs text-slate-400 gap-2">
            <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
            Loading PDF document...
          </div>
        ) : error ? (
          <div className="py-16 text-center text-xs text-red-400">{error}</div>
        ) : (
          <div className="relative shadow-2xl border border-slate-800 bg-white">
            <canvas ref={canvasRef} className="block" />
            {rendering && (
              <div className="absolute top-2 right-2 px-2 py-1 rounded bg-slate-900/80 text-[10px] font-mono text-emerald-300 flex items-center gap-1">
                <Loader2 className="w-3 h-3 animate-spin" />
                Rendering
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
