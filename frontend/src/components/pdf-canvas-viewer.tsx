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
  const [fitMode, setFitMode] = useState<"page" | "custom">("page");
  const [zoomMultiplier, setZoomMultiplier] = useState<number>(1.0);
  const [containerSize, setContainerSize] = useState<{ width: number; height: number }>({
    width: 600,
    height: 700,
  });
  const [rendering, setRendering] = useState<boolean>(false);

  const docReady = loadedProjectId === projectId;
  const loadingDoc = !docReady && !error;

  // Track actual available container width & height with ResizeObserver
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const updateSize = () => {
      const w = Math.max(200, el.clientWidth - 28);
      const h = Math.max(200, el.clientHeight - 28);
      setContainerSize((prev) =>
        Math.abs(prev.width - w) > 2 || Math.abs(prev.height - h) > 2 ? { width: w, height: h } : prev
      );
    };

    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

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

  // Render active page onto HiDPI canvas fitted to available width & height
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

        const unscaled = page.getViewport({ scale: 1 });
        const fitScale = Math.min(
          containerSize.width / unscaled.width,
          containerSize.height / unscaled.height
        );
        const effectiveScale =
          fitMode === "page" ? Math.max(0.1, fitScale) : Math.max(0.1, fitScale * zoomMultiplier);

        const viewport = page.getViewport({ scale: effectiveScale });
        const canvas = canvasRef.current;
        if (!canvas || cancelled) return;

        const cssW = Math.floor(viewport.width);
        const cssH = Math.floor(viewport.height);
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;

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
  }, [docReady, pageNumber, fitMode, zoomMultiplier, containerSize]);

  function handleJumpSubmit(e: React.FormEvent) {
    e.preventDefault();
    const raw = jumpInputRef.current?.value ?? String(pageNumber);
    const parsed = parseInt(raw, 10);
    if (!Number.isNaN(parsed)) {
      const clamped = Math.max(1, Math.min(pageCount, parsed));
      onPageChange(clamped);
    }
  }

  const isZoomedIn = fitMode === "custom" && zoomMultiplier > 1.01;

  return (
    <div className="flex flex-col h-full min-w-0 min-h-0 border border-slate-800 bg-[#111827] rounded-xl overflow-hidden">
      {/* Toolbar */}
      <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-slate-800 bg-[#0d1320]">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={pageNumber <= 1}
            onClick={() => onPageChange(Math.max(1, pageNumber - 1))}
            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-600 bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs text-slate-100 transition"
            title="Previous page"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            Prev
          </button>

          <form onSubmit={handleJumpSubmit} className="inline-flex items-center gap-1.5 text-xs text-slate-200">
            <span className="font-medium text-slate-300">Page</span>
            <input
              key={pageNumber}
              ref={jumpInputRef}
              type="text"
              inputMode="numeric"
              defaultValue={String(pageNumber)}
              onBlur={handleJumpSubmit}
              className="w-14 px-2 py-1 text-center font-mono text-xs font-semibold bg-[#0b0f17] border border-slate-600 rounded text-white focus:outline-none focus:border-emerald-400"
            />
            <span className="font-mono text-slate-200 font-semibold">/ {pageCount}</span>
          </form>

          <button
            type="button"
            disabled={pageNumber >= pageCount}
            onClick={() => onPageChange(Math.min(pageCount, pageNumber + 1))}
            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-600 bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs text-slate-100 transition"
            title="Next page"
          >
            Next
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setFitMode("custom");
              setZoomMultiplier((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))));
            }}
            className="p-1.5 rounded border border-slate-600 bg-slate-800 hover:bg-slate-700 text-slate-100 transition"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setFitMode("custom");
              setZoomMultiplier(1.0);
            }}
            className={`px-2.5 py-1 rounded border text-[11px] font-mono font-semibold transition ${
              fitMode === "custom" && Math.abs(zoomMultiplier - 1.0) < 0.01
                ? "border-emerald-500 bg-emerald-600 text-white"
                : "border-slate-600 bg-slate-800 text-slate-100 hover:bg-slate-700"
            }`}
          >
            {Math.round(zoomMultiplier * 100)}%
          </button>
          <button
            type="button"
            onClick={() => {
              setFitMode("custom");
              setZoomMultiplier((z) => Math.min(2.5, Number((z + 0.15).toFixed(2))));
            }}
            className="p-1.5 rounded border border-slate-600 bg-slate-800 hover:bg-slate-700 text-slate-100 transition"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setFitMode("page");
              setZoomMultiplier(1.0);
            }}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded border text-[11px] font-mono font-semibold transition ${
              fitMode === "page"
                ? "border-emerald-500 bg-emerald-600 text-white"
                : "border-slate-600 bg-slate-800 text-slate-100 hover:bg-slate-700"
            }`}
            title="Fit entire page"
          >
            <Maximize2 className="w-3 h-3" />
            Fit
          </button>
        </div>
      </div>

      {/* Canvas Viewport */}
      <div
        ref={containerRef}
        className={`flex-1 min-h-0 min-w-0 bg-[#0b0f17] p-3 flex ${
          isZoomedIn ? "overflow-auto items-start justify-center" : "overflow-hidden items-center justify-center"
        }`}
      >
        {loadingDoc ? (
          <div className="flex flex-col items-center justify-center py-24 text-xs text-slate-400 gap-2">
            <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
            Loading PDF document...
          </div>
        ) : error ? (
          <div className="py-16 text-center text-xs text-red-400">{error}</div>
        ) : (
          <div className="relative shadow-2xl border border-slate-700/80 bg-white rounded-sm shrink-0">
            <canvas ref={canvasRef} className="block" />
            {rendering && (
              <div className="absolute top-2 right-2 px-2 py-1 rounded bg-slate-900/85 text-[10px] font-mono text-emerald-300 flex items-center gap-1">
                <Loader2 className="w-3 h-3 animate-spin" />
                Fitting
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
