"use client";

import React, { useEffect, useState } from "react";
import { CheckCircle2, Cpu, KeyRound, ShieldAlert, Trash2, Wifi } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { ColabSetupActions } from "@/components/colab-setup-modal";
import { api, ApiError, IntegrationStatusOut, WorkerHealthOut } from "@/lib/api";

export default function SettingsPage() {
  const { refreshUser } = useAuth();
  const [status, setStatus] = useState<IntegrationStatusOut | null>(null);
  const [geminiInput, setGeminiInput] = useState("");
  const [deepgramInput, setDeepgramInput] = useState("");
  const [workerUrlInput, setWorkerUrlInput] = useState("");
  const [workerTokenInput, setWorkerTokenInput] = useState("");

  const [banner, setBanner] = useState<{ type: "ok" | "err"; msg: string } | null>(null);
  const [workerTest, setWorkerTest] = useState<WorkerHealthOut | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .getIntegrations()
      .then((data) => {
        if (!active) return;
        setStatus(data);
        setWorkerUrlInput(data.indextts_url || "");
      })
      .catch((e) => {
        if (active) setBanner({ type: "err", msg: e.message || "Failed to load settings." });
      });
    return () => {
      active = false;
    };
  }, []);

  async function saveKey(kind: "gemini" | "deepgram") {
    setBanner(null);
    const val = (kind === "gemini" ? geminiInput : deepgramInput).trim();
    if (!val) {
      setBanner({ type: "err", msg: `Enter your ${kind === "gemini" ? "Script & Vision" : "Speech & Voice"} API key first.` });
      return;
    }
    setBusy(kind);
    try {
      const updated = await api.updateIntegrations(
        kind === "gemini" ? { gemini_api_key: val } : { deepgram_api_key: val }
      );
      setStatus(updated);
      if (kind === "gemini") setGeminiInput("");
      else setDeepgramInput("");
      await refreshUser();
      setBanner({ type: "ok", msg: "API key encrypted and saved." });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Save failed." });
    } finally {
      setBusy(null);
    }
  }

  async function removeKey(kind: "gemini" | "deepgram" | "indextts") {
    setBanner(null);
    setBusy(`del-${kind}`);
    try {
      const updated = await api.deleteIntegration(kind);
      setStatus(updated);
      if (kind === "indextts") {
        setWorkerUrlInput("");
        setWorkerTokenInput("");
        setWorkerTest(null);
      }
      await refreshUser();
      setBanner({ type: "ok", msg: "Configuration removed." });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Delete failed." });
    } finally {
      setBusy(null);
    }
  }

  const canTestWorker = Boolean(
    (workerUrlInput.trim() && workerTokenInput.trim()) ||
      (status?.indextts_configured && !workerUrlInput.trim() && !workerTokenInput.trim())
  );
  const canSaveWorker = Boolean(
    workerUrlInput.trim().startsWith("https://") && workerTokenInput.trim()
  );

  async function saveWorker() {
    setBanner(null);
    setWorkerTest(null);
    const url = workerUrlInput.trim();
    const tok = workerTokenInput.trim();
    if (!url || !url.startsWith("https://")) {
      setBanner({ type: "err", msg: "Enter a valid https:// Cloud GPU Connection URL." });
      return;
    }
    if (!tok) {
      setBanner({ type: "err", msg: "Access Token is required before saving the Cloud GPU connection." });
      return;
    }
    setBusy("worker-save");
    try {
      const testRes = await api.testIndexTtsWorker({
        indextts_url: url,
        indextts_token: tok,
      });
      setWorkerTest(testRes);
      if (!testRes.reachable) {
        setBanner({ type: "err", msg: `Connection test failed (${testRes.detail}). Not saved.` });
        return;
      }
      const updated = await api.updateIntegrations({
        indextts_url: url,
        indextts_token: tok,
      });
      setStatus(updated);
      setWorkerTokenInput("");
      await refreshUser();
      setBanner({ type: "ok", msg: "Cloud GPU connection verified and saved." });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Failed to verify/save connection URL." });
    } finally {
      setBusy(null);
    }
  }

  async function testWorker() {
    setBanner(null);
    setWorkerTest(null);
    const url = workerUrlInput.trim();
    const tok = workerTokenInput.trim();
    if (!status?.indextts_configured && (!url || !tok)) {
      setBanner({ type: "err", msg: "Both Cloud GPU Connection URL and Access Token are required to test." });
      return;
    }
    if (url && !url.startsWith("https://")) {
      setBanner({ type: "err", msg: "Cloud GPU Connection URL must start with https://." });
      return;
    }
    setBusy("worker-test");
    try {
      const res = await api.testIndexTtsWorker({
        indextts_url: url || undefined,
        indextts_token: tok || undefined,
      });
      setWorkerTest(res);
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Connection test failed." });
    } finally {
      setBusy(null);
    }
  }

  return (
    <AppShell>
      <div className="max-w-4xl mx-auto space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">API Keys &amp; Cloud GPU Setup</h1>
          <p className="text-xs text-slate-400 mt-1">
            Keys are write-only, encrypted on the server, and never stored in browser storage.
          </p>
        </div>

        {banner && (
          <div
            className={`px-4 py-2.5 rounded-lg border text-xs flex items-center gap-2 ${
              banner.type === "ok"
                ? "border-emerald-800 bg-emerald-950/50 text-emerald-200"
                : "border-red-800 bg-red-950/50 text-red-200"
            }`}
          >
            {banner.type === "ok" ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <ShieldAlert className="w-4 h-4 shrink-0" />}
            <span>{banner.msg}</span>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-200">
                <KeyRound className="w-4 h-4 text-emerald-400" />
                SCRIPT &amp; VISION KEY
              </span>
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                  status?.gemini_configured
                    ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                    : "bg-slate-900 border-slate-700 text-slate-400"
                }`}
              >
                {status?.gemini_configured ? `Configured ${status.gemini_hint}` : "Not Set"}
              </span>
            </div>

            <input
              type="password"
              value={geminiInput}
              onChange={(e) => setGeminiInput(e.target.value)}
              placeholder="Paste new API key (write-only)"
              className="w-full bg-[#0b0f17] border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
            />

            <div className="flex items-center gap-2">
              <button
                onClick={() => saveKey("gemini")}
                disabled={busy === "gemini" || !geminiInput.trim()}
                className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50 transition"
              >
                {busy === "gemini" ? "Saving..." : "Save Key"}
              </button>
              {status?.gemini_configured && (
                <button
                  onClick={() => removeKey("gemini")}
                  disabled={busy === "del-gemini"}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-red-900/70 bg-red-950/40 hover:bg-red-900/50 text-red-300 text-xs transition"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Remove
                </button>
              )}
            </div>
          </div>

          <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-200">
                <KeyRound className="w-4 h-4 text-sky-400" />
                SPEECH &amp; VOICE KEY
              </span>
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                  status?.deepgram_configured
                    ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                    : "bg-slate-900 border-slate-700 text-slate-400"
                }`}
              >
                {status?.deepgram_configured ? `Configured ${status.deepgram_hint}` : "Not Set"}
              </span>
            </div>

            <input
              type="password"
              value={deepgramInput}
              onChange={(e) => setDeepgramInput(e.target.value)}
              placeholder="Paste new API key (write-only)"
              className="w-full bg-[#0b0f17] border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
            />

            <div className="flex items-center gap-2">
              <button
                onClick={() => saveKey("deepgram")}
                disabled={busy === "deepgram" || !deepgramInput.trim()}
                className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50 transition"
              >
                {busy === "deepgram" ? "Saving..." : "Save Key"}
              </button>
              {status?.deepgram_configured && (
                <button
                  onClick={() => removeKey("deepgram")}
                  disabled={busy === "del-deepgram"}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-red-900/70 bg-red-950/40 hover:bg-red-900/50 text-red-300 text-xs transition"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Remove
                </button>
              )}
            </div>
          </div>
        </div>

        <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-200">
              <Cpu className="w-4 h-4 text-amber-400" />
              OPTIONAL GOOGLE COLAB GPU CONNECTION
            </span>
            <span
              className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                status?.indextts_configured
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-slate-900 border-slate-700 text-slate-400"
              }`}
            >
              {status?.indextts_configured ? `Linked ${status.indextts_token_hint}` : "Not Linked"}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Cloud GPU Connection URL</label>
              <input
                type="url"
                value={workerUrlInput}
                onChange={(e) => setWorkerUrlInput(e.target.value)}
                placeholder="https://xxxx.trycloudflare.com"
                className="w-full bg-[#0b0f17] border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Access Token (write-only)</label>
              <input
                type="password"
                value={workerTokenInput}
                onChange={(e) => setWorkerTokenInput(e.target.value)}
                placeholder="Paste printed access token"
                className="w-full bg-[#0b0f17] border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={saveWorker}
              disabled={busy === "worker-save" || !canSaveWorker}
              className="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50 transition"
            >
              {busy === "worker-save" ? "Testing & Saving..." : "Save Connection"}
            </button>
            <button
              onClick={testWorker}
              disabled={busy === "worker-test" || !canTestWorker}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium disabled:opacity-50 transition"
            >
              <Wifi className="w-3.5 h-3.5" />
              {busy === "worker-test" ? "Testing..." : "Test Connection"}
            </button>
            {status?.indextts_configured && (
              <button
                onClick={() => removeKey("indextts")}
                disabled={busy === "del-indextts"}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-red-900/70 bg-red-950/40 hover:bg-red-900/50 text-red-300 text-xs transition"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Disconnect
              </button>
            )}
            <ColabSetupActions />
          </div>

          {workerTest && (
            <div
              className={`px-3 py-2 rounded-lg border text-xs font-mono ${
                workerTest.reachable
                  ? "border-emerald-800 bg-emerald-950/40 text-emerald-300"
                  : "border-red-800 bg-red-950/40 text-red-300"
              }`}
            >
              {workerTest.reachable ? "Connected to Colab" : "UNREACHABLE"} &bull; {workerTest.detail}
            </div>
          )}
        </div>
      </div>
    </AppShell>
  );
}
