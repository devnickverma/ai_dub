"use client";

import React, { useEffect, useState } from "react";
import { CheckCircle2, ChevronDown, Copy, Cpu, Download, KeyRound, ShieldAlert, Trash2, Wifi } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { useAuth } from "@/components/auth-provider";
import { api, ApiError, IntegrationStatusOut, TtsProvider, WorkerHealthOut } from "@/lib/api";

export default function SettingsPage() {
  const { user, refreshUser } = useAuth();
  const [status, setStatus] = useState<IntegrationStatusOut | null>(null);
  const [geminiInput, setGeminiInput] = useState("");
  const [deepgramInput, setDeepgramInput] = useState("");
  const [workerUrlInput, setWorkerUrlInput] = useState("");
  const [workerTokenInput, setWorkerTokenInput] = useState("");
  const [preferredProvider, setPreferredProvider] = useState<TtsProvider>("gemini_tts");
  const [otpCode, setOtpCode] = useState("");
  const [otpSentHint, setOtpSentHint] = useState<string | null>(null);

  const [banner, setBanner] = useState<{ type: "ok" | "err"; msg: string } | null>(null);
  const [workerTest, setWorkerTest] = useState<WorkerHealthOut | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [showColabSnippet, setShowColabSnippet] = useState(false);
  const [copiedSnippet, setCopiedSnippet] = useState(false);

  const universalColabSnippet = `!git clone https://github.com/index-tts/index-tts.git /content/index-tts || true
!cd /content/index-tts && pip install -q uv && uv sync --all-extras
!/content/index-tts/.venv/bin/python -m pip install -q fastapi uvicorn python-multipart huggingface_hub
!/content/index-tts/.venv/bin/huggingface-cli download IndexTeam/IndexTTS-2.5 --local-dir /content/index-tts/checkpoints
# Or download the full 1-click notebook via "Download Colab Notebook (.ipynb)" above.`;

  useEffect(() => {
    let active = true;
    api
      .getIntegrations()
      .then((data) => {
        if (!active) return;
        setStatus(data);
        setPreferredProvider(data.preferred_tts_provider);
        setWorkerUrlInput(data.indextts_url || "");
      })
      .catch((e) => {
        if (active) setBanner({ type: "err", msg: e.message || "Failed to load integrations." });
      });
    return () => {
      active = false;
    };
  }, []);

  async function saveKey(kind: "gemini" | "deepgram") {
    setBanner(null);
    const val = (kind === "gemini" ? geminiInput : deepgramInput).trim();
    if (!val) {
      setBanner({ type: "err", msg: `Enter a ${kind === "gemini" ? "Gemini" : "Deepgram"} API key first.` });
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
      setBanner({ type: "ok", msg: `${kind === "gemini" ? "Gemini" : "Deepgram"} key encrypted and saved.` });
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
      setBanner({ type: "ok", msg: `Removed ${kind} configuration.` });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Delete failed." });
    } finally {
      setBusy(null);
    }
  }

  async function saveProvider(provider: TtsProvider) {
    setBanner(null);
    setPreferredProvider(provider);
    try {
      const updated = await api.updateIntegrations({ preferred_tts_provider: provider });
      setStatus(updated);
      setBanner({ type: "ok", msg: `Default TTS provider set to ${provider}.` });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Update failed." });
    }
  }

  async function saveWorker() {
    setBanner(null);
    setBusy("worker-save");
    try {
      const payload: { indextts_url?: string; indextts_token?: string } = {
        indextts_url: workerUrlInput.trim(),
      };
      if (workerTokenInput.trim()) {
        payload.indextts_token = workerTokenInput.trim();
      }
      const updated = await api.updateIntegrations(payload);
      setStatus(updated);
      setWorkerTokenInput("");
      await refreshUser();
      setBanner({ type: "ok", msg: "Colab IndexTTS-2.5 worker endpoint saved." });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Failed to save worker URL." });
    } finally {
      setBusy(null);
    }
  }

  async function testWorker() {
    setBanner(null);
    setWorkerTest(null);
    setBusy("worker-test");
    try {
      const res = await api.testIndexTtsWorker({
        indextts_url: workerUrlInput.trim() || undefined,
        indextts_token: workerTokenInput.trim() || undefined,
      });
      setWorkerTest(res);
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Worker test failed." });
    } finally {
      setBusy(null);
    }
  }

  async function handleRequestOtp() {
    setBanner(null);
    setBusy("otp-req");
    try {
      const res = await api.requestOtp();
      setOtpSentHint(
        res.dev_otp
          ? `Dev mode OTP (SMTP not configured): ${res.dev_otp}`
          : `6-digit OTP sent to ${res.email} (expires in ${Math.round(res.expires_in_seconds / 60)} min).`
      );
      if (res.dev_otp) setOtpCode(res.dev_otp);
      setBanner({ type: "ok", msg: `Verification code ready for ${res.email}.` });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "Failed to send OTP." });
    } finally {
      setBusy(null);
    }
  }

  async function handleVerifyOtp() {
    setBanner(null);
    if (!/^\d{6}$/.test(otpCode.trim())) {
      setBanner({ type: "err", msg: "Enter the 6-digit numeric OTP code." });
      return;
    }
    setBusy("otp-ver");
    try {
      await api.verifyOtp(otpCode.trim());
      setOtpCode("");
      setOtpSentHint(null);
      await refreshUser();
      setBanner({ type: "ok", msg: "Gmail verified via OTP! Project sharing is now unlocked." });
    } catch (e) {
      setBanner({ type: "err", msg: e instanceof ApiError ? e.message : "OTP verification failed." });
    } finally {
      setBusy(null);
    }
  }

  return (
    <AppShell>
      <div className="max-w-4xl mx-auto space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">BYOK Vault &amp; TTS Settings</h1>
          <p className="text-xs text-slate-400 mt-1">
            Keys are write-only, encrypted with AES-256-GCM on the server, and never stored in browser storage.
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

        {/* Account Email & OTP Verification */}
        <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h2 className="text-xs font-mono font-semibold text-slate-200 uppercase tracking-wider">
                Gmail Identity &amp; OTP Verification
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Signed in as <span className="font-mono text-slate-200">{user?.email}</span>. OTP verification unlocks project sharing with other <span className="font-mono">@gmail.com</span> accounts.
              </p>
            </div>
            <span
              className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                user?.is_email_verified
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-amber-950/60 border-amber-800 text-amber-300"
              }`}
            >
              {user?.is_email_verified ? "Gmail OTP Verified" : "Unverified"}
            </span>
          </div>

          {!user?.is_email_verified && (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                disabled={busy === "otp-req"}
                onClick={handleRequestOtp}
                className="px-3 py-2 rounded-md bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold disabled:opacity-50 transition"
              >
                {busy === "otp-req" ? "Sending..." : "Send 6-Digit OTP"}
              </button>
              <input
                type="text"
                inputMode="numeric"
                maxLength={6}
                value={otpCode}
                onChange={(e) => setOtpCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                placeholder="123456"
                className="w-28 bg-[#0b0f17] border border-slate-700 rounded-md px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
              />
              <button
                type="button"
                disabled={busy === "otp-ver" || otpCode.length !== 6}
                onClick={handleVerifyOtp}
                className="px-3 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50 transition"
              >
                {busy === "otp-ver" ? "Verifying..." : "Verify OTP"}
              </button>
              {otpSentHint && <span className="text-[11px] text-slate-400">{otpSentHint}</span>}
            </div>
          )}
        </div>

        {/* Cloud API Keys */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Gemini */}
          <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-200">
                <KeyRound className="w-4 h-4 text-emerald-400" />
                GEMINI API KEY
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
              placeholder="Paste new AIza... key (write-only)"
              className="w-full bg-[#0b0f17] border border-slate-800 rounded-md px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
            />

            <div className="flex items-center gap-2">
              <button
                onClick={() => saveKey("gemini")}
                disabled={busy === "gemini"}
                className="px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50 transition"
              >
                {busy === "gemini" ? "Saving..." : "Save Key"}
              </button>
              {status?.gemini_configured && (
                <button
                  onClick={() => removeKey("gemini")}
                  disabled={busy === "del-gemini"}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-red-900/70 bg-red-950/40 hover:bg-red-900/50 text-red-300 text-xs transition"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Remove
                </button>
              )}
            </div>
          </div>

          {/* Deepgram */}
          <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-200">
                <KeyRound className="w-4 h-4 text-sky-400" />
                DEEPGRAM API KEY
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
              placeholder="Paste new Deepgram key (write-only)"
              className="w-full bg-[#0b0f17] border border-slate-800 rounded-md px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
            />

            <div className="flex items-center gap-2">
              <button
                onClick={() => saveKey("deepgram")}
                disabled={busy === "deepgram"}
                className="px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50 transition"
              >
                {busy === "deepgram" ? "Saving..." : "Save Key"}
              </button>
              {status?.deepgram_configured && (
                <button
                  onClick={() => removeKey("deepgram")}
                  disabled={busy === "del-deepgram"}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-red-900/70 bg-red-950/40 hover:bg-red-900/50 text-red-300 text-xs transition"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Remove
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Preferred TTS Engine */}
        <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-3">
          <div className="text-xs font-mono text-slate-300 uppercase">Preferred TTS Engine</div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {[
              { id: "gemini_tts" as TtsProvider, label: "Gemini 3.8 Flash TTS", desc: "Default emotional TTS with inline cues", disabled: false },
              { id: "deepgram_flux" as TtsProvider, label: "Deepgram Flux TTS", desc: "~80ms TTFA conversation-native TTS", disabled: false },
              {
                id: "indextts" as TtsProvider,
                label: "Colab IndexTTS-2.5",
                desc: status?.indextts_configured ? "Zero-shot voice cloning" : "Configure worker below first",
                disabled: !status?.indextts_configured,
              },
            ].map((opt) => (
              <button
                key={opt.id}
                disabled={opt.disabled}
                onClick={() => saveProvider(opt.id)}
                className={`text-left p-3.5 rounded-lg border transition ${
                  preferredProvider === opt.id
                    ? "border-emerald-500 bg-emerald-950/30 text-slate-100"
                    : "border-slate-800 bg-[#0b0f17] text-slate-300 hover:border-slate-700"
                } disabled:opacity-40 disabled:pointer-events-none`}
              >
                <div className="text-xs font-semibold">{opt.label}</div>
                <div className="text-[11px] text-slate-400 mt-0.5">{opt.desc}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Optional Colab IndexTTS-2.5 Worker */}
        <div className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <span className="inline-flex items-center gap-2 text-xs font-mono text-slate-200">
              <Cpu className="w-4 h-4 text-amber-400" />
              OPTIONAL COLAB INDEXTTS-2.5 GPU WORKER
            </span>
            <span
              className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                status?.indextts_configured
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-slate-900 border-slate-700 text-slate-400"
              }`}
            >
              {status?.indextts_configured ? `Token ${status.indextts_token_hint}` : "Not Linked"}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Worker HTTPS URL (SSRF-guarded)</label>
              <input
                type="url"
                value={workerUrlInput}
                onChange={(e) => setWorkerUrlInput(e.target.value)}
                placeholder="https://xxxx.trycloudflare.com"
                className="w-full bg-[#0b0f17] border border-slate-800 rounded-md px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Bearer Token (write-only)</label>
              <input
                type="password"
                value={workerTokenInput}
                onChange={(e) => setWorkerTokenInput(e.target.value)}
                placeholder="Paste worker bearer token"
                className="w-full bg-[#0b0f17] border border-slate-800 rounded-md px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={saveWorker}
              disabled={busy === "worker-save"}
              className="px-3.5 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50 transition"
            >
              {busy === "worker-save" ? "Saving..." : "Save Worker"}
            </button>
            <button
              onClick={testWorker}
              disabled={busy === "worker-test"}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium disabled:opacity-50 transition"
            >
              <Wifi className="w-3.5 h-3.5" />
              {busy === "worker-test" ? "Testing..." : "Test Connection"}
            </button>
            {status?.indextts_configured && (
              <button
                onClick={() => removeKey("indextts")}
                disabled={busy === "del-indextts"}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-red-900/70 bg-red-950/40 hover:bg-red-900/50 text-red-300 text-xs transition"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Disconnect
              </button>
            )}
            <a
              href="/api/worker/notebook"
              download="index_tts2_worker.ipynb"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-amber-800/70 bg-amber-950/40 hover:bg-amber-900/50 text-amber-200 text-xs font-medium transition"
            >
              <Download className="w-3.5 h-3.5" />
              Download Colab Notebook (.ipynb)
            </a>
            <button
              type="button"
              onClick={() => setShowColabSnippet((v) => !v)}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md border border-slate-700 bg-[#0b0f17] hover:bg-slate-800 text-slate-300 text-xs transition"
            >
              <ChevronDown className={`w-3.5 h-3.5 transition-transform ${showColabSnippet ? "rotate-180" : ""}`} />
              Copy Universal Colab Cell
            </button>
          </div>

          {showColabSnippet && (
            <div className="border border-slate-800 bg-[#0b0f17] rounded-lg p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono text-slate-400">
                  Run on a free Google Colab T4 GPU (or download the full .ipynb notebook above)
                </span>
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(universalColabSnippet);
                    setCopiedSnippet(true);
                    setTimeout(() => setCopiedSnippet(false), 1800);
                  }}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-[11px] font-mono text-slate-200"
                >
                  <Copy className="w-3 h-3" />
                  {copiedSnippet ? "Copied!" : "Copy"}
                </button>
              </div>
              <pre className="text-[11px] font-mono text-emerald-300 overflow-x-auto whitespace-pre-wrap">
                {universalColabSnippet}
              </pre>
            </div>
          )}

          {workerTest && (
            <div
              className={`px-3 py-2 rounded-md border text-xs font-mono ${
                workerTest.reachable
                  ? "border-emerald-800 bg-emerald-950/40 text-emerald-300"
                  : "border-red-800 bg-red-950/40 text-red-300"
              }`}
            >
              {workerTest.reachable ? "REACHABLE" : "UNREACHABLE"} &bull; {workerTest.url} &bull; {workerTest.detail}
            </div>
          )}
        </div>
      </div>
    </AppShell>
  );
}
