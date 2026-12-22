"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowRight, LogOut, MailCheck, RefreshCw, ShieldCheck } from "lucide-react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/components/auth-provider";

function VerifyOtpInner() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { user, loading, refreshUser, logout } = useAuth();

  const [code, setCode] = useState("");
  const [hint, setHint] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<"verify" | "resend" | null>(null);

  useEffect(() => {
    const qpOtp = searchParams.get("dev_otp");
    if (qpOtp && /^\d{6}$/.test(qpOtp)) {
      setCode(qpOtp);
      setHint(`Dev mode OTP (SMTP not configured): ${qpOtp}`);
    }
  }, [searchParams]);

  useEffect(() => {
    if (loading) return;
    if (!user) {
      router.replace("/login");
    } else if (user.is_email_verified) {
      router.replace("/dashboard");
    }
  }, [loading, user, router]);

  async function handleVerify(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    if (!/^\d{6}$/.test(code.trim())) {
      setError("Enter the 6-digit numeric OTP sent to your @gmail.com address.");
      return;
    }
    setBusy("verify");
    try {
      await api.verifyOtp(code.trim());
      await refreshUser();
      router.replace("/dashboard");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "OTP verification failed.");
    } finally {
      setBusy(null);
    }
  }

  async function handleResend() {
    setError(null);
    setBusy("resend");
    try {
      const res = await api.requestOtp();
      if (res.dev_otp) {
        setCode(res.dev_otp);
        setHint(`Dev mode OTP (SMTP not configured): ${res.dev_otp}`);
      } else {
        setHint(`A fresh 6-digit OTP was sent to ${res.email}.`);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to resend OTP.");
    } finally {
      setBusy(null);
    }
  }

  if (loading || !user || user.is_email_verified) {
    return (
      <div className="min-h-screen bg-[#0b0f17] flex items-center justify-center text-sm font-mono text-slate-400">
        Checking verification session...
      </div>
    );
  }

  const displayEmail = user.email || searchParams.get("email") || "";

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100 flex items-center justify-center p-6">
      <div className="max-w-md w-full border border-slate-800 rounded-2xl bg-[#111827] p-8 space-y-5 shadow-2xl">
        <div className="space-y-2">
          <Link href="/" className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
            <span className="w-2 h-2 rounded-full bg-emerald-500" />
            AI AUDIO STUDIO
          </Link>
          <div className="flex items-center gap-2">
            <MailCheck className="w-5 h-5 text-emerald-400" />
            <h1 className="text-xl font-bold text-slate-100">Verify your Gmail OTP</h1>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Your account (<span className="font-mono text-slate-200">{displayEmail}</span>) must complete 6-digit OTP verification before accessing the studio.
          </p>
        </div>

        {hint && (
          <div className="px-3 py-2 rounded-md border border-emerald-800 bg-emerald-950/50 text-xs font-mono text-emerald-200">
            {hint}
          </div>
        )}
        {error && (
          <div className="px-3 py-2 rounded-md border border-red-800 bg-red-950/60 text-xs text-red-300">
            {error}
          </div>
        )}

        <form onSubmit={handleVerify} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">6-Digit OTP Code</label>
            <input
              type="text"
              inputMode="numeric"
              maxLength={6}
              required
              value={code}
              onChange={(e) => setCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
              placeholder="123456"
              className="w-full bg-[#0b0f17] border border-slate-700 rounded-md px-3 py-2.5 text-center text-lg tracking-[0.35em] font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
            />
          </div>

          <button
            type="submit"
            disabled={busy !== null || code.length !== 6}
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold disabled:opacity-50 transition"
          >
            {busy === "verify" ? "Verifying..." : "Verify & Enter Studio"}
            <ArrowRight className="w-4 h-4" />
          </button>
        </form>

        <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-xs">
          <button
            type="button"
            disabled={busy !== null}
            onClick={handleResend}
            className="inline-flex items-center gap-1.5 text-sky-400 hover:text-sky-300 disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${busy === "resend" ? "animate-spin" : ""}`} />
            Resend OTP
          </button>
          <button
            type="button"
            onClick={async () => {
              await logout();
              router.replace("/login");
            }}
            className="inline-flex items-center gap-1.5 text-slate-400 hover:text-slate-200"
          >
            <LogOut className="w-3.5 h-3.5" />
            Sign Out
          </button>
        </div>

        <div className="inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500">
          <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" />
          Full session is issued only after OTP verification
        </div>
      </div>
    </div>
  );
}

export default function VerifyOtpPage() {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-[#0b0f17] flex items-center justify-center text-sm font-mono text-slate-400">
          Loading verification...
        </div>
      }
    >
      <VerifyOtpInner />
    </Suspense>
  );
}
