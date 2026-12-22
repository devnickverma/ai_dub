"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Lock } from "lucide-react";
import { api, ApiError, isVerifiedGmail } from "@/lib/api";
import { useAuth } from "@/components/auth-provider";

export default function LoginPage() {
  const router = useRouter();
  const { refreshUser } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    if (!isVerifiedGmail(email)) {
      setError("Only @gmail.com email addresses are allowed.");
      return;
    }
    if (!password) {
      setError("Please enter your password.");
      return;
    }
    setSubmitting(true);
    try {
      const res = await api.login({ email: email.trim(), password });
      await refreshUser();
      if (res.requires_verification || !res.is_email_verified) {
        const qs = new URLSearchParams({ email: res.email });
        if (res.dev_otp) qs.set("dev_otp", res.dev_otp);
        router.push(`/verify-otp?${qs.toString()}`);
      } else {
        router.push("/dashboard");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to sign in.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100 flex items-center justify-center p-6">
      <div className="max-w-4xl w-full grid grid-cols-1 md:grid-cols-2 border border-slate-800 rounded-2xl bg-[#111827] overflow-hidden shadow-2xl">
        {/* Left Info Panel */}
        <div className="p-8 bg-[#0f1623] border-b md:border-b-0 md:border-r border-slate-800 flex flex-col justify-between space-y-6">
          <div className="space-y-3">
            <Link href="/" className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              AI AUDIO STUDIO
            </Link>
            <h1 className="text-2xl font-bold text-slate-100">Welcome back</h1>
            <p className="text-xs text-slate-400 leading-relaxed">
              Sign in with your studio email and password to access your encrypted BYOK key vault, PDF Narration Reader, and Video Dubbing workspace.
            </p>
          </div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono text-slate-500">
            <Lock className="w-3.5 h-3.5 text-emerald-500" />
            HTTP-only JWT session &bull; AES-256-GCM key vault
          </div>
        </div>

        {/* Right Form Panel */}
        <div className="p-8 space-y-5">
          <h2 className="text-lg font-semibold text-slate-100">Sign In</h2>

          {error && (
            <div className="px-3 py-2 rounded-md border border-red-800 bg-red-950/60 text-xs text-red-300">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Email</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@gmail.com"
                className="w-full bg-[#0b0f17] border border-slate-800 rounded-md px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-emerald-500"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">Password</label>
              <input
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full bg-[#0b0f17] border border-slate-800 rounded-md px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-emerald-500"
              />
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold disabled:opacity-50 transition"
            >
              {submitting ? "Signing in..." : "Sign In"}
              <ArrowRight className="w-4 h-4" />
            </button>
          </form>

          <p className="text-xs text-slate-400">
            Don&apos;t have an account?{" "}
            <Link href="/register" className="text-emerald-400 hover:text-emerald-300 font-medium">
              Create one
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
