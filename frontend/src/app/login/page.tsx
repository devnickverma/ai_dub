"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowLeft, ArrowRight, Captions, Eye, EyeOff, KeyRound, Lock, Mic2 } from "lucide-react";
import { api, ApiError, isVerifiedGmail } from "@/lib/api";
import { useAuth } from "@/components/auth-provider";
import { ThemeToggle } from "@/components/theme-provider";

export default function LoginPage() {
  const router = useRouter();
  const { user, loading, refreshUser } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!loading && user) {
      router.replace("/dashboard");
    }
  }, [loading, user, router]);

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
      await api.login({ email: email.trim(), password });
      await refreshUser();
      router.push("/dashboard");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to sign in.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text-primary)] flex flex-col items-center justify-center p-6 gap-5">
      <div className="max-w-4xl w-full flex items-center justify-between gap-4">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] transition"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Home
        </Link>
        <div className="flex items-center gap-3">
          <Link
            href="/register"
            className="text-xs font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] transition"
          >
            Create Account
          </Link>
          <ThemeToggle />
        </div>
      </div>
      <div className="max-w-4xl w-full grid grid-cols-1 md:grid-cols-2 border border-[var(--border-hairline)] rounded-2xl bg-[var(--surface)] overflow-hidden shadow-xl">
        <div className="p-8 bg-[var(--surface-2)] border-b md:border-b-0 md:border-r border-[var(--border-hairline)] flex flex-col justify-between space-y-6">
          <div className="space-y-4">
            <Link href="/" className="inline-flex items-center gap-2 text-xs font-mono text-[var(--text-primary)]">
              <img
                src="/brand/ai-dub-logo.png"
                alt="AI Dub"
                className="w-10 h-10 rounded-lg object-contain shrink-0"
              />
              AI DUB
            </Link>
            <h1 className="text-2xl font-bold text-[var(--text-primary)] tracking-tight">Welcome back</h1>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Sign in with your studio account to access your PDF Narration Reader, Video Dubbing workspace, and project library.
            </p>
            <div className="pt-2 space-y-2.5">
              <div className="flex items-center gap-2.5 text-xs text-[var(--text-primary)]">
                <span className="w-6 h-6 rounded-md pill-pdf border flex items-center justify-center shrink-0">
                  <Mic2 className="w-3.5 h-3.5" />
                </span>
                <span>Expressive Flux TTS Voices</span>
              </div>
              <div className="flex items-center gap-2.5 text-xs text-[var(--text-primary)]">
                <span className="w-6 h-6 rounded-md pill-video border flex items-center justify-center shrink-0">
                  <Captions className="w-3.5 h-3.5" />
                </span>
                <span>Hardcoded ASS Subtitles</span>
              </div>
              <div className="flex items-center gap-2.5 text-xs text-[var(--text-primary)]">
                <span className="w-6 h-6 rounded-md pill-active border flex items-center justify-center shrink-0">
                  <KeyRound className="w-3.5 h-3.5" />
                </span>
                <span>Encrypted BYOK Storage</span>
              </div>
            </div>
          </div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono text-[var(--text-muted)]">
            <Lock className="w-3.5 h-3.5 text-[var(--accent)]" />
            Protected studio session
          </div>
        </div>

        <div className="p-8 space-y-5">
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">Sign In</h2>

          {error && (
            <div className="px-3 py-2 rounded-lg border border-red-800/80 bg-red-950/60 text-xs text-red-300">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-[var(--text-muted)] mb-1.5">Gmail Address</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@gmail.com"
                className="w-full bg-[var(--surface-2)] border border-[var(--border-hairline)] rounded-lg px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)] transition"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--text-muted)] mb-1.5">Password</label>
              <div className="relative">
                <input
                  type={showPassword ? "text" : "password"}
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full bg-[var(--surface-2)] border border-[var(--border-hairline)] rounded-lg px-3.5 py-2.5 pr-10 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)] transition"
                />
                <button
                  type="button"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] focus:outline-none"
                >
                  {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 rounded-lg bg-[var(--action-bg)] hover:opacity-90 text-[var(--action-fg)] text-sm font-semibold disabled:opacity-50 shadow-sm transition"
            >
              {submitting ? "Signing in..." : "Sign In"}
              <ArrowRight className="w-4 h-4" />
            </button>
          </form>

          <p className="text-xs text-[var(--text-muted)]">
            Don&apos;t have an account?{" "}
            <Link href="/register" className="text-[var(--text-primary)] underline underline-offset-4 hover:opacity-80 font-medium">
              Create one
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
