"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowLeft, ArrowRight, Captions, Check, Eye, EyeOff, KeyRound, Mic2, ShieldCheck } from "lucide-react";
import { api, ApiError, isVerifiedGmail } from "@/lib/api";
import { useAuth } from "@/components/auth-provider";
import { ThemeToggle } from "@/components/theme-provider";

function getPasswordStrength(pw: string) {
  const checks = {
    len: pw.length >= 8,
    caseMix: /[a-z]/.test(pw) && /[A-Z]/.test(pw),
    num: /\d/.test(pw),
    special: /[^A-Za-z0-9]/.test(pw),
  };
  const score = Object.values(checks).filter(Boolean).length;
  const levels = [
    { label: "Weak", color: "bg-red-500", text: "text-red-400" },
    { label: "Weak", color: "bg-red-500", text: "text-red-400" },
    { label: "Fair", color: "bg-amber-500", text: "text-amber-400" },
    { label: "Good", color: "bg-sky-500", text: "text-sky-400" },
    { label: "Strong", color: "bg-emerald-500", text: "text-emerald-400" },
  ];
  return { checks, score, ...levels[score] };
}

export default function RegisterPage() {
  const router = useRouter();
  const { user, loading, refreshUser } = useAuth();
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!loading && user) {
      router.replace("/dashboard");
    }
  }, [loading, user, router]);

  const strength = useMemo(() => getPasswordStrength(password), [password]);
  const passwordsMatch = !confirmPassword || password === confirmPassword;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    if (username.trim().length < 3) {
      setError("Username must be at least 3 characters.");
      return;
    }
    if (!isVerifiedGmail(email)) {
      setError("Only @gmail.com email addresses are allowed.");
      return;
    }
    if (password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }
    setSubmitting(true);
    try {
      await api.register({ username: username.trim(), email: email.trim(), password });
      await refreshUser();
      router.push("/dashboard");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to create account.");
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
            href="/login"
            className="text-xs font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] transition"
          >
            Sign In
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
            <h1 className="text-2xl font-bold text-[var(--text-primary)] tracking-tight">Create your studio account</h1>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Create your account to narrate documents and dub videos with natural voices, multi-speaker timing, and clean exports.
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
            <ShieldCheck className="w-3.5 h-3.5 text-[var(--accent)]" />
            Private workspace &bull; Encrypted credentials
          </div>
        </div>

        <div className="p-8 space-y-5">
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">Create Account</h2>

          {error && (
            <div className="px-3 py-2 rounded-lg border border-red-800/80 bg-red-950/60 text-xs text-red-300">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-[var(--text-muted)] mb-1.5">Username</label>
              <input
                type="text"
                required
                minLength={3}
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="e.g. alex_studio"
                className="w-full bg-[var(--surface-2)] border border-[var(--border-hairline)] rounded-lg px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)] transition"
              />
            </div>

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
                  minLength={8}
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

              {password.length > 0 && (
                <div className="mt-2 space-y-1.5">
                  <div className="grid grid-cols-4 gap-1.5">
                    {[1, 2, 3, 4].map((lvl) => (
                      <div
                        key={lvl}
                        className={`h-1.5 rounded-full transition-colors ${
                          strength.score >= lvl ? "bg-[var(--text-primary)]" : "bg-[var(--border-hairline)]"
                        }`}
                      />
                    ))}
                  </div>
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-[var(--text-primary)]">{strength.label}</span>
                    <div className="flex items-center gap-2 text-[var(--text-muted)]">
                      <span className={strength.checks.len ? "text-[var(--text-primary)] inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.len && <Check className="w-3 h-3" />}8+ chars
                      </span>
                      <span className={strength.checks.caseMix ? "text-[var(--text-primary)] inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.caseMix && <Check className="w-3 h-3" />}Aa
                      </span>
                      <span className={strength.checks.num ? "text-[var(--text-primary)] inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.num && <Check className="w-3 h-3" />}0-9
                      </span>
                      <span className={strength.checks.special ? "text-[var(--text-primary)] inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.special && <Check className="w-3 h-3" />}!@#
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--text-muted)] mb-1.5">Confirm Password</label>
              <div className="relative">
                <input
                  type={showConfirm ? "text" : "password"}
                  required
                  minLength={8}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="••••••••"
                  className={`w-full bg-[var(--canvas)] border rounded-lg px-3.5 py-2.5 pr-10 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 transition ${
                    passwordsMatch
                      ? "border-[var(--border-hairline)] focus:ring-zinc-400"
                      : "border-red-500 focus:ring-red-500/30 focus:border-red-500"
                  }`}
                />
                <button
                  type="button"
                  aria-label={showConfirm ? "Hide confirm password" : "Show confirm password"}
                  onClick={() => setShowConfirm((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] focus:outline-none"
                >
                  {showConfirm ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
              {!passwordsMatch && (
                <p className="mt-1 text-[11px] text-red-400">Passwords do not match.</p>
              )}
            </div>

            <button
              type="submit"
              disabled={submitting || !passwordsMatch}
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 rounded-lg bg-[var(--action-bg)] hover:opacity-90 text-[var(--action-fg)] text-sm font-semibold disabled:opacity-50 shadow-sm transition"
            >
              {submitting ? "Creating account..." : "Create Account"}
              <ArrowRight className="w-4 h-4" />
            </button>
          </form>

          <p className="text-xs text-[var(--text-muted)]">
            Already have an account?{" "}
            <Link href="/login" className="text-[var(--text-primary)] underline underline-offset-4 hover:opacity-80 font-medium">
              Sign in
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
