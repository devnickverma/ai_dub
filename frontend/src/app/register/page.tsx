"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Check, Eye, EyeOff, ShieldCheck } from "lucide-react";
import { api, ApiError, isVerifiedGmail } from "@/lib/api";
import { useAuth } from "@/components/auth-provider";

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
    <div className="min-h-screen text-slate-100 flex items-center justify-center p-6">
      <div className="max-w-4xl w-full grid grid-cols-1 md:grid-cols-2 border border-white/10 rounded-2xl bg-black/60 backdrop-blur-xl overflow-hidden shadow-2xl">
        <div className="p-8 bg-[#0f1623] border-b md:border-b-0 md:border-r border-slate-800 flex flex-col justify-between space-y-6">
          <div className="space-y-3">
            <Link href="/" className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              AI AUDIO STUDIO
            </Link>
            <h1 className="text-2xl font-bold text-slate-100 tracking-tight">Create your studio account</h1>
            <p className="text-xs text-slate-400 leading-relaxed">
              Create your account to narrate documents and dub videos with natural voices, multi-speaker timing, and collaborative sharing.
            </p>
          </div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono text-slate-400">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" />
            Private workspace &bull; Encrypted credentials
          </div>
        </div>

        <div className="p-8 space-y-5">
          <h2 className="text-lg font-semibold text-slate-100">Create Account</h2>

          {error && (
            <div className="px-3 py-2 rounded-lg border border-red-800/80 bg-red-950/60 text-xs text-red-300">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Username</label>
              <input
                type="text"
                required
                minLength={3}
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="e.g. alex_studio"
                className="w-full bg-[#0b0f17] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-emerald-500/40 focus:border-emerald-500 transition"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Gmail Address</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@gmail.com"
                className="w-full bg-[#0b0f17] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-emerald-500/40 focus:border-emerald-500 transition"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Password</label>
              <div className="relative">
                <input
                  type={showPassword ? "text" : "password"}
                  required
                  minLength={8}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full bg-[#0b0f17] border border-slate-700/80 rounded-lg px-3.5 py-2.5 pr-10 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-emerald-500/40 focus:border-emerald-500 transition"
                />
                <button
                  type="button"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-slate-400 hover:text-slate-200 focus:outline-none focus:text-emerald-400"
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
                          strength.score >= lvl ? strength.color : "bg-slate-800"
                        }`}
                      />
                    ))}
                  </div>
                  <div className="flex items-center justify-between text-[11px]">
                    <span className={`font-medium ${strength.text}`}>{strength.label}</span>
                    <div className="flex items-center gap-2 text-slate-500">
                      <span className={strength.checks.len ? "text-emerald-400 inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.len && <Check className="w-3 h-3" />}8+ chars
                      </span>
                      <span className={strength.checks.caseMix ? "text-emerald-400 inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.caseMix && <Check className="w-3 h-3" />}Aa
                      </span>
                      <span className={strength.checks.num ? "text-emerald-400 inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.num && <Check className="w-3 h-3" />}0-9
                      </span>
                      <span className={strength.checks.special ? "text-emerald-400 inline-flex items-center gap-0.5" : ""}>
                        {strength.checks.special && <Check className="w-3 h-3" />}!@#
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Confirm Password</label>
              <div className="relative">
                <input
                  type={showConfirm ? "text" : "password"}
                  required
                  minLength={8}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="••••••••"
                  className={`w-full bg-[#0b0f17] border rounded-lg px-3.5 py-2.5 pr-10 text-sm text-slate-100 focus:outline-none focus:ring-2 transition ${
                    passwordsMatch
                      ? "border-slate-700/80 focus:ring-emerald-500/40 focus:border-emerald-500"
                      : "border-red-500 focus:ring-red-500/30 focus:border-red-500"
                  }`}
                />
                <button
                  type="button"
                  aria-label={showConfirm ? "Hide confirm password" : "Show confirm password"}
                  onClick={() => setShowConfirm((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-slate-400 hover:text-slate-200 focus:outline-none focus:text-emerald-400"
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
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold disabled:opacity-50 shadow-sm transition"
            >
              {submitting ? "Creating account..." : "Create Account"}
              <ArrowRight className="w-4 h-4" />
            </button>
          </form>

          <p className="text-xs text-slate-400">
            Already have an account?{" "}
            <Link href="/login" className="text-emerald-400 hover:text-emerald-300 font-medium">
              Sign in
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
