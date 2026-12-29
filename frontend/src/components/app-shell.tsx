"use client";

import React, { useEffect, useRef } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  BarChart3,
  BookOpen,
  Cpu,
  Film,
  FolderOpen,
  KeyRound,
  LayoutDashboard,
  LogOut,
  Mic,
  ShieldCheck,
  Sparkles,
  Volume2,
  WifiOff,
} from "lucide-react";
import { useAuth } from "@/components/auth-provider";
import { ThemeToggle } from "@/components/theme-provider";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard, accent: "bg-indigo-400" },
  { href: "/library", label: "Library", icon: FolderOpen, accent: "bg-sky-400" },
  { href: "/studio/pdf", label: "PDF Narration", icon: BookOpen, accent: "bg-violet-400" },
  { href: "/studio/video", label: "Video Dubbing", icon: Film, accent: "bg-cyan-400" },
  { href: "/studio/tts", label: "Text to Speech", icon: Volume2, accent: "bg-fuchsia-400" },
  { href: "/studio/stt", label: "Speech to Text", icon: Mic, accent: "bg-emerald-400" },
  { href: "/studio/voices", label: "Voice Demos", icon: Sparkles, accent: "bg-amber-400" },
  { href: "/usage", label: "Usage", icon: BarChart3, accent: "bg-indigo-400" },
  { href: "/settings", label: "API Keys & Setup", icon: KeyRound, accent: "bg-indigo-400" },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, loading, apiOnline, dbError, offline, cloudAiReady, voiceCloningReady, logout } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  const loggingOutRef = useRef(false);

  useEffect(() => {
    if (!loading && !user && !loggingOutRef.current) {
      router.replace("/login");
    }
  }, [loading, user, router]);

  if (loading || !user) {
    return (
      <div className="min-h-screen bg-[var(--canvas)] flex items-center justify-center text-sm font-mono text-[var(--text-muted)]">
        Verifying studio session...
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text-primary)] flex">
      <aside className="w-60 border-r border-[var(--border-hairline)] bg-[var(--surface)]/80 backdrop-blur-xl flex flex-col shrink-0">
        <div className="h-14 px-4 border-b border-[var(--border-hairline)] flex items-center">
          <Link href="/dashboard" className="inline-flex items-center gap-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] rounded">
            <img
              src="/brand/ai-dub-logo.png"
              alt="AI Dub"
              className="h-9 w-9 object-contain"
            />
            <span className="text-base font-bold tracking-tight bg-gradient-to-r from-indigo-400 via-violet-400 to-cyan-400 bg-clip-text text-transparent">
              AI Dub
            </span>
          </Link>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`relative flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  active
                    ? "bg-[var(--surface-2)] text-[var(--text-primary)] border border-[var(--border-hairline)]"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--surface-2)]/70 border border-transparent"
                }`}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className={`absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r-full ${item.accent}`}
                  />
                )}
                <Icon className={`w-4 h-4 shrink-0 ${active ? "text-[var(--accent)]" : ""}`} />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        {(offline || dbError || !apiOnline) && (
          <div className="bg-red-950/70 border-b border-red-800/70 px-6 py-2 flex items-center gap-2 text-xs text-red-200">
            <WifiOff className="w-3.5 h-3.5 shrink-0" />
            <span>
              {offline
                ? "Internet disconnected. Checking connection..."
                : dbError
                ? "Database unreachable or backend error. Check database connectivity."
                : "Server busy or unreachable. Retrying..."}
            </span>
          </div>
        )}

        <header className="h-14 border-b border-[var(--border-hairline)] bg-[var(--surface)] px-6 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                cloudAiReady ? "pill-ready" : "pill-failed"
              }`}
            >
              <ShieldCheck className="w-3 h-3" />
              {cloudAiReady ? "Studio Keys Ready" : "API Keys Required"}
            </span>

            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                voiceCloningReady
                  ? "pill-active"
                  : "bg-[var(--surface-2)] border-[var(--border-hairline)] text-[var(--text-muted)]"
              }`}
            >
              <Cpu className="w-3 h-3" />
              {voiceCloningReady ? "Cloud GPU: Connected" : "Cloud GPU: Optional"}
            </span>
          </div>

          <div className="flex items-center gap-3">
            <ThemeToggle />
            <span className="px-2.5 py-1 rounded bg-[var(--surface-2)] border border-[var(--border-hairline)] text-xs font-mono text-[var(--text-primary)]">
              {user.username}
            </span>
            <button
              onClick={async () => {
                loggingOutRef.current = true;
                await logout();
                router.replace("/");
              }}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-[var(--border-hairline)] hover:bg-[var(--surface-2)] text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition"
            >
              <LogOut className="w-3.5 h-3.5" />
              Logout
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
}
