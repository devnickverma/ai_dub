"use client";

import React, { useEffect } from "react";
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
  ShieldCheck,
  WifiOff,
} from "lucide-react";
import { useAuth } from "@/components/auth-provider";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/library", label: "Library", icon: FolderOpen },
  { href: "/studio/pdf", label: "PDF Narration", icon: BookOpen },
  { href: "/studio/video", label: "Video Dubbing", icon: Film },
  { href: "/usage", label: "Usage", icon: BarChart3 },
  { href: "/settings", label: "API Keys & Setup", icon: KeyRound },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, loading, apiOnline, cloudAiReady, voiceCloningReady, logout } = useAuth();
  const pathname = usePathname();
  const router = useRouter();

  useEffect(() => {
    if (!loading && !user) {
      router.replace("/login");
    }
  }, [loading, user, router]);

  if (loading || !user) {
    return (
      <div className="min-h-screen bg-[#030508] flex items-center justify-center text-sm font-mono text-slate-400">
        Verifying studio session...
      </div>
    );
  }

  return (
    <div className="min-h-screen text-slate-100 flex">
      <aside className="w-60 border-r border-white/10 bg-black/55 backdrop-blur-xl flex flex-col shrink-0">
        <div className="h-14 px-4 border-b border-white/10 flex items-center gap-2.5">
          <span className="w-2.5 h-2.5 rounded-full bg-sky-400 shadow-[0_0_10px_rgba(56,189,248,0.6)] shrink-0" />
          <Link href="/" className="font-semibold text-sm tracking-tight text-white truncate">
            AI Audio Studio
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
                className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-medium transition ${
                  active
                    ? "bg-sky-500/15 text-sky-300 border border-sky-400/30 shadow-sm"
                    : "text-slate-400 hover:text-white hover:bg-white/5 border border-transparent"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        {!apiOnline && (
          <div className="bg-amber-950/70 backdrop-blur-md border-b border-amber-800/70 px-6 py-2 flex items-center gap-2 text-xs text-amber-200">
            <WifiOff className="w-3.5 h-3.5 shrink-0" />
            <span>Connection temporarily unavailable. Reconnecting...</span>
          </div>
        )}

        <header className="h-14 border-b border-white/10 bg-black/40 backdrop-blur-xl px-6 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-2.5">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                cloudAiReady
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-amber-950/60 border-amber-800 text-amber-300"
              }`}
            >
              <ShieldCheck className="w-3 h-3" />
              {cloudAiReady ? "Studio Keys Ready" : "API Keys Required"}
            </span>

            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                voiceCloningReady
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-slate-900 border-slate-700 text-slate-400"
              }`}
            >
              <Cpu className="w-3 h-3" />
              {voiceCloningReady ? "Cloud GPU: Connected" : "Cloud GPU: Optional"}
            </span>
          </div>

          <div className="flex items-center gap-3">
            <span className="px-2.5 py-1 rounded bg-[#0b0f17] border border-slate-800 text-xs font-mono text-slate-300">
              {user.username}
            </span>
            <button
              onClick={async () => {
                await logout();
                router.push("/login");
              }}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-slate-800 hover:border-slate-700 text-xs text-slate-400 hover:text-slate-100 transition"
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
