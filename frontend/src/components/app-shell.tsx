"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  Film,
  KeyRound,
  LayoutDashboard,
  LogOut,
  ShieldCheck,
} from "lucide-react";
import { api } from "@/lib/api";
import { useAuth } from "@/components/auth-provider";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/studio/pdf", label: "PDF Narration", icon: BookOpen },
  { href: "/studio/video", label: "Video Dubbing", icon: Film },
  { href: "/usage", label: "Usage", icon: BarChart3 },
  { href: "/settings", label: "BYOK Vault", icon: KeyRound },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, loading, cloudAiReady, voiceCloningReady, logout } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  const [healthOk, setHealthOk] = useState<boolean | null>(null);

  useEffect(() => {
    if (loading) return;
    if (!user) {
      router.replace("/login");
    } else if (!user.is_email_verified && pathname !== "/settings" && pathname !== "/verify-otp") {
      router.replace("/verify-otp");
    }
  }, [loading, user, pathname, router]);

  useEffect(() => {
    let active = true;
    const ping = async () => {
      try {
        const res = await api.getHealth();
        if (active) setHealthOk(res.status === "ok" && res.database === "connected");
      } catch {
        if (active) setHealthOk(false);
      }
    };
    ping();
    const timer = setInterval(ping, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  if (loading || !user || (!user.is_email_verified && pathname !== "/settings" && pathname !== "/verify-otp")) {
    return (
      <div className="min-h-screen bg-[#0b0f17] flex items-center justify-center text-sm font-mono text-slate-400">
        Verifying studio session...
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100 flex">
      {/* Sidebar */}
      <aside className="w-60 border-r border-slate-800 bg-[#111827]/80 flex flex-col shrink-0">
        <div className="h-14 px-4 border-b border-slate-800 flex items-center gap-2.5">
          <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 shrink-0" />
          <Link href="/" className="font-semibold text-sm tracking-tight text-slate-100 truncate">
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
                className={`flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-medium transition ${
                  active
                    ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                    : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="p-3 pb-14 border-t border-slate-800 space-y-2 text-[11px] font-mono">
          <div className="flex items-center justify-between text-slate-400">
            <span>API Health</span>
            <span
              className={`inline-flex items-center gap-1 ${
                healthOk === true
                  ? "text-emerald-400"
                  : healthOk === false
                  ? "text-red-400"
                  : "text-slate-500"
              }`}
            >
              <Activity className="w-3 h-3" />
              {healthOk === true ? "Online" : healthOk === false ? "Offline" : "..."}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-slate-800 bg-[#111827]/50 px-6 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-2.5">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                cloudAiReady
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-amber-950/60 border-amber-800 text-amber-300"
              }`}
            >
              <ShieldCheck className="w-3 h-3" />
              {cloudAiReady ? "Cloud AI Ready" : "Cloud AI: Keys Required"}
            </span>

            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border ${
                voiceCloningReady
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-slate-900 border-slate-700 text-slate-400"
              }`}
            >
              <Cpu className="w-3 h-3" />
              {voiceCloningReady ? "GPU Worker: Connected" : "GPU Worker: Optional"}
            </span>

            <Link
              href="/settings"
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono border transition ${
                user.is_email_verified
                  ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                  : "bg-amber-950/60 border-amber-800 text-amber-300 hover:border-amber-600"
              }`}
            >
              {user.is_email_verified ? "Gmail Verified" : "OTP Unverified"}
            </Link>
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
