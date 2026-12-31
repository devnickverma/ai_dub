"use client";

import React, { useEffect } from "react";
import { useRouter } from "next/navigation";
import { useAuth } from "@/components/auth-provider";

export function LandingGate({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!loading && user) {
      router.replace("/dashboard");
    }
  }, [loading, user, router]);

  if (loading || user) {
    return (
      <div className="min-h-screen bg-[var(--canvas)] flex items-center justify-center text-xs font-mono text-[var(--text-muted)]">
        {user ? "Opening studio..." : "Loading..."}
      </div>
    );
  }

  return <>{children}</>;
}
