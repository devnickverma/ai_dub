"use client";

import React, { useEffect, useState } from "react";
import { BarChart3 } from "lucide-react";
import { AppShell } from "@/components/app-shell";
import { api, UsageSummaryOut } from "@/lib/api";

export default function UsagePage() {
  const [data, setData] = useState<UsageSummaryOut | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .getUsage()
      .then(setData)
      .catch(() => setData(null))
      .finally(() => setLoading(false));
  }, []);

  return (
    <AppShell>
      <div className="max-w-5xl mx-auto space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">Usage &amp; Activity</h1>
          <p className="text-xs text-slate-400 mt-1">
            Per-provider API telemetry recorded for your studio account.
          </p>
        </div>

        {/* Provider Summary Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {[
            { key: "gemini", label: "Script & Vision" },
            { key: "deepgram", label: "Speech & Voice" },
            { key: "indextts", label: "Cloud GPU" },
          ].map((prov) => {
            const agg = data?.totals_by_provider.find((t) => t.provider === prov.key);
            return (
              <div key={prov.key} className="border border-slate-800 bg-[#111827] rounded-xl p-5 space-y-1">
                <div className="text-xs font-mono uppercase text-slate-400">{prov.label}</div>
                <div className="text-2xl font-bold font-mono text-slate-100">{agg?.total_calls ?? 0} calls</div>
                <div className="text-xs font-mono text-emerald-400">
                  {(agg?.total_chars_or_seconds ?? 0).toFixed(1)} chars / sec
                </div>
              </div>
            );
          })}
        </div>

        {/* Recent Activity Table */}
        <div className="border border-slate-800 bg-[#111827] rounded-xl overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-800 flex items-center gap-2 text-xs font-mono text-slate-300">
            <BarChart3 className="w-4 h-4 text-emerald-400" />
            RECENT ACTIVITY
          </div>

          {loading ? (
            <div className="p-8 text-center text-xs font-mono text-slate-500">Loading usage logs...</div>
          ) : !data || data.logs.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              No usage events recorded yet. Run PDF Narration or Video Dubbing to see activity here.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] font-mono text-slate-400 bg-[#0b0f17]/60">
                  <tr>
                    <th className="px-4 py-2.5">Provider</th>
                    <th className="px-4 py-2.5">Operation</th>
                    <th className="px-4 py-2.5">Units</th>
                    <th className="px-4 py-2.5">Status</th>
                    <th className="px-4 py-2.5">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono">
                  {data.logs.map((row) => (
                    <tr key={row.id} className="hover:bg-slate-800/30">
                      <td className="px-4 py-2.5 text-slate-200">{row.provider}</td>
                      <td className="px-4 py-2.5 text-slate-300">{row.operation}</td>
                      <td className="px-4 py-2.5 text-slate-300">{row.chars_or_seconds.toFixed(1)}</td>
                      <td className="px-4 py-2.5">
                        <span className="px-2 py-0.5 rounded text-[10px] bg-emerald-950/60 border border-emerald-800 text-emerald-300">
                          {row.status}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-slate-500">
                        {new Date(row.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </AppShell>
  );
}
