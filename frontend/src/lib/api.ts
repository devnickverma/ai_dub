export type TtsProvider = "gemini_tts" | "deepgram_flux" | "indextts";

export interface HealthResponse {
  status: string;
  database: string;
}

export interface UserOut {
  id: string;
  username: string;
  email: string;
  role: string;
  created_at: string;
  cloud_ai_ready: boolean;
  voice_cloning_ready: boolean;
}

export interface IntegrationStatusOut {
  gemini_configured: boolean;
  gemini_hint: string | null;
  deepgram_configured: boolean;
  deepgram_hint: string | null;
  indextts_configured: boolean;
  indextts_url: string | null;
  indextts_token_hint: string | null;
  preferred_tts_provider: TtsProvider;
  cloud_ai_ready: boolean;
  voice_cloning_ready: boolean;
  updated_at: string | null;
}

export interface IntegrationUpdateRequest {
  gemini_api_key?: string;
  deepgram_api_key?: string;
  indextts_url?: string;
  indextts_token?: string;
  preferred_tts_provider?: TtsProvider;
}

export interface WorkerHealthOut {
  reachable: boolean;
  status_code: number | null;
  url: string;
  detail: string;
}

export interface UsageLogOut {
  id: string;
  provider: string;
  operation: string;
  chars_or_seconds: number;
  status: string;
  created_at: string;
}

export interface ProviderAggregateOut {
  provider: string;
  total_calls: number;
  total_chars_or_seconds: number;
}

export interface UsageSummaryOut {
  logs: UsageLogOut[];
  totals_by_provider: ProviderAggregateOut[];
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(path, {
    ...init,
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(init.headers || {}),
    },
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data?.detail) && data.detail[0]?.msg) {
        detail = data.detail[0].msg;
      }
    } catch {
      // ignore JSON parse failure
    }
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export const api = {
  getHealth: () => request<HealthResponse>("/api/health", { cache: "no-store" }),

  register: (payload: { username: string; email: string; password: string }) =>
    request<UserOut>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  login: (payload: { email: string; password: string }) =>
    request<UserOut>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  logout: () =>
    request<{ logged_out: boolean }>("/api/auth/logout", {
      method: "POST",
    }),

  getMe: () => request<UserOut>("/api/auth/me", { cache: "no-store" }),

  getIntegrations: () => request<IntegrationStatusOut>("/api/integrations", { cache: "no-store" }),

  updateIntegrations: (payload: IntegrationUpdateRequest) =>
    request<IntegrationStatusOut>("/api/integrations", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  deleteIntegration: (keyName: "gemini" | "deepgram" | "indextts") =>
    request<IntegrationStatusOut>(`/api/integrations/${keyName}`, {
      method: "DELETE",
    }),

  testIndexTtsWorker: (payload?: { indextts_url?: string; indextts_token?: string }) =>
    request<WorkerHealthOut>("/api/integrations/indextts/test", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),

  getUsage: () => request<UsageSummaryOut>("/api/usage", { cache: "no-store" }),
};
