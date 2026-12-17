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

export interface VoiceOptionOut {
  id: string;
  name: string;
  trait: string;
}

export interface PdfVoicesOut {
  preferred_tts_provider: string;
  gemini_models: string[];
  gemini_voices: VoiceOptionOut[];
  deepgram_voices: VoiceOptionOut[];
}

export interface PdfProjectSummaryOut {
  id: string;
  title: string;
  status: string;
  page_count: number;
  generated_pages_count: number;
  created_at: string;
}

export interface PdfPageSummaryOut {
  page_number: number;
  status: string;
  duration_sec: number | null;
  has_audio: boolean;
  has_script: boolean;
}

export interface PdfProjectDetailOut {
  id: string;
  title: string;
  status: string;
  page_count: number;
  generated_pages_count: number;
  created_at: string;
  pages: PdfPageSummaryOut[];
}

export interface PdfPageOut {
  project_id: string;
  page_number: number;
  page_count: number;
  raw_text: string;
  narration_script: string | null;
  emotion_style: string | null;
  voice_id: string | null;
  audio_url: string | null;
  duration_sec: number | null;
  status: string;
  cached: boolean;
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

  getPdfVoices: () => request<PdfVoicesOut>("/api/pdf/voices", { cache: "no-store" }),

  listPdfProjects: () => request<PdfProjectSummaryOut[]>("/api/pdf/projects", { cache: "no-store" }),

  getPdfProject: (projectId: string) =>
    request<PdfProjectDetailOut>(`/api/pdf/projects/${projectId}`, { cache: "no-store" }),

  uploadPdfProject: async (file: File, title?: string): Promise<PdfProjectSummaryOut> => {
    const form = new FormData();
    form.append("file", file);
    if (title && title.trim()) {
      form.append("title", title.trim());
    }
    const res = await fetch("/api/pdf/projects", {
      method: "POST",
      credentials: "include",
      body: form,
    });
    if (!res.ok) {
      let detail = `Upload failed (${res.status})`;
      try {
        const data = await res.json();
        if (typeof data?.detail === "string") detail = data.detail;
      } catch {
        // ignore
      }
      throw new ApiError(res.status, detail);
    }
    return (await res.json()) as PdfProjectSummaryOut;
  },

  deletePdfProject: (projectId: string) =>
    request<{ deleted: boolean }>(`/api/pdf/projects/${projectId}`, { method: "DELETE" }),

  getPdfPage: (projectId: string, pageNumber: number) =>
    request<PdfPageOut>(`/api/pdf/projects/${projectId}/pages/${pageNumber}`, { cache: "no-store" }),

  preparePdfPageScript: (
    projectId: string,
    pageNumber: number,
    payload: { emotional_cues: boolean; tone_hint?: string }
  ) =>
    request<PdfPageOut>(`/api/pdf/projects/${projectId}/pages/${pageNumber}/script`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updatePdfPageScript: (
    projectId: string,
    pageNumber: number,
    payload: {
      narration_script: string;
      emotion_style?: string;
      voice_id?: string;
      invalidate_audio?: boolean;
    }
  ) =>
    request<PdfPageOut>(`/api/pdf/projects/${projectId}/pages/${pageNumber}/script`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  narratePdfPage: (
    projectId: string,
    pageNumber: number,
    payload: {
      provider?: "gemini_tts" | "deepgram_flux";
      model?: string;
      voice_id?: string;
      emotion_style?: string;
      speed?: number;
      expressivity?: number;
      emotional_cues?: boolean;
      force_regenerate?: boolean;
    }
  ) =>
    request<PdfPageOut>(`/api/pdf/projects/${projectId}/pages/${pageNumber}/narrate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
