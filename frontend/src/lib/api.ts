export type TtsProvider = "gemini_tts" | "deepgram_flux" | "indextts";

const DIRECT_UPLOAD_BASE = (process.env.NEXT_PUBLIC_DIRECT_BACKEND_URL || "").replace(/\/+$/, "");

async function getDirectUploadHeaders(): Promise<Record<string, string>> {
  if (!DIRECT_UPLOAD_BASE) return {};
  const res = await fetch("/api/auth/upload-token", {
    credentials: "include",
    cache: "no-store",
  });
  if (!res.ok) return {};
  try {
    const data = (await res.json()) as { token?: string };
    if (data?.token) {
      return { Authorization: `Bearer ${data.token}` };
    }
  } catch {
    // fall back to cookie-only
  }
  return {};
}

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

export function isVerifiedGmail(email: string): boolean {
  const norm = (email || "").trim().toLowerCase();
  if (!norm || !norm.includes("@")) return false;
  const [local, domain] = norm.split("@");
  if (!local || domain !== "gmail.com" || local.includes("..")) return false;
  return /^[a-z0-9](?:[a-z0-9.+_-]{0,62}[a-z0-9])?@gmail\.com$/.test(norm);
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

export interface VoiceCatalogEntryOut {
  id: string;
  name: string;
  gender: string;
  tone: string;
  sample_text: string;
}

export interface VoiceCatalogEngineOut {
  id: string;
  name: string;
  tagline: string;
  voices: VoiceCatalogEntryOut[];
}

export interface PdfVoicesOut {
  preferred_tts_provider: string;
  gemini_models: string[];
  fallback_text_models: string[];
  gemini_voices: VoiceOptionOut[];
  deepgram_voices: VoiceOptionOut[];
}

export interface PdfProjectSummaryOut {
  id: string;
  title: string;
  status: string;
  description?: string | null;
  file_size_bytes?: number | null;
  page_count: number;
  generated_pages_count: number;
  scripts_done?: number;
  audio_done?: number;
  clips_done?: number;
  total_pages?: number;
  queue_status?: string;
  queue_position?: number | null;
  progress_pct?: number;
  stage_label?: string | null;
  eta_seconds?: number | null;
  error?: string | null;
  created_at: string;
  completed_at?: string | null;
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
  has_text: boolean;
  is_image_based: boolean;
  narration_script: string | null;
  emotion_style: string | null;
  voice_id: string | null;
  audio_url: string | null;
  duration_sec: number | null;
  status: string;
  cached: boolean;
  model_used?: string | null;
  fallback_attempts?: { model: string; status: string; reason?: string }[];
}

export interface PdfPageStatusOut {
  page_number: number;
  status: string;
  duration_sec: number | null;
  prev_duration_sec?: number | null;
  has_audio: boolean;
  skipped: boolean;
  skip_reason?: string | null;
  last_prompt: string | null;
  voice_id: string | null;
  expressivity: number;
  speed: number;
  model_used: string | null;
  dg_breaks_applied?: number | null;
  script_chars?: number | null;
  updated_at?: string | null;
  message?: string | null;
}

export type DocTypeOption =
  | "auto"
  | "manga_comic"
  | "fiction_storybook"
  | "educational_textbook"
  | "notes_study"
  | "research_report"
  | "business_slides"
  | "qa_worksheet"
  | "exact_verbatim"
  | "other_custom";

export interface DocProfileSummaryOut {
  doc_type: string;
  tone: string;
  reading_order: string;
  suggested_expressivity: number;
  language_hint: string;
  source: string;
  language_note?: string | null;
}

export type DetailLevelOption = "concise" | "moderate" | "descriptive";
export type VideoQualityOption = "draft" | "balanced" | "crisp" | "master";
export type FramingModeOption = "auto" | "fit_page" | "16:9";

export interface PdfJobStatusOut {
  project_id: string;
  state: "idle" | "running" | "completed" | "failed" | "cancelled";
  queue_status?: string;
  queue_position?: number | null;
  stage: string;
  eta_seconds?: number | null;
  current_page: number;
  total_pages: number;
  scripts_done?: number;
  audio_done?: number;
  clips_done?: number;
  start_page: number;
  end_page: number;
  percent: number;
  model_used: string | null;
  video_ready: boolean;
  video_stale: boolean;
  video_duration_sec: number | null;
  video_updated_at: string | null;
  error: string | null;
  failed_pages?: number[];
  doc_profile?: DocProfileSummaryOut | null;
  pages: PdfPageStatusOut[];
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function isTransientNetworkError(err: unknown): boolean {
  if (err instanceof DOMException && err.name === "AbortError") return true;
  if (err instanceof ApiError && (err.status === 0 || err.status === 502 || err.status === 503 || err.status === 504)) {
    return true;
  }
  if (err instanceof Error && /timed out|timeout|aborted|unreachable|gateway|disconnected|network/i.test(err.message)) {
    return true;
  }
  return false;
}

export function formatUiError(err: unknown, fallback: string): string | null {
  if (isTransientNetworkError(err)) return null;
  if (err instanceof ApiError) return err.message || fallback;
  return fallback;
}

export function sanitizeHttpErrorText(status: number, rawText: string, fallbackPrefix = "Request failed"): string {
  const txt = (rawText || "").trim();
  if (!txt) return `${fallbackPrefix} (${status})`;
  if (/<(?:!doctype|html|head|body|title)\b/i.test(txt)) {
    if (status === 502 || status === 503 || status === 504) return `HTTP ${status}`;
    return `${fallbackPrefix} (HTTP ${status})`;
  }
  try {
    const data = JSON.parse(txt);
    if (typeof data?.detail === "string") return data.detail;
    if (Array.isArray(data?.detail) && data.detail[0]?.msg) return String(data.detail[0].msg);
  } catch {
    // plain text error
  }
  return `${fallbackPrefix} (${status}): ${txt.slice(0, 200)}`;
}

const _inflightGets = new Map<string, Promise<unknown>>();
const _getCache = new Map<string, { data: unknown; expiresAt: number }>();
const GET_CACHE_TTL_MS = 1500;

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method || "GET").toUpperCase();
  if (method !== "GET") {
    _getCache.clear();
  }

  const cacheable = method === "GET" && !init.signal;
  if (cacheable) {
    const cached = _getCache.get(path);
    if (cached && cached.expiresAt > Date.now()) {
      return cached.data as T;
    }
    const inflight = _inflightGets.get(path);
    if (inflight) {
      return inflight as Promise<T>;
    }
  }

  const exec = (async (): Promise<T> => {
    const timeoutMs = method === "GET" ? 15000 : 120000;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    if (init.signal) {
      if (init.signal.aborted) controller.abort();
      else init.signal.addEventListener("abort", () => controller.abort(), { once: true });
    }

    let res: Response;
    try {
      res = await fetch(path, {
        ...init,
        signal: controller.signal,
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
          ...(init.headers || {}),
        },
      });
    } catch (err) {
      if (typeof navigator !== "undefined" && !navigator.onLine) {
        throw new ApiError(0, "");
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        throw new ApiError(504, "");
      }
      throw new ApiError(503, "");
    } finally {
      clearTimeout(timer);
    }

    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const text = await res.text();
        if (text) {
          detail = sanitizeHttpErrorText(res.status, text, "Request failed");
        }
      } catch {
        // ignore body read failure
      }
      throw new ApiError(res.status, detail);
    }

    const parsed = (await res.json()) as T;
    if (cacheable) {
      _getCache.set(path, { data: parsed, expiresAt: Date.now() + GET_CACHE_TTL_MS });
    }
    return parsed;
  })();

  if (cacheable) {
    _inflightGets.set(path, exec);
    exec.then(
      () => _inflightGets.delete(path),
      () => _inflightGets.delete(path)
    );
  }
  return exec;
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

  getVoicesCatalog: () => request<{ engines: VoiceCatalogEngineOut[] }>("/api/voices/catalog", { cache: "no-store" }),

  listPdfProjects: () => request<PdfProjectSummaryOut[]>("/api/pdf/projects", { cache: "no-store" }),

  getPdfProject: (projectId: string) =>
    request<PdfProjectDetailOut>(`/api/pdf/projects/${projectId}`, { cache: "no-store" }),

  uploadPdfProject: async (file: File, title?: string): Promise<PdfProjectSummaryOut> => {
    const form = new FormData();
    form.append("file", file);
    if (title && title.trim()) {
      form.append("title", title.trim());
    }
    const headers = await getDirectUploadHeaders();
    const res = await fetch(`${DIRECT_UPLOAD_BASE}/api/pdf/projects`, {
      method: "POST",
      credentials: "include",
      headers,
      body: form,
    });
    if (!res.ok) {
      let detail = `Upload failed (${res.status})`;
      try {
        const text = await res.text();
        if (text) detail = sanitizeHttpErrorText(res.status, text, "Upload failed");
      } catch {
        // ignore body read failure
      }
      throw new ApiError(res.status, detail);
    }
    return (await res.json()) as PdfProjectSummaryOut;
  },

  renamePdfProject: (projectId: string, title: string) =>
    request<{ id: string; title: string }>(`/api/pdf/projects/${projectId}`, {
      method: "PATCH",
      body: JSON.stringify({ title }),
    }),

  deletePdfProject: (projectId: string) =>
    request<{ deleted: boolean }>(`/api/pdf/projects/${projectId}`, { method: "DELETE" }),

  getPdfPage: (projectId: string, pageNumber: number) =>
    request<PdfPageOut>(`/api/pdf/projects/${projectId}/pages/${pageNumber}`, { cache: "no-store" }),

  preparePdfPageScript: (
    projectId: string,
    pageNumber: number,
    payload: {
      mode?: "auto" | "exact" | "clean" | "manga";
      emotional_cues: boolean;
      tone_hint?: string;
      preferred_text_model?: string;
    }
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

  generatePdfVideo: (
    projectId: string,
    payload: {
      start_page?: number;
      end_page?: number;
      voice_id?: string;
      expressivity?: number | null;
      speed?: number;
      mode?: "auto" | "exact" | "clean" | "manga";
      doc_type?: DocTypeOption;
      detail_level?: DetailLevelOption;
      quality?: VideoQualityOption;
      framing?: FramingModeOption;
      skip_pages?: string;
      auto_skip_boilerplate?: boolean;
      include_subtitles?: boolean;
      custom_brief?: string;
      force_regenerate?: boolean;
      retry_failed_only?: boolean;
    }
  ) =>
    request<PdfJobStatusOut>(`/api/pdf/projects/${projectId}/generate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  retryFailedPdfPages: (
    projectId: string,
    payload: {
      start_page?: number;
      end_page?: number;
      voice_id?: string;
      expressivity?: number | null;
      speed?: number;
      mode?: "auto" | "exact" | "clean" | "manga";
      doc_type?: DocTypeOption;
      detail_level?: DetailLevelOption;
      quality?: VideoQualityOption;
      framing?: FramingModeOption;
      skip_pages?: string;
      auto_skip_boilerplate?: boolean;
      include_subtitles?: boolean;
      custom_brief?: string;
    } = {}
  ) =>
    request<PdfJobStatusOut>(`/api/pdf/projects/${projectId}/retry-failed`, {
      method: "POST",
      body: JSON.stringify({ ...payload, force_regenerate: false, retry_failed_only: true }),
    }),

  cancelPdfJob: (projectId: string) =>
    request<PdfJobStatusOut>(`/api/pdf/projects/${projectId}/cancel`, {
      method: "POST",
    }),

  getPdfProjectStatus: (projectId: string) =>
    request<PdfJobStatusOut>(`/api/pdf/projects/${projectId}/status`, { cache: "no-store" }),

  regeneratePdfPage: (
    projectId: string,
    pageNumber: number,
    payload: {
      instruction: string;
      voice_id?: string;
      expressivity?: number;
      speed?: number;
      detail_level?: DetailLevelOption;
    }
  ) =>
    request<PdfPageStatusOut>(`/api/pdf/projects/${projectId}/pages/${pageNumber}/regenerate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  toggleSkipPdfPage: (
    projectId: string,
    pageNumber: number,
    payload: { skipped: boolean; skip_reason?: string }
  ) =>
    request<PdfPageStatusOut>(`/api/pdf/projects/${projectId}/pages/${pageNumber}/skip`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  rebuildPdfVideo: (projectId: string) =>
    request<PdfJobStatusOut>(`/api/pdf/projects/${projectId}/video/rebuild`, {
      method: "POST",
    }),

  // Phase 5: Video Dubbing + Colab Worker
  listVideoProjects: () => request<VideoProjectSummaryOut[]>("/api/video/projects", { cache: "no-store" }),

  uploadVideoProject: async (file: File, title?: string): Promise<VideoProjectSummaryOut> => {
    const form = new FormData();
    form.append("file", file);
    if (title?.trim()) form.append("title", title.trim());
    const headers = await getDirectUploadHeaders();
    const res = await fetch(`${DIRECT_UPLOAD_BASE}/api/video/projects`, {
      method: "POST",
      credentials: "include",
      headers,
      body: form,
    });
    if (!res.ok) {
      let detail = `Upload failed (${res.status})`;
      try {
        const text = await res.text();
        if (text) detail = sanitizeHttpErrorText(res.status, text, "Upload failed");
      } catch {}
      throw new ApiError(res.status, detail);
    }
    return res.json();
  },

  getVideoProject: (projectId: string) =>
    request<VideoJobStatusOut>(`/api/video/projects/${projectId}`, { cache: "no-store" }),

  renameVideoProject: (projectId: string, title: string) =>
    request<{ id: string; title: string }>(`/api/video/projects/${projectId}`, {
      method: "PATCH",
      body: JSON.stringify({ title }),
    }),

  deleteVideoProject: (projectId: string) =>
    request<{ deleted: boolean }>(`/api/video/projects/${projectId}`, { method: "DELETE" }),

  generateDubbedVideo: (
    projectId: string,
    payload: {
      target_language: TargetLanguageOption;
      tts_engine: DubTtsEngineOption;
      bg_volume: number;
      tone_brief?: string;
      include_subtitles?: boolean;
      clip_start_sec?: number;
      clip_end_sec?: number;
      fast_separation?: boolean;
      force_regenerate?: boolean;
    }
  ) =>
    request<VideoJobStatusOut>(`/api/video/projects/${projectId}/generate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  cancelVideoJob: (projectId: string) =>
    request<VideoJobStatusOut>(`/api/video/projects/${projectId}/cancel`, {
      method: "POST",
    }),

  getVideoStatus: (projectId: string) =>
    request<VideoJobStatusOut>(`/api/video/projects/${projectId}/status`, { cache: "no-store" }),

  regenerateVideoSegment: (
    projectId: string,
    segId: string,
    payload: { instruction: string; voice_id?: string; tts_engine?: DubTtsEngineOption }
  ) =>
    request<VideoSegmentOut>(`/api/video/projects/${projectId}/segments/${segId}/regenerate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  rebuildDubbedVideo: (projectId: string) =>
    request<VideoJobStatusOut>(`/api/video/projects/${projectId}/video/rebuild`, { method: "POST" }),

  getDubbedVideoUrl: (projectId: string, version?: number, download?: boolean) => {
    const qs = new URLSearchParams();
    if (version !== undefined) qs.set("v", String(version));
    if (download) qs.set("download", "1");
    const q = qs.toString();
    return `/api/video/projects/${projectId}/video${q ? `?${q}` : ""}`;
  },

  getSourceVideoUrl: (projectId: string) => `/api/video/projects/${projectId}/source`,

  getVideoPosterUrl: (projectId: string) => `/api/video/projects/${projectId}/poster`,

  transcribeVideoNova3: (projectId: string, diarize = true, language = "multi") =>
    request<Nova3TranscriptOut>(
      `/api/video/projects/${projectId}/transcribe?diarize=${diarize ? "true" : "false"}&language=${encodeURIComponent(language)}`,
      { method: "POST" }
    ),

  getVideoTranscriptDownloadUrl: (projectId: string, fmt: "srt" | "vtt" | "txt") =>
    `/api/video/projects/${projectId}/transcript/download?fmt=${fmt}`,

  textToAudio: async (payload: {
    text: string;
    voice_id: string;
    speed?: number;
    expressivity?: number;
    engine?: "aura-2" | "flux";
    format?: "mp3" | "wav";
  }): Promise<Blob> => {
    const res = await fetch("/api/audio/tts", {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      let detail = `Audio generation failed (${res.status})`;
      try {
        const text = await res.text();
        if (text) detail = sanitizeHttpErrorText(res.status, text, "Audio generation failed");
      } catch {}
      throw new ApiError(res.status, detail);
    }
    return res.blob();
  },

  audioToText: async (file: File, diarize = true, language = "multi"): Promise<Nova3TranscriptOut> => {
    const form = new FormData();
    form.append("file", file);
    form.append("diarize", diarize ? "true" : "false");
    form.append("language", language);
    const headers = await getDirectUploadHeaders();
    const res = await fetch(`${DIRECT_UPLOAD_BASE}/api/audio/stt`, {
      method: "POST",
      credentials: "include",
      headers,
      body: form,
    });
    if (!res.ok) {
      let detail = `Transcription failed (${res.status})`;
      try {
        const text = await res.text();
        if (text) detail = sanitizeHttpErrorText(res.status, text, "Transcription failed");
      } catch {}
      throw new ApiError(res.status, detail);
    }
    return res.json();
  },
};

export type TargetLanguageOption = "EN" | "ZH" | "JA" | "ES" | "AR";
export type DubTtsEngineOption = "colab_indextts";

export interface Nova3UtteranceOut {
  index?: number;
  speaker?: string | number | null;
  start: number;
  end: number;
  text: string;
  language?: string | null;
}

export interface Nova3TranscriptOut {
  transcript: string;
  utterances: Nova3UtteranceOut[];
  srt: string;
  vtt: string;
  txt: string;
  timestamped_txt?: string;
}

export interface VideoProjectSummaryOut {
  id: string;
  title: string;
  status: string;
  description?: string | null;
  file_size_bytes?: number | null;
  target_language?: string;
  tts_engine?: string;
  duration_sec?: number | null;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  has_audio: boolean;
  video_ready: boolean;
  segment_count: number;
  queue_status?: string;
  queue_position?: number | null;
  progress_pct?: number;
  stage_label?: string | null;
  eta_seconds?: number | null;
  error?: string | null;
  created_at: string;
  completed_at?: string | null;
}

export interface VideoSegmentOut {
  id: string;
  index: number;
  speaker_label: string;
  voice_id?: string | null;
  start_sec: number;
  end_sec: number;
  source_text: string;
  adapted_text: string;
  detected_language?: string | null;
  has_audio: boolean;
}

export interface VideoJobStatusOut {
  project_id: string;
  state: "idle" | "running" | "completed" | "failed" | "cancelled";
  queue_status?: string;
  queue_position?: number | null;
  stage: string;
  percent: number;
  eta_seconds?: number | null;
  current_step: number;
  total_steps: number;
  target_language: TargetLanguageOption;
  tts_engine: DubTtsEngineOption;
  bg_volume: number;
  video_ready: boolean;
  video_stale: boolean;
  video_duration_sec?: number | null;
  speaker_map: Record<string, string>;
  warning?: string | null;
  error?: string | null;
  segments: VideoSegmentOut[];
}
