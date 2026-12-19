export interface AudioMetrics {
  duration_sec: number;
  sample_rate: number;
  channels: number;
  rms_dbfs: number;
  peak_dbfs: number;
  snr_db: number;
  clipped_samples: number;
}

export interface SpeakerProfile {
  id: string;
  owner_id: string;
  name: string;
  language: string;
  transcript: string;
  engine_name: string;
  model_version: string;
  profile_version: number;
  audio_metrics: AudioMetrics;
  consent: {
    granted: boolean;
    recorded_at: string;
    note?: string | null;
  };
  reference_audio_url: string;
  created_at: string;
}

export interface SynthesisJob {
  id: string;
  speaker_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  total_chunks: number;
  completed_chunks: number;
  progress: number;
  error_message?: string | null;
  generation_id?: string | null;
  status_url: string;
  events_url: string;
  audio_url?: string | null;
  created_at: string;
}

export interface GenerationRecord {
  id: string;
  job_id: string;
  speaker_id: string;
  version: number;
  input_text: string;
  normalized_text: string;
  chunks_count: number;
  seed?: number | null;
  temperature: number;
  speed: number;
  style_prompt?: string | null;
  engine_name: string;
  model_version: string;
  rtf: number;
  duration_sec: number;
  sample_rate: number;
  watermarked: boolean;
  output_format: "wav" | "mp3";
  audio_url: string;
  wer_score?: number | null;
  created_at: string;
}

export interface HealthInfo {
  status: string;
  tts_engine: string;
  tts_model_version: string;
  tts_loaded: boolean;
  asr_engine: string;
  queue_size: number;
  worker_busy: boolean;
  hardware: Record<string, unknown>;
  engine_notice?: string | null;
}

export interface JobEventPayload {
  job_id: string;
  speaker_id: string;
  status: SynthesisJob["status"];
  completed_chunks: number;
  total_chunks: number;
  progress: number;
  generation_id?: string | null;
  error_message?: string | null;
}

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: string };
      if (data.detail) message = data.detail;
    } catch {
      // ignore non-json body
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch("/v1/health");
  return parseJson<HealthInfo>(res);
}

export async function unloadEngine(): Promise<void> {
  const res = await fetch("/v1/engine/unload", { method: "POST" });
  if (!res.ok) throw new Error("Failed to unload TTS engine");
}

export async function listSpeakers(): Promise<SpeakerProfile[]> {
  const res = await fetch("/v1/speakers");
  return parseJson<SpeakerProfile[]>(res);
}

export async function enrollSpeaker(params: {
  file: Blob;
  filename: string;
  name: string;
  consentGranted: boolean;
  language: string;
  referenceText?: string;
  consentNote?: string;
}): Promise<SpeakerProfile> {
  const form = new FormData();
  form.append("audio", params.file, params.filename);
  form.append("name", params.name);
  form.append("consent_granted", String(params.consentGranted));
  form.append("language", params.language);
  if (params.referenceText?.trim()) {
    form.append("reference_text", params.referenceText.trim());
  }
  if (params.consentNote?.trim()) {
    form.append("consent_note", params.consentNote.trim());
  }

  const res = await fetch("/v1/speakers", {
    method: "POST",
    body: form,
  });
  return parseJson<SpeakerProfile>(res);
}

export async function deleteSpeaker(speakerId: string): Promise<void> {
  const res = await fetch(`/v1/speakers/${speakerId}`, { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete speaker");
}

export async function listGenerations(speakerId: string): Promise<GenerationRecord[]> {
  const res = await fetch(`/v1/speakers/${speakerId}/generations`);
  return parseJson<GenerationRecord[]>(res);
}

export async function enqueueSynthesis(
  speakerId: string,
  payload: {
    text: string;
    output_format: "wav" | "mp3";
    speed: number;
    temperature: number;
    crossfade_ms: number;
    style_prompt?: string;
    seed?: number;
  }
): Promise<SynthesisJob> {
  const res = await fetch(`/v1/speakers/${speakerId}/synthesize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJson<SynthesisJob>(res);
}

export function subscribeJobEvents(
  jobId: string,
  onEvent: (ev: JobEventPayload) => void,
  onError: (msg: string) => void
): () => void {
  const source = new EventSource(`/v1/jobs/${jobId}/events`);
  source.addEventListener("status", (raw) => {
    try {
      const parsed = JSON.parse((raw as MessageEvent<string>).data) as JobEventPayload;
      onEvent(parsed);
      if (
        parsed.status === "completed" ||
        parsed.status === "failed" ||
        parsed.status === "cancelled"
      ) {
        source.close();
      }
    } catch (err) {
      onError(err instanceof Error ? err.message : "Invalid SSE event payload");
    }
  });
  source.onerror = () => {
    source.close();
  };
  return () => source.close();
}
