import type {
  CheckpointItem,
  ClipItem,
  DatasetItem,
  Diagnostics,
  HFPreset,
  JobEvent,
  ModelItem,
  PromptItem,
  SystemStatus,
} from "../types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, { credentials: "same-origin", ...init });
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      message = typeof body.detail === "string" ? body.detail : body.detail?.message || JSON.stringify(body.detail);
    } catch {
      // keep status text
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export const api = {
  status: () => req<SystemStatus>("/api/v1/system/status"),
  models: () => req<{ models: ModelItem[]; hardware_tier: string; os_name: string }>("/api/v1/models"),
  installModel: (modelId: string) =>
    req<{ job_id: string; status: string }>(`/api/v1/models/${modelId}/install`, { method: "POST" }),
  createCustomModel: (payload: Record<string, any>) =>
    req<{ model: Record<string, any> }>("/api/v1/models/custom", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteCustomModel: (modelId: string) =>
    req<{ deleted: boolean }>(`/api/v1/models/custom/${modelId}`, { method: "DELETE" }),
  prompts: () => req<Record<string, PromptItem[]>>("/api/v1/prompts"),
  hfPresets: () => req<{ presets: HFPreset[] }>("/api/v1/datasets/hf/presets"),
  hfInspect: (payload: Record<string, any>) =>
    req<Record<string, any>>("/api/v1/datasets/hf/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  datasets: () => req<{ datasets: DatasetItem[] }>("/api/v1/datasets"),
  createDataset: (payload: Record<string, any>) =>
    req<DatasetItem>("/api/v1/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  uploadFiles: (datasetId: string, files: FileList | File[]) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    return req<{ saved_raw: string[]; imported_clips: number }>(`/api/v1/datasets/${datasetId}/upload`, {
      method: "POST",
      body: fd,
    });
  },
  recordClip: (datasetId: string, blob: Blob, meta: { text: string; language: string; emotion: string; speaker: string }) => {
    const fd = new FormData();
    fd.append("file", blob, "mic.webm");
    fd.append("text", meta.text);
    fd.append("language", meta.language);
    fd.append("emotion", meta.emotion);
    fd.append("speaker", meta.speaker);
    return req<ClipItem>(`/api/v1/datasets/${datasetId}/record-clip`, { method: "POST", body: fd });
  },
  importHF: (datasetId: string, payload: Record<string, any>) =>
    req<{ job_id: string }>(`/api/v1/datasets/${datasetId}/import-hf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  importURL: (datasetId: string, payload: Record<string, any>) =>
    req<{ job_id: string }>(`/api/v1/datasets/${datasetId}/import-url`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  preprocess: (datasetId: string, skipWhisper: boolean) =>
    req<{ job_id: string }>(`/api/v1/datasets/${datasetId}/preprocess`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skip_whisper: skipWhisper }),
    }),
  clips: (datasetId: string) =>
    req<{ clips: ClipItem[]; diagnostics: Diagnostics }>(`/api/v1/datasets/${datasetId}/clips`),
  patchClip: (datasetId: string, clipId: string, patch: Record<string, any>) =>
    req<ClipItem>(`/api/v1/datasets/${datasetId}/clips/${clipId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
  startTrain: (payload: Record<string, any>) =>
    req<{ job_id: string; status: string; clip_count: number }>("/api/v1/jobs/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getJob: (jobId: string) => req<{ id: string; status: string; error_message?: string }>(`/api/v1/jobs/${jobId}`),
  cancelJob: (jobId: string) => req<Record<string, any>>(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  checkpoints: () => req<{ checkpoints: CheckpointItem[] }>("/api/v1/checkpoints"),
  importCheckpoint: (file: File, modelId: string, name: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("model_id", modelId);
    fd.append("name", name);
    return req<CheckpointItem>("/api/v1/checkpoints/import", { method: "POST", body: fd });
  },
  pushHF: (checkpointId: string, payload: { repo_id: string; hf_token: string; private: boolean }) =>
    req<{ repo_url: string; private: boolean }>(`/api/v1/checkpoints/${checkpointId}/push-hf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  synthesize: (payload: Record<string, any>) =>
    req<{ sample_id: string; audio_url: string; latency_ms: number }>("/api/v1/inference/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  subscribeJob: (jobId: string, onEvent: (ev: JobEvent) => void, onDone: () => void) => {
    const es = new EventSource(`/api/v1/jobs/${jobId}/events`);
    let errorCount = 0;
    const handle = (raw: MessageEvent) => {
      try {
        errorCount = 0;
        const ev = JSON.parse(raw.data) as JobEvent;
        onEvent(ev);
        if ((ev.type === "status" && (ev.stage === "done" || ev.stage === "cancelled")) || ev.type === "error") {
          es.close();
          onDone();
        }
      } catch {
        // ignore non-json heartbeat
      }
    };
    ["status", "metric", "checkpoint", "log", "error"].forEach((evName) => es.addEventListener(evName, handle));
    es.onerror = () => {
      errorCount += 1;
      api.getJob(jobId).then((job) => {
        if (["completed", "failed", "cancelled"].includes(job.status) || errorCount >= 5) {
          es.close();
          onDone();
        }
      }).catch(() => {
        if (errorCount >= 5) {
          es.close();
          onDone();
        }
      });
    };
    return () => es.close();
  },
};
