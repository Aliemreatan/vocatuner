export interface SystemStatus {
  os_name: string;
  runtime_env: "colab" | "kaggle" | "runpod" | "local";
  gpu_name: string | null;
  vram_total_mb: number | null;
  vram_free_mb: number | null;
  cpu_cores: number;
  ram_total_mb: number;
  disk_free_gb: number;
  tier: "cpu_only" | "t4_16gb" | "gpu_24gb" | "gpu_40gb_plus";
  has_ffmpeg: boolean;
  has_uv: boolean;
  has_espeak_ng: boolean;
  auth_enabled: boolean;
  gpu_queue: { busy: boolean; job_id: string | null; job_type: string | null };
}

export interface ModelItem {
  id: string;
  display_name: string;
  category: "modern_expressive" | "classic_lightweight" | "simulator" | "custom";
  license: string;
  commercial_ok: boolean;
  default_base_checkpoint: string;
  train_method: string;
  sample_rate: number;
  min_vram_gb: number;
  recommended_vram_gb: number;
  t4_compatible: boolean;
  windows_support: "native" | "native_fallback";
  supports_multi_speaker: boolean;
  supports_inline_tags: boolean;
  languages: string[];
  turkish_note?: string | null;
  emotion_controls_schema: Record<string, any>;
  description_tr: string;
  description_en: string;
  presets: Record<string, Record<string, any>>;
  is_custom: boolean;
  installed: boolean;
  hardware_status: "recommended" | "compatible" | "insufficient_vram";
}

export interface DatasetItem {
  id: string;
  name: string;
  language_mode: "monolingual" | "bilingual" | "multilingual";
  target_languages: string[];
  speaker_mode: "single" | "multi";
  default_speaker: string;
  consent_confirmed: boolean;
  created_at: string;
  clip_count: number;
  total_duration_sec: number;
}

export interface ClipItem {
  id: string;
  dataset_id: string;
  audio_path: string;
  duration_sec: number;
  sample_rate: number;
  text: string;
  language: string;
  emotion: string;
  speaker: string;
  enabled: boolean;
  quality_flags: string[];
}

export interface Diagnostics {
  total_clips: number;
  enabled_clips: number;
  total_duration_sec: number;
  flagged_clips: number;
  languages: Record<string, { count: number; duration_sec: number; minutes: number; share: number; warning: boolean }>;
  speakers: Record<string, { count: number; duration_sec: number; minutes: number }>;
}

export interface HFPreset {
  repo_id: string;
  title: string;
  languages: string[];
  style: string;
  speaker_mode: string;
  default_max_clips: number;
}

export interface CheckpointItem {
  id: string;
  job_id: string;
  model_id: string;
  name: string;
  path: string;
  step: number;
  languages: string[];
  speakers: string[];
  license: string;
  created_at: string;
}

export interface PromptItem {
  id: string;
  emotion: string;
  language: string;
  text: string;
}

export interface JobEvent {
  type: "status" | "metric" | "checkpoint" | "log" | "error";
  stage?: string;
  message?: string;
  step?: number;
  total_steps?: number;
  epoch?: number;
  loss?: number;
  lr?: number;
  vram_mb?: number;
  eta_sec?: number;
  level?: string;
  code?: string;
  hint?: string;
  path?: string;
}
