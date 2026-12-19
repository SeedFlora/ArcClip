export type Mode = "segment" | "context" | "context_glossary";
export type View =
  | "dashboard"
  | "library"
  | "stories"
  | "activity"
  | "settings";
export interface Artifact {
  name: string;
  url: string;
}
export interface ExportSet {
  mode: Mode;
  reviewed: boolean;
  video_url: string;
  files: Artifact[];
  formats: VideoFormat[];
  stale?: boolean;
  stale_warnings?: string[];
}
export type FormatId = "landscape" | "shorts";
export interface VideoFormat {
  id: FormatId;
  label: string;
  filename: string;
  video_url: string;
  width: number;
  height: number;
  aspect_ratio: string;
  frame_rate: number | null;
  subtitle_font_size: number;
  stale: boolean;
  needs_review: boolean;
}
export interface Clip {
  id: string;
  title: string;
  caption: string;
  essence: string;
  start_s: number;
  end_s: number;
  duration_s: number;
  category: string;
  rubric_score: number;
  rubric_score_evaluated: boolean;
  selection_reason: string;
  selection_mode: string;
  needs_review: boolean;
  review_note: string;
  review_flags: string[];
  evidence_segment_ids: string[];
  segment_ids: string[];
  editorial_generated: boolean;
  editorial_reviewed: boolean;
  thumbnail_url: string;
  exports: ExportSet[];
  preview_url: string | null;
  setup_segment_id?: string;
  payoff_segment_id?: string;
  completeness_note?: string;
  start_segment_id?: string;
  end_segment_id?: string;
  stale_warnings?: string[];
  editorial_review_origin?: string;
}
export interface Story extends Clip {
  project_id: string;
  project_title: string;
  creator: string;
}
export interface Project {
  id: string;
  title: string;
  creator: string;
  creator_display_name: string;
  duration_s: number;
  width: number;
  height: number;
  source_available: boolean;
  source_path: string;
  source_sha256: string;
  synthetic: boolean;
  thumbnail_url: string;
  source_url: string;
  original_source_url?: string | null;
  audio_track?: number;
  status: string;
  clip_count: number;
  story_count: number;
  ready_clip_count: number;
  review_clip_count: number;
  analyzed_duration_s: number;
  story_selection_status: "curated" | "partial" | "running" | "failed" | "completed" | "no_story" | "not_run";
  llm_model: string;
  model_fallback: {requested_model?: string; actual_model?: string; needs_review?: boolean} | null;
  sample: { start_s: number; end_s: number } | null;
  updated_at: string;
  clips: Clip[];
}
export interface Segment {
  segment_id: string;
  start_s: number;
  end_s: number;
  text_ja: string;
  review_flags: string[];
}
export interface Stage {
  stage?: string;
  name?: string;
  status: string;
  elapsed_s?: number;
  [key: string]: unknown;
}
export interface ProjectDetail extends Project {
  summary_scope_kind?: "selected_conversation_windows" | null;
  export_settings: {
    subtitle_font_size: number;
    shorts_font_size: number;
    render_formats: FormatId[];
    youtube_enabled: boolean;
    locked: boolean;
  };
  transcript: Segment[];
  summary: {
    title_en: string;
    points: { text_en: string; evidence_segment_ids: string[] }[];
  } | null;
  translation_modes: { mode: Mode; count: number }[];
  translations: Partial<Record<Mode, Record<string, string>>>;
  stages: Stage[];
  runtime: Record<string, unknown>[];
  downloads?: Artifact[];
  glossary_path?: string | null;
  saved_glossary_available?: boolean;
}
export interface Job {
  id: string;
  action: string;
  status: string;
  project_id: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  message: string;
  error: string | null;
  stages: Stage[];
  result: unknown;
  log_tail: string[] | string;
}
export interface Stats {
  analysis_count: number;
  video_count: number;
  clip_count: number;
  story_count: number;
  analyzed_video_count: number;
  ready_clip_count: number;
  ready_video_variant_count: number;
  review_clip_count: number;
  source_duration_s: number;
  analyzed_duration_s: number;
}
export interface Dashboard {
  stats: Stats;
  projects: Project[];
  stories: Story[];
  jobs: Job[];
}
export interface SystemInfo {
  application: string;
  version: string;
  profiles: (string | { name?: string; id?: string })[];
  models: { asr: string; llm: string };
  ffmpeg_available: boolean;
  ollama: {
    available: boolean;
    models: unknown[];
    loaded_models: unknown[];
    error: string | null;
  };
  storage: { outputs_path: string; project_count: number };
  constraints: { max_top_k: number; min_clip_s: number; max_clip_s: number };
  local_only: boolean;
}
