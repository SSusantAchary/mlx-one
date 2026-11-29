export interface StreamProgress { generated_tokens: number; phase: string; reasoning_tokens?: number; }
export type Role = 'system' | 'user' | 'assistant';
export type ComposerMode = 'chat' | 'image';
export type ImageStage = 'queued' | 'loading' | 'encoding' | 'denoising' | 'decoding';
export interface ImageProgress { stage: ImageStage; step?: number; total?: number; }
export interface ImageRequest {
  model: string;
  prompt: string;
  width: number;
  height: number;
  steps: number;
  seed?: number;
}
export interface ImageAttachment {
  b64_json: string;
  seed: number;
  width: number;
  height: number;
  elapsed_ms: number;
}
export interface Message {
  id: string;
  role: Role;
  content: string;
  reasoning_content?: string;
  metrics?: Partial<RuntimeInfo>;
  model?: string;
  model_info?: ModelInfo["mlx"];
  finish_reason?: string | null;
  progress?: StreamProgress;
  streaming?: boolean;
  imageRequest?: ImageRequest;
  imageProgress?: ImageProgress;
  image?: ImageAttachment;
  imageError?: string;
}
export interface ModelInfo { id: string; object: 'model'; owned_by: string; mlx: { architecture: string; parameters: number | null; quantization: Record<string, unknown> | null; context_length: number; revision: string | null; tasks?: string[]; modalities?: string[]; }; }
export interface ImageModelInfo {
  id: string;
  family: string;
  revision: string;
  quantization: Record<string, unknown> | null;
  default_steps: number;
  max_steps: number;
  max_side: number;
  size_multiple: number;
  max_pixels: number;
  max_prompt_chars: number;
}
export interface RuntimeInfo {
  backend: string;
  device: string;
  chip?: string | null;
  model?: ModelInfo['mlx'] | null;
  prompt_tokens?: number;
  generated_tokens?: number;
  reasoning_tokens?: number;
  tokens_per_second?: number;
  decode_tokens_per_second?: number;
  prompt_tokens_per_second?: number;
  prefill_ms?: number;
  decode_ms?: number;
  actual_prefill_tokens?: number;
  server_text_ttft_ms?: number;
  time_to_first_token_ms?: number;
  generation_latency_ms?: number;
  context_used?: number;
  memory_used_bytes?: number;
  memory_peak_bytes?: number;
  cache_bytes?: number;
  prompt_cache_hit?: boolean;
  reused_prompt_tokens?: number;
  drafted_tokens?: number;
  accepted_draft_tokens?: number;
  draft_acceptance_ratio?: number;
  scheduler?: { active_slots: number; parallel_slots: number; queue_depth: number; queue_capacity: number };
  server?: { cache_type_k?: string; cache_type_v?: string; max_batch_tokens?: number; prefill_chunk_size?: number };
  images?: ImageModelInfo[];
  transcription?: {
    enabled: boolean;
    accepted_formats: string[];
    max_bytes: number;
    language_detection: boolean;
    model_memory_bytes?: number | null;
  };
}
export interface Settings { temperature: number; top_p: number; max_tokens: number; api_key: string; reasoning: 'auto' | 'on' | 'off'; reasoning_budget: number; reasoning_effort?: 'low' | 'medium' | 'high'; }
export interface StreamResult { finishReason: string | null; metrics: Partial<RuntimeInfo>; }
