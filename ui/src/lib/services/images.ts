import type { ImageAttachment, ImageProgress } from '$lib/types/api';

export interface ImageOptions {
  width: number;
  height: number;
  steps?: number;
  seed?: number;
  apiKey?: string;
}

export async function streamImage(
  model: string,
  prompt: string,
  options: ImageOptions,
  signal: AbortSignal,
  onProgress: (progress: ImageProgress) => void
): Promise<ImageAttachment> {
  const response = await fetch('/v1/images/generations', {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      ...(options.apiKey ? { authorization: `Bearer ${options.apiKey}` } : {})
    },
    signal,
    body: JSON.stringify({
      model,
      prompt,
      size: `${options.width}x${options.height}`,
      ...(options.steps ? { steps: options.steps } : {}),
      ...(options.seed !== undefined ? { seed: options.seed } : {}),
      stream: true
    })
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(payload?.error?.message ?? `Image generation failed (${response.status})`);
  }
  if (!response.body) throw new Error('Streaming response has no body');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let result: ImageAttachment | null = null;
  while (true) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
    const records = buffer.split('\n\n');
    buffer = records.pop() ?? '';
    for (const record of records) {
      const lines = record.split('\n');
      const event = lines.find((line) => line.startsWith('event: '))?.slice(7);
      const data = lines.find((line) => line.startsWith('data: '))?.slice(6);
      if (!data || data === '[DONE]') continue;
      const payload = JSON.parse(data);
      if (event === 'progress') {
        onProgress(payload as ImageProgress);
      } else if (event === 'error' || payload.error?.message) {
        throw new Error(payload.error?.message ?? 'Image generation failed');
      } else if (event === 'result') {
        const encoded = payload.data?.[0]?.b64_json;
        if (typeof encoded !== 'string' || !encoded || !Number.isSafeInteger(payload.seed)
          || payload.width !== options.width || payload.height !== options.height
          || !Number.isFinite(payload.elapsed_ms) || payload.elapsed_ms < 0) {
          throw new Error('Image stream returned an invalid result');
        }
        result = {
          b64_json: encoded,
          seed: payload.seed,
          width: payload.width,
          height: payload.height,
          elapsed_ms: payload.elapsed_ms
        };
      }
    }
    if (done) break;
  }
  if (!result) throw new Error('Image stream ended without a result');
  return result;
}
