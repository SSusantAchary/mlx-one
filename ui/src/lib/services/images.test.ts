import { describe, expect, it, vi } from 'vitest';
import { streamImage } from './images';

describe('streamImage', () => {
  it('parses progress events before the result', async () => {
    const body = [
      'event: progress\ndata: {"stage":"queued"}\n\n',
      'event: progress\ndata: {"stage":"denoising","step":1,"total":2}\n\n',
      'event: result\ndata: {"created":1,"data":[{"b64_json":"cG5n"}],"seed":42,"width":64,"height":64,"elapsed_ms":1250}\n\n',
      'data: [DONE]\n\n'
    ].join('');
    vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { status: 200 })));
    const progress: string[] = [];
    const result = await streamImage(
      'model', 'flower', { width: 64, height: 64 }, new AbortController().signal,
      (event) => progress.push(event.stage)
    );
    expect(progress).toEqual(['queued', 'denoising']);
    expect(result).toMatchObject({
      b64_json: 'cG5n', seed: 42, width: 64, height: 64, elapsed_ms: 1250
    });
  });

  it('surfaces error events and HTTP failures', async () => {
    const body = 'event: error\ndata: {"error":{"message":"queue full","code":429}}\n\ndata: [DONE]\n\n';
    vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { status: 200 })));
    await expect(streamImage(
      'model', 'flower', { width: 64, height: 64 }, new AbortController().signal, () => undefined
    )).rejects.toThrow('queue full');

    vi.stubGlobal('fetch', vi.fn(async () => new Response(
      JSON.stringify({ error: { message: 'unknown image model' } }), { status: 404 }
    )));
    await expect(streamImage(
      'model', 'flower', { width: 64, height: 64 }, new AbortController().signal, () => undefined
    )).rejects.toThrow('unknown image model');
  });
});
