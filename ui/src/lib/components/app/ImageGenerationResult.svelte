<script lang="ts">
  import { Download } from '@lucide/svelte';
  import type { ImageAttachment, ImageProgress, ImageRequest } from '$lib/types/api';

  let { request, progress, image, error } = $props<{
    request: ImageRequest;
    progress?: ImageProgress;
    image?: ImageAttachment;
    error?: string;
  }>();
  const labels: Record<string, string> = {
    queued: 'Waiting for the device',
    loading: 'Loading model',
    encoding: 'Encoding prompt',
    denoising: 'Denoising image',
    decoding: 'Decoding image'
  };
  const stageLabel = $derived(progress ? labels[progress.stage] ?? 'Generating image' : '');
  const percent = $derived(progress?.stage === 'denoising' && progress.total && progress.step != null
    ? Math.min(100, Math.max(0, Math.round(progress.step / progress.total * 100))) : undefined);
  const url = $derived(image ? `data:image/png;base64,${image.b64_json}` : '');
</script>

<div class="image-turn">
  {#if progress}
    <div class="progress-card" role="status" aria-label="Image generation progress">
      <div class="stage"><strong>{stageLabel}</strong>{#if percent != null}<span>{percent}%</span>{/if}</div>
      <progress value={percent} max="100" aria-label="Denoising progress"></progress>
      {#if percent != null}<small>Step {progress.step} of {progress.total}</small>{/if}
    </div>
  {/if}
  {#if image}
    <figure>
      <img src={url} alt={request.prompt} width={image.width} height={image.height} />
      <figcaption>
        <span>{image.width} × {image.height} · seed {image.seed} · {(image.elapsed_ms / 1000).toFixed(1)} s</span>
        <a href={url} download={`mlx-one-${image.seed}.png`}><Download size={15} /> Download PNG</a>
      </figcaption>
    </figure>
  {/if}
  {#if error}<p class="notice" role="status">{error}</p>{/if}
</div>

<style>
  .image-turn{display:grid;gap:.6rem;max-width:35rem}
  .progress-card,.notice{margin:.35rem 0;padding:1rem;border:1px solid var(--line);border-radius:1rem;background:var(--panel)}
  .stage,figcaption{display:flex;align-items:center;justify-content:space-between;gap:.75rem;flex-wrap:wrap}
  .stage strong{font-size:.88rem;font-weight:600}
  .stage span{font-variant-numeric:tabular-nums;font-size:.82rem}
  progress{display:block;width:100%;height:.45rem;margin:.7rem 0 .35rem;accent-color:var(--accent)}
  small,figcaption,.notice{font-size:.78rem;color:var(--muted)}
  figure{margin:0;min-width:0}
  img{display:block;width:min(100%,32rem);height:auto;border:1px solid var(--line);border-radius:1rem}
  figcaption{margin:.6rem 0}
  a{display:inline-flex;align-items:center;gap:.25rem;color:var(--ink);text-decoration:underline;text-underline-offset:.2em}
</style>
