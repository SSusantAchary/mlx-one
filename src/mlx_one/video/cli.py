"""Click commands for native video generation."""

from __future__ import annotations

import json
from pathlib import Path

import click

from .engine import VideoGenerator


@click.group("video")
def video_group() -> None:
    """Run native text-to-video models."""


@video_group.command("generate")
@click.option("--model", required=True, help="Pinned native video model ID.")
@click.option(
    "--checkpoint",
    type=click.Path(exists=True, file_okay=False),
    help="Local checkpoint directory.",
)
@click.option("--offline", is_flag=True, help="Use the local Hugging Face cache.")
@click.option("--prompt", required=True)
@click.option(
    "--image",
    type=click.Path(exists=True, dir_okay=False),
    help="Input image for image-to-video conditioning.",
)
@click.option("--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--width", type=int)
@click.option("--height", type=int)
@click.option("--frames", type=int)
@click.option("--steps", type=int)
@click.option("--fps", type=int)
@click.option("--seed", type=int)
@click.option(
    "--fast",
    is_flag=True,
    help="Generate fewer frames and RIFE-interpolate to the requested count.",
)
@click.option(
    "--fast-factor",
    type=int,
    default=2,
    show_default=True,
    help="Fast-mode interpolation factor (2 = generate half the frames).",
)
def generate_video(
    model: str,
    checkpoint: str | None,
    offline: bool,
    prompt: str,
    image: str | None,
    output: Path,
    width: int | None,
    height: int | None,
    frames: int | None,
    steps: int | None,
    fps: int | None,
    seed: int | None,
    fast: bool,
    fast_factor: int,
) -> None:
    """Generate one MP4 clip, then print its execution metadata."""
    try:
        generator = VideoGenerator.from_pretrained(
            model, checkpoint=checkpoint, offline=offline
        )
        result = generator.generate(
            prompt,
            output=output,
            width=width,
            height=height,
            frames=frames,
            steps=steps,
            fps=fps,
            seed=seed,
            image=image,
            fast=fast,
            fast_factor=fast_factor,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result.metadata, indent=2))
