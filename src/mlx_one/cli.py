"""Command line interface for mlx-one."""

import hashlib
import json
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

import click

from mlx_one import __version__
from mlx_one.audio import ASRDecodeOptions, QwenASROptions, WhisperDecodeOptions, transcribe
from mlx_one.audio.cli import audio_group
from mlx_one.audio.evaluation import (
    ASR_PROFILES,
    ASREvaluationError,
    evaluate_asr,
    load_asr_records,
)
from mlx_one.benchmark import BenchmarkError, benchmark_inference, load_prompts
from mlx_one.calibration import CalibrationError, run_calibration
from mlx_one.cli_chat import chat_command
from mlx_one.cli_upgrade import upgrade_command
from mlx_one.comparison import ComparisonError, compare_results, load_gates, load_result
from mlx_one.datasets import DatasetError, dataset_spec_from_path, load_records, preview_dataset
from mlx_one.diagnostics import collect_doctor_report, doctor_report_json, format_doctor_report
from mlx_one.evaluation import (
    TEXT_EXACT_MATCH_PROFILE,
    TEXT_PROFILES,
    EvaluationError,
    evaluate_text,
    load_evaluation_records,
)
from mlx_one.evidence import EvidenceError, publish_run_evidence
from mlx_one.generation import GenerationError, generate_predictions
from mlx_one.hardware import (
    HardwareProfileError,
    detect_hardware,
    format_hardware_profile,
    list_hardware_profiles,
    load_hardware_profile,
)
from mlx_one.inspection import (
    InspectionError,
    format_inspection_result,
    inspect_model,
    write_inspection_result,
)
from mlx_one.monitor import monitor_command
from mlx_one.ocr.cli import ocr_command
from mlx_one.planning import (
    PlanningError,
    format_plan_result,
    plan_inference,
    plan_training,
    write_plan_result,
)
from mlx_one.registry import CapabilityRegistry, RegistryError
from mlx_one.retrieval import embed as embed_texts
from mlx_one.retrieval import rerank as rerank_documents
from mlx_one.run_store import RunStore
from mlx_one.schemas import (
    CapabilitySpec,
    CapabilityStatus,
    Modality,
    ModelSpec,
    Operation,
    Precision,
    RunResult,
    RunSpec,
    TrainingMethod,
)
from mlx_one.text import (
    TextGenerationOptions,
)
from mlx_one.text import (
    generate as generate_text,
)
from mlx_one.text import (
    stream_generate as stream_text,
)
from mlx_one.training import SFTTrainer, TrainingError, export_adapter, load_train_config
from mlx_one.workflow import WorkflowError, run_text_workflow


def _positive_int_or_auto(
    _: click.Context, parameter: click.Parameter, value: str
) -> int | None:
    if value == "auto":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise click.BadParameter("must be 'auto' or a positive integer", param=parameter) from exc
    if parsed < 1:
        raise click.BadParameter("must be 'auto' or a positive integer", param=parameter)
    return parsed


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="mlx-one")
def main() -> None:
    """Train anywhere. Prove it on Apple Silicon."""


main.add_command(chat_command)
main.add_command(monitor_command)
main.add_command(upgrade_command)


from mlx_one.segmentation.cli import segment_command, track_command

main.add_command(segment_command)
main.add_command(track_command)


@main.command(
    "vad", help="Detect speech in a local mono 16-kHz PCM16 WAV with pinned native Silero."
)
@click.argument("model", type=click.Path(exists=True, file_okay=False))
@click.argument("audio", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--threshold", type=click.FloatRange(min=0, max=1, min_open=True, max_open=True), default=0.5
)
@click.option("--json-output", is_flag=True)
def vad_command(model, audio, threshold, json_output):
    from mlx_one.audio.vad import VADEngine

    try:
        with VADEngine(model) as vad:
            result = vad.detect(audio, threshold=threshold)
        click.echo(result.to_json() if json_output else str(result.segments))
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("vlm", help="Generate text from local static images using native MLX.")
@click.option("--model", required=True, help="Checkpoint directory or Hugging Face ID.")
@click.option("--image", multiple=True, type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--prompt", required=True)
@click.option("--max-tokens", default=128, type=click.IntRange(min=1), show_default=True)
@click.option("--temperature", default=0.0, type=click.FloatRange(min=0))
@click.option("--revision")
@click.option("--offline", is_flag=True)
@click.option("--stream", is_flag=True)
@click.option("--json-output", is_flag=True)
def vlm_command(
    model, image, prompt, max_tokens, temperature, revision, offline, stream, json_output
):
    from mlx_one.vision import VisionLanguageEngine

    if stream and json_output:
        raise click.UsageError("--stream and --json-output cannot be combined")
    options = TextGenerationOptions(max_tokens=max_tokens, temperature=temperature)
    messages = [
        {
            "role": "user",
            "content": [
                *({"type": "image", "image": path} for path in image),
                {"type": "text", "text": prompt},
            ],
        }
    ]
    try:
        with VisionLanguageEngine(model, revision=revision, offline=offline) as engine:
            if stream:
                iterator = engine.stream(messages=messages, options=options)
                try:
                    for chunk in iterator:
                        click.echo(chunk.text, nl=False)
                    click.echo()
                finally:
                    iterator.close()
            else:
                result = engine.generate(messages=messages, options=options)
                click.echo(result.to_json() if json_output else result.text)
    except (ValueError, RuntimeError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("dspark", help="Run greedy LFM3 with an optional DSpark sidecar.")
@click.argument("model")
@click.argument("prompt")
@click.option("--image", multiple=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--drafter", type=click.Path(exists=True, file_okay=False), help="DSpark directory.")
@click.option("--plain", is_flag=True, help="Use the target alone for comparison.")
@click.option("--draft-tokens", type=click.IntRange(1, 8), default=4, show_default=True)
@click.option("--max-tokens", type=click.IntRange(min=1), default=128, show_default=True)
@click.option("--revision")
@click.option("--offline", is_flag=True)
@click.option("--json-output", is_flag=True)
def dspark_command(model, prompt, image, drafter, plain, draft_tokens, max_tokens,
                   revision, offline, json_output):
    """Generate a text completion or a static-image chat response."""
    if plain and drafter:
        raise click.UsageError("choose either --plain or --drafter")
    try:
        from mlx_one.models.language.lfm3.dspark import generate_dspark, load_dspark

        if image:
            from mlx_one.vision.loading import load_vlm_model
            from mlx_one.vision.messages import prepare_messages

            bundle = load_vlm_model(model, revision=revision, offline=offline)
            parts = [{"type": "image", "image": path} for path in image]
            parts.append({"type": "text", "text": prompt})
            prompt, image = prepare_messages(bundle, [{"role": "user", "content": parts}])
        else:
            from mlx_one.text.loading import load_text_model

            bundle = load_text_model(model, revision=revision, offline=offline)
        if bundle.architecture not in {"lfm3", "lfm3_vl"}:
            raise ValueError("this command requires an LFM3 target")
        draft = None if plain else load_dspark(bundle, drafter, offline=offline)
        result = generate_dspark(bundle, prompt, draft, images=image, max_tokens=max_tokens,
                                 draft_tokens=draft_tokens)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(asdict(result)) if json_output else result.text)


@main.command(help="Check host and MLX backend readiness.")
@click.option("--json-output", "as_json", is_flag=True, help="Print the report as JSON.")
def doctor(as_json: bool) -> None:
    """Report host, Metal, and optional-backend availability."""
    report = collect_doctor_report()
    click.echo(doctor_report_json(report) if as_json else format_doctor_report(report))


@main.command("inspect", help="Inspect model metadata without loading model weights.")
@click.argument("model")
@click.option("--revision", help="Hugging Face branch, tag, or commit to inspect.")
@click.option("--offline", is_flag=True, help="Use only local files or an existing Hub cache.")
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=str),
    help="Hugging Face cache directory.",
)
@click.option("--json-output", "as_json", is_flag=True, help="Print the result as JSON.")
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=str),
    help="Atomically write the JSON result to this file.",
)
def inspect_command(
    model: str,
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    as_json: bool,
    output: str | None,
) -> None:
    """Inspect a Hugging Face repository or local model directory."""
    try:
        result = inspect_model(
            model,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
        )
        saved = write_inspection_result(result, output) if output else None
    except InspectionError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(result.to_json() if as_json else format_inspection_result(result))
    if saved is not None and not as_json:
        click.echo(f"Saved JSON: {saved}")


@main.group(help="List, inspect, or detect hardware profiles.")
def hardware() -> None:
    """Work with privacy-safe hardware profiles."""


@hardware.command("list", help="List bundled hardware profile identifiers.")
def hardware_list() -> None:
    for profile_id in list_hardware_profiles():
        click.echo(profile_id)


@hardware.command("show", help="Show a built-in or custom hardware profile.")
@click.argument("profile")
@click.option("--json-output", "as_json", is_flag=True, help="Print the profile as JSON.")
def hardware_show(profile: str, as_json: bool) -> None:
    try:
        result = load_hardware_profile(profile)
    except HardwareProfileError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json() if as_json else format_hardware_profile(result))


@hardware.command("detect", help="Detect the current host without stable machine identifiers.")
@click.option("--json-output", "as_json", is_flag=True, help="Print the profile as JSON.")
def hardware_detect(as_json: bool) -> None:
    result = detect_hardware()
    click.echo(result.to_json() if as_json else format_hardware_profile(result))


@main.command("transcribe", help="Transcribe audio with a native audio model.")
@click.argument("model")
@click.argument("audio", type=click.Path(exists=True, dir_okay=False, path_type=str))
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local files or cached Hub assets.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
@click.option("--language", help="Whisper language code or Qwen language name (e.g. English).")
@click.option("--task", type=click.Choice(["transcribe", "translate"]), default="transcribe")
@click.option("--word-timestamps", is_flag=True)
@click.option("--beam-size", type=click.IntRange(min=1), default=5, show_default=True,
              help="Whisper only; omitted flags use the model family's defaults.")
@click.option("--best-of", type=click.IntRange(min=1), default=5, show_default=True,
              help="Whisper only.")
@click.option("--temperature", "temperatures", multiple=True, type=click.FloatRange(min=0),
              help="Whisper only.")
@click.option("--seed", type=int, default=0, show_default=True, help="Whisper only.")
@click.option("--initial-prompt", help="Whisper only.")
@click.option("--context", default="", help="Qwen ASR system context only.")
@click.option("--max-tokens", type=click.IntRange(min=1), help="Explicit decoding budget; no silent truncation.")
@click.option("--stream", is_flag=True, help="Qwen bounded accumulated utterance; JSON events are full hypotheses.")
@click.option("--json-output", "as_json", is_flag=True)
def transcribe_command(
    model: str,
    audio: str,
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    language: str | None,
    task: str,
    word_timestamps: bool,
    beam_size: int,
    best_of: int,
    temperatures: tuple[float, ...],
    seed: int,
    initial_prompt: str | None,
    context: str,
    max_tokens: int | None,
    stream: bool,
    as_json: bool,
) -> None:
    # Omitted decoding flags select family defaults. Whisper keeps its original
    # beam/fallback defaults; non-Whisper models never inherit them silently.
    from click.core import ParameterSource

    ctx = click.get_current_context()
    explicit_decode = any(
        ctx.get_parameter_source(name) != ParameterSource.DEFAULT
        for name in ("temperatures", "beam_size", "best_of", "seed", "initial_prompt")
    )
    options = (
        WhisperDecodeOptions(
            temperatures=temperatures or WhisperDecodeOptions().temperatures,
            beam_size=beam_size,
            best_of=best_of,
            seed=seed,
            initial_prompt=initial_prompt,
            max_tokens=max_tokens,
        )
        if explicit_decode
        else None
    )
    try:
        if ctx.get_parameter_source("context") != ParameterSource.DEFAULT:
            if explicit_decode:
                raise ValueError("Qwen context cannot be combined with Whisper decoding flags")
            options = QwenASROptions(max_tokens=max_tokens, context=context)
        elif max_tokens is not None and options is None:
            options = ASRDecodeOptions(max_tokens=max_tokens)
        if stream:
            if explicit_decode or task != "transcribe" or word_timestamps:
                raise ValueError("streaming does not support Whisper decoding, translation, or word timestamps")
            from mlx_one.audio import open_audio_stream
            from mlx_one.audio.streaming import decoded_pcm_chunks

            with open_audio_stream(model, sample_rate=16000, language=language, options=options,
                                   revision=revision, offline=offline, cache_dir=cache_dir) as session:
                with decoded_pcm_chunks(audio) as chunks:
                    for chunk in chunks:
                        for event in session.push(chunk):
                            click.echo(event.to_json() if as_json else event.text)
                    final = session.finish()
                    click.echo(final.to_json() if as_json else final.text)
            return
        result = transcribe(
            model,
            audio,
            revision=revision,
            language=language,
            task=task,  # type: ignore[arg-type]
            word_timestamps=word_timestamps,
            options=options,
            offline=offline,
            cache_dir=cache_dir,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json() if as_json else result.text)


@main.command("align", help="Align known text to audio using the native Qwen ForcedAligner.")
@click.argument("model")
@click.argument("audio", type=click.Path(exists=True, dir_okay=False, path_type=str))
@click.option("--text-file", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--language", required=True, help="Checkpoint language name, e.g. English.")
@click.option("--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--revision")
@click.option("--offline", is_flag=True)
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
def align_command(model: str, audio: str, text_file: Path, language: str, output: Path,
                  revision: str | None, offline: bool, cache_dir: str | None) -> None:
    from mlx_one.audio import align_audio

    try:
        if output.exists():
            raise ValueError("alignment output already exists; refusing overwrite")
        result = align_audio(model, audio, text_file.read_text(encoding="utf-8"), language=language,
                             revision=revision, offline=offline, cache_dir=cache_dir)
        with output.open("x", encoding="utf-8") as destination:
            destination.write(result.to_json() + "\n")
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(str(output))


@main.command("generate", help="Generate text with a native model family.")
@click.argument("model")
@click.argument("prompt")
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local files or cached Hub assets.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
@click.option("--max-tokens", type=click.IntRange(min=1), default=128, show_default=True)
@click.option("--temperature", type=click.FloatRange(min=0), default=0.0, show_default=True)
@click.option("--top-k", type=click.IntRange(min=1))
@click.option("--top-p", type=click.FloatRange(min=0, max=1, min_open=True), default=1.0)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--stop", multiple=True, help="Stop string; may be repeated.")
@click.option("--stream", is_flag=True, help="Emit token text as it becomes available.")
@click.option("--json-output", "as_json", is_flag=True)
def generate_command(
    model: str,
    prompt: str,
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    max_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float,
    seed: int,
    stop: tuple[str, ...],
    stream: bool,
    as_json: bool,
) -> None:
    """Generate a completion through the native text API."""

    options = TextGenerationOptions(
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
        stop=stop,
    )
    try:
        if stream:
            chunks = stream_text(
                model,
                prompt,
                options=options,
                revision=revision,
                offline=offline,
                cache_dir=cache_dir,
            )
            for chunk in chunks:
                if as_json:
                    click.echo(json.dumps(asdict(chunk), sort_keys=True))
                elif chunk.text:
                    click.echo(chunk.text, nl=False)
            if not as_json:
                click.echo()
            return
        result = generate_text(
            model,
            prompt,
            options=options,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json() if as_json else result.text)


@main.command(
    "serve", help="Serve a native text or static-image VLM with an OpenAI-compatible API and UI."
)
@click.argument("model")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(min=1, max=65535), default=8888, show_default=True)
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local files or cached Hub assets.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
@click.option(
    "--tokenizer",
    "tokenizer_source",
    help="Optional local directory or Hugging Face tokenizer repository.",
)
@click.option(
    "--transcription-model",
    help="Optional private native Whisper model for microphone and audio transcription.",
)
@click.option(
    "--transcription-revision",
    help="Hugging Face branch, tag, or commit for the transcription model.",
)
@click.option("--image-model", help="Optional pinned native text-to-image model ID.")
@click.option("--image-checkpoint", type=click.Path(exists=True, file_okay=False),
              help="Local checkpoint directory for --image-model.")
@click.option("--image-quantization", type=click.Choice(["4", "8"]),
              help="Affine denoiser precision for --image-model.")
@click.option("--alias", help="Public model ID exposed by the API.")
@click.option("--api-key", multiple=True, envvar="MLX_ONE_API_KEY", help="Accepted Bearer key.")
@click.option("--context-length", "context_length", "-c", type=click.IntRange(min=1))
@click.option("--queue-size", type=click.IntRange(min=1), default=8, show_default=True)
@click.option("--timeout", type=click.FloatRange(min=0), default=600.0, show_default=True)
@click.option("--log-level", type=click.Choice(["debug", "info", "warning", "error"]),
              default="info", show_default=True)
@click.option("--log-progress-interval", type=click.FloatRange(min=0), default=3.0,
              show_default=True, help="Seconds between decode progress logs; 0 disables progress.")
@click.option("--warmup/--no-warmup", default=True, show_default=True)
@click.option("--parallel", "parallel", "-np", type=click.IntRange(min=1), default=1)
@click.option(
    "--prefill-chunk-size",
    type=str,
    callback=_positive_int_or_auto,
    default="auto",
    help="Prefill chunk token count; auto currently selects 512.",
)
@click.option(
    "--max-batch-tokens",
    type=str,
    callback=_positive_int_or_auto,
    default="auto",
    help="Execution token budget; auto currently selects 2048.",
)
@click.option(
    "--prefix-cache-mib",
    type=click.IntRange(min=0),
    default=512,
    show_default=True,
)
@click.option(
    "--ssd-cache-dir",
    type=click.Path(file_okay=False, dir_okay=True),
    default=None,
    help="Opt-in persistent prefix directory shared across server restarts.",
)
@click.option(
    "--ssd-cache-mib",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Persistent prefix budget; required with --ssd-cache-dir.",
)
@click.option(
    "--ssd-staging-mib",
    type=click.IntRange(min=1),
    default=256,
    show_default=True,
)
@click.option(
    "--ssd-max-entries",
    type=click.IntRange(min=1),
    default=128,
    show_default=True,
)
@click.option(
    "--principal-secret",
    default=None,
    envvar="MLX_ONE_PRINCIPAL_SECRET",
    help="Stable secret so authenticated clients keep the same persistent namespace "
         "across restarts; omit for per-process ephemeral namespaces.",
)
@click.option(
    "--cache-backend",
    type=click.Choice(["dense", "block"]),
    default=None,
    help="KV backend (default: dense); explicit selections must agree with inference mode.",
)
@click.option(
    "--inference-mode",
    type=click.Choice(["reference_dense", "mlxboost_b1", "experimental_block",
                       "experimental_dense_batch",
                       "paged", "experimental_hybrid_batch", "auto"]),
    default=None,
    help="Select an explicit native execution path; unsupported combinations fail.",
)
@click.option("--mlxboost-fast-decode/--no-mlxboost-fast-decode", default=False,
              help="Experimental B1 calibration lookup shortcut; requires mlxboost_b1.")
@click.option("--mlxboost-gptoss-prefill-sort/--no-mlxboost-gptoss-prefill-sort", default=False,
              help="Opt-in GPT-OSS-20B MXFP4/Q4 prefill sorting on M4 32 GB; requires mlxboost_b1.")
@click.option("--mlxboost-gptoss-mlx-lm/--no-mlxboost-gptoss-mlx-lm", default=False,
              help="Pinned MLX-LM GPT-OSS MoE/prefill experiment; requires mlxboost_b1.")
@click.option("--mlxboost-gptoss-expert-streaming-budget-mib",
              type=click.IntRange(min=0), default=0,
              help="Experimental GPT-OSS-20B MXFP4 expert streaming from SSD with this "
                   "byte budget in MiB; 0 disables.")
@click.option(
    "--execution-dtype", type=click.Choice(["float32", "float16", "bfloat16"]), default=None
)
@click.option("--max-prefill-tokens", type=click.IntRange(min=1), default=1024)
@click.option("--admission-policy", type=click.Choice(["deadline", "cache_aware"]),
              default="deadline")
@click.option("--memory-pressure/--no-memory-pressure", default=None)
@click.option("--process-ceiling-mib", type=click.IntRange(min=1))
@click.option("--qualification-evidence", multiple=True, type=click.Path(exists=True))
@click.option("--qualification-profile", type=click.Path(exists=True, dir_okay=False),
              help="JSON workload envelope required for qualified selection/admission.")
@click.option("--ttft-budget-ms", type=click.FloatRange(min=0, min_open=True))
@click.option("--decode-gap-budget-ms", type=click.FloatRange(min=0, min_open=True))
@click.option(
    "--kv-block-size",
    type=click.Choice(["16", "32", "64", "128"]),
    default="32",
    show_default=True,
)
@click.option("--kv-cache-budget-mib", type=click.IntRange(min=1))
@click.option("--reasoning", type=click.Choice(["auto", "on", "off"]), default="auto")
@click.option(
    "--reasoning-format",
    type=click.Choice(["none", "deepseek", "deepseek-legacy"]),
    default="deepseek",
)
@click.option("--reasoning-budget", type=click.IntRange(min=-1), default=-1)
@click.option("--reasoning-preserve/--no-reasoning-preserve", default=False)
@click.option("--cache-prompt/--no-cache-prompt", default=True)
@click.option("--cache-reuse", type=click.IntRange(min=0), default=256)
@click.option("--cache-idle-slots/--no-cache-idle-slots", default=False)
@click.option("--context-shift/--no-context-shift", default=False)
@click.option(
    "--kv-cache-bits",
    type=click.Choice(["4", "8", "16"]),
    default=None,
    show_default="16",
)
@click.option(
    "--cache-type-k",
    "cache_type_k",
    "-ctk",
    type=click.Choice(["f16", "bf16", "q4_0", "q8_0"]),
)
@click.option(
    "--cache-type-v",
    "cache_type_v",
    "-ctv",
    type=click.Choice(["f16", "bf16", "q4_0", "q8_0"]),
)
@click.option("--spec-type", type=click.Choice(["none", "draft-mtp"]), default="none")
@click.option("--spec-draft-n-max", type=click.IntRange(min=1), default=3)
@click.option("--retrieval-task", type=click.Choice(["embedding", "reranking"]),
              help="Explicit retrieval task for bundles without task metadata.")
def serve_command(
    model: str,
    host: str,
    port: int,
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    tokenizer_source: str | None,
    transcription_model: str | None,
    transcription_revision: str | None,
    image_model: str | None,
    image_checkpoint: str | None,
    image_quantization: str | None,
    alias: str | None,
    api_key: tuple[str, ...],
    context_length: int | None,
    queue_size: int,
    timeout: float,
    warmup: bool,
    log_level: str,
    log_progress_interval: float,
    parallel: int,
    prefill_chunk_size: int | None,
    max_batch_tokens: int | None,
    prefix_cache_mib: int,
    ssd_cache_dir: str | None,
    ssd_cache_mib: int,
    ssd_staging_mib: int,
    ssd_max_entries: int,
    principal_secret: str | None,
    cache_backend: str | None,
    inference_mode: str | None,
    mlxboost_fast_decode: bool,
    mlxboost_gptoss_prefill_sort: bool,
    mlxboost_gptoss_mlx_lm: bool,
    mlxboost_gptoss_expert_streaming_budget_mib: int,
    execution_dtype: str | None,
    max_prefill_tokens: int,
    admission_policy: str,
    memory_pressure: bool | None,
    process_ceiling_mib: int | None,
    qualification_evidence: tuple[str, ...],
    qualification_profile: str | None,
    ttft_budget_ms: float | None,
    decode_gap_budget_ms: float | None,
    kv_block_size: str,
    kv_cache_budget_mib: int | None,
    reasoning: str,
    reasoning_format: str,
    reasoning_budget: int,
    reasoning_preserve: bool,
    cache_prompt: bool,
    cache_reuse: int,
    cache_idle_slots: bool,
    context_shift: bool,
    kv_cache_bits: str | None,
    cache_type_k: str | None,
    cache_type_v: str | None,
    spec_type: str,
    spec_draft_n_max: int,
    retrieval_task: str | None,
) -> None:
    """Load one native model, then run the local mlx-one server."""

    try:
        if mlxboost_gptoss_expert_streaming_budget_mib > 0 and (
            mlxboost_gptoss_prefill_sort or mlxboost_gptoss_mlx_lm
        ):
            raise ValueError(
                "expert streaming cannot be combined with GPT-OSS prefill sort or MLX-LM MoE"
            )
        import uvicorn

        from mlx_one.server.runtime_logging import configure_runtime_logging, event

        configure_runtime_logging(log_level, interval=log_progress_interval)
        event("initialize", "starting native MLX server")

        from mlx_one.engine.modes import ACTOR_MODES
        from mlx_one.engine.pressure import MemoryPressureConfig
        from mlx_one.engine.selection import load_evidence
        from mlx_one.mlxboost import MLXBoostConfig
        from mlx_one.server import (
            GenerationEngine,
            GenerationScheduler,
            MemoryAdmission,
            ModelManager,
            ServerConfig,
            create_app,
        )
        from mlx_one.server.config import cache_type_from_bits

        default_cache_type = cache_type_from_bits(int(kv_cache_bits or "16"))
        if (
            kv_cache_bits is not None
            and cache_type_k is not None
            and cache_type_k != default_cache_type
        ):
            raise ValueError("--kv-cache-bits conflicts with -ctk/--cache-type-k")
        if (
            kv_cache_bits is not None
            and cache_type_v is not None
            and cache_type_v != default_cache_type
        ):
            raise ValueError("--kv-cache-bits conflicts with -ctv/--cache-type-v")
        config = ServerConfig(
            alias=alias,
            api_keys=tuple(api_key),
            context_length=context_length,
            queue_size=queue_size,
            timeout=timeout,
            warmup=warmup,
            parallel=parallel,
            prefill_chunk_size=prefill_chunk_size or 512,
            max_batch_tokens=max_batch_tokens or 2048,
            prefix_cache_bytes=prefix_cache_mib * 1024**2,
            ssd_cache_directory=ssd_cache_dir,
            ssd_cache_budget_bytes=ssd_cache_mib * 1024**2,
            ssd_staging_budget_bytes=ssd_staging_mib * 1024**2,
            ssd_max_entries=ssd_max_entries,
            principal_secret=principal_secret,
            cache_backend=cache_backend,
            inference_mode=inference_mode,
            mlxboost_config=MLXBoostConfig(fast_decode=mlxboost_fast_decode,
                                         gptoss_prefill_sort=mlxboost_gptoss_prefill_sort,
                                         gptoss_mlx_lm=mlxboost_gptoss_mlx_lm),
            execution_dtype=execution_dtype, max_prefill_tokens=max_prefill_tokens,
            admission_policy=admission_policy,
            memory_pressure_config=(MemoryPressureConfig(
                enabled=memory_pressure is not False,
                process_ceiling_bytes=(process_ceiling_mib * 1024**2
                                       if process_ceiling_mib else None))
                if memory_pressure is not None or process_ceiling_mib else None),
            qualification_evidence=qualification_evidence,
            qualification_profile=(json.loads(Path(qualification_profile).read_text())
                                   if qualification_profile else None),
            ttft_budget_ms=ttft_budget_ms, decode_gap_budget_ms=decode_gap_budget_ms,
            cache_block_size=int(kv_block_size),
            cache_memory_budget_bytes=(
                kv_cache_budget_mib * 1024**2
                if kv_cache_budget_mib is not None
                else None
            ),
            reasoning=reasoning,
            reasoning_format=reasoning_format,
            reasoning_budget=reasoning_budget,
            reasoning_preserve=reasoning_preserve,
            cache_prompt=cache_prompt,
            cache_reuse=cache_reuse,
            cache_idle_slots=cache_idle_slots,
            context_shift=context_shift,
            cache_type_k=cache_type_k or default_cache_type,
            cache_type_v=cache_type_v or default_cache_type,
            spec_type=spec_type,
            spec_draft_n_max=spec_draft_n_max,
            transcription_enabled=transcription_model is not None,
        )
        image_engine = None
        if image_model is not None:
            from mlx_one.image import ImageEngine

            image_engine = ImageEngine(
                image_model,
                checkpoint=image_checkpoint,
                quantization=int(image_quantization) if image_quantization else None,
                offline=offline,
                process_ceiling_bytes=(
                    process_ceiling_mib * 1024**2 if process_ceiling_mib else None
                ),
            )
        elif image_checkpoint is not None or image_quantization is not None:
            raise ValueError("--image-checkpoint and --image-quantization require --image-model")
        manager = ModelManager(alias=alias, context_length=context_length)
        if inference_mode in ACTOR_MODES:
            from mlx_one.engine.actor import InferenceActor
            from mlx_one.engine.batching import BatchingConfig
            from mlx_one.engine.dispatch import DispatchRunner

            scheduler = InferenceActor(BatchingConfig(
                max_sequences=parallel, queue_size=queue_size, timeout=timeout,
                prefill_chunk_size=config.prefill_chunk_size or 512,
                max_scheduled_tokens=config.max_batch_tokens or 2048,
                max_prefill_tokens=config.max_prefill_tokens,
                admission_policy=config.admission_policy), runner=DispatchRunner())
        else:
            scheduler = GenerationScheduler(max_pending=queue_size, parallel=parallel,
                                            timeout=timeout)
        try:
            event("load_model", "loading %s", model)
            bundle = scheduler.execute(
                lambda: manager.load(
                    model,
                    revision=revision,
                    offline=offline,
                    cache_dir=cache_dir,
                    tokenizer_source=tokenizer_source,
                    expert_streaming_budget_bytes=(
                        mlxboost_gptoss_expert_streaming_budget_mib * 1024**2
                        if mlxboost_gptoss_expert_streaming_budget_mib > 0 else None
                    ),
                    **({"retrieval_task": retrieval_task} if retrieval_task else {}),
                )
            )
            if (hasattr(bundle, "classification") or hasattr(bundle, "ner")
                    or hasattr(bundle, "zero_shot") or hasattr(bundle, "vad")
                    or hasattr(bundle, "retrieval")) and (
                inference_mode not in {None, "reference_dense"}
                or execution_dtype not in {None, "float32"} or spec_type != "none"
            ):
                raise ValueError(
                    "classification requires native FP32 with no generation optimization")
            if mlxboost_gptoss_expert_streaming_budget_mib > 0 and bundle.architecture != "gpt_oss":
                raise ValueError("expert streaming requires a GPT-OSS checkpoint")
            transcription_service = None
            if transcription_model is not None:
                from mlx_one.server.transcription import NativeTranscriptionService

                transcription_bundle = scheduler.execute(
                    lambda: manager.load_transcription(
                        transcription_model,
                        revision=transcription_revision,
                        offline=offline,
                        cache_dir=cache_dir,
                    )
                )
                transcription_service = NativeTranscriptionService(transcription_bundle)
            if spec_type == "draft-mtp":
                from mlx_one.engine.speculation import validate_mtp

                validate_mtp(bundle)
            if (
                reasoning == "on"
                and (
                    bundle.chat_template is None
                    or "enable_thinking" not in (bundle.chat_template.template or "")
                )
            ):
                raise ValueError(
                    "--reasoning on requires a checkpoint chat template with thinking support"
                )
            engine = GenerationEngine(
                manager,
                prefix_cache_bytes=config.prefix_cache_bytes,
                cache_backend=config.cache_backend,
                inference_mode=config.inference_mode,
                mlxboost_config=config.mlxboost_config,
                execution_dtype=config.execution_dtype,
                prefill_chunk_size=min(config.prefill_chunk_size or 512, config.max_prefill_tokens,
                                       max((config.max_batch_tokens or 2048) // 2, 1)),
                cache_block_size=config.cache_block_size,
                cache_memory_budget_bytes=config.cache_memory_budget_bytes,
                memory_pressure_config=config.memory_pressure_config,
                qualification_registry=load_evidence(config.qualification_evidence),
                qualification_profile=config.qualification_profile or {
                                       "context_tokens": config.context_length,
                                       "slots": config.parallel,
                                       "chunk_tokens": config.prefill_chunk_size,
                                       "ttft_budget_ms": config.ttft_budget_ms,
                                       "decode_gap_budget_ms": config.decode_gap_budget_ms},
                cache_type_k=config.cache_type_k, cache_type_v=config.cache_type_v,
                ssd_cache_directory=config.ssd_cache_directory,
                ssd_cache_budget_bytes=config.ssd_cache_budget_bytes,
                ssd_staging_budget_bytes=config.ssd_staging_budget_bytes,
                ssd_max_entries=config.ssd_max_entries,
            )
            memory_admission = MemoryAdmission.detect()
            if inference_mode in ACTOR_MODES:
                engine.bind_actor(scheduler)
            if (warmup and not hasattr(bundle, "audio") and not hasattr(bundle, "ocr")
                    and not hasattr(bundle, "classification") and not hasattr(bundle, "ner")
                    and not hasattr(bundle, "zero_shot") and not hasattr(bundle, "vad")
                    and not hasattr(bundle, "retrieval")):
                event("warmup", "starting one-token model warmup")
                def warmup_stream(cancel):
                    return engine.stream(
                        model=manager.model_info().id,
                        messages=[{"role": "user", "content": "Hi"}],
                        options=TextGenerationOptions(max_tokens=1), cancel=cancel,
                        context_length=manager.model_info().context_length,
                        reasoning=reasoning, reasoning_budget=reasoning_budget,
                        reasoning_format=reasoning_format, reasoning_preserve=reasoning_preserve,
                        cache_type_k=config.cache_type_k, cache_type_v=config.cache_type_v,
                        spec_type=spec_type, spec_draft_n_max=spec_draft_n_max)
                if inference_mode in ACTOR_MODES:
                    list(scheduler.schedule_sync(warmup_stream))
                else:
                    scheduler.execute(lambda: list(warmup_stream(threading.Event())))
                event("warmup", "completed")
                if transcription_service is not None:
                    scheduler.execute(transcription_service.warmup)
            quantization = (
                f"{bundle.quantization.get('bits')}-bit"
                if bundle.quantization
                else "none"
            )
            event("load_model", "model loaded | model = %s | architecture = %s | quantization = %s",
                  manager.model_info().id, bundle.architecture, quantization)
            if bundle.architecture == "inkling2_loop":
                click.echo("Powered by MTPLX · https://github.com/youssofal/mtplx")
            event("device", "backend = MLX | device = Apple Silicon GPU")
            if transcription_service is not None:
                event("configure", "private native Whisper transcription sidecar enabled")
            event("configure", "slots = %d | context = %s | KV = %s/%s | prefix budget = %d MiB",
                  parallel, manager.model_info().context_length, config.cache_type_k,
                  config.cache_type_v, config.prefix_cache_bytes // 1024**2)
            selection = getattr(engine, "_selection", {})
            event("configure", "execution = %s | %s", selection.get("resolved_mode"),
                  selection.get("reason", "explicit configuration"))
            event("endpoints", "API http://%s:%d/v1 | UI http://%s:%d", host, port, host, port)
            uvicorn.run(
                create_app(
                    model_manager=manager,
                    generation_engine=engine,
                    scheduler=scheduler,
                    config=config,
                    memory_admission=memory_admission,
                    image_engines={image_model: image_engine} if image_engine is not None else None,
                    task_services=(
                        {"transcription": transcription_service}
                        if transcription_service is not None
                        else None
                    ),
                ),
                host=host,
                port=port,
                log_level=log_level,
            )
        finally:
            event("shutdown", "cleaning up model and scheduler")
            try:
                scheduler.close(finalizer=manager.unload)
            finally:
                if image_engine is not None:
                    image_engine.close()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ImportError) and exc.name in {"fastapi", "uvicorn"}:
            raise click.ClickException(
                "Serving dependencies are missing. Reinstall with: "
                "python -m pip install --upgrade mlx-one"
            ) from exc
        raise click.ClickException(str(exc)) from exc


@main.command(
    "classify", help="Classify sentiment with the pinned native DistilBERT SST-2 checkpoint.")
@click.argument("model")
@click.argument("texts", nargs=-1, required=True)
@click.option("--revision", help="Exact pinned checkpoint commit.")
@click.option("--max-length", type=click.IntRange(min=2, max=512), default=512, show_default=True)
@click.option("--top-k", type=click.IntRange(min=1, max=2), default=2, show_default=True)
@click.option("--offline/--download", default=True, help="Use local/cached assets by default.")
@click.option("--cache-dir", type=click.Path(file_okay=False))
@click.option("--json-output", is_flag=True, help="Emit the versioned structured result.")
def classify_command(model, texts, revision, max_length, top_k, offline, cache_dir, json_output):
    from mlx_one.classification import classify

    try:
        result = classify(model, texts, revision=revision, max_length=max_length,
                          top_k=top_k, offline=offline, cache_dir=cache_dir)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if json_output:
        click.echo(result.to_json())
    else:
        for item in result.predictions:
            labels = ", ".join(f"{v['label']}={v['score']:.8f}" for v in item["labels"])
            click.echo(f"{item['index']}\t{labels}")


@main.command("ner", help="Recognize entities with the pinned native BERT NER checkpoint.")
@click.argument("model")
@click.argument("texts", nargs=-1, required=True)
@click.option("--revision", help="Exact pinned checkpoint commit.")
@click.option("--max-length", type=click.IntRange(min=2, max=512), default=512, show_default=True)
@click.option("--aggregation-strategy", type=click.Choice(["none", "simple"]), default="none")
@click.option("--offline/--download", default=True)
@click.option("--cache-dir", type=click.Path(file_okay=False))
@click.option("--json-output", is_flag=True)
def ner_command(
    model, texts, revision, max_length, aggregation_strategy, offline, cache_dir, json_output
):
    from mlx_one.classification import token_classify

    try:
        result = token_classify(model, texts, revision=revision, max_length=max_length,
                               aggregation_strategy=aggregation_strategy, offline=offline,
                               cache_dir=cache_dir)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if json_output:
        click.echo(result.to_json())
    else:
        for item in result.predictions:
            click.echo(json.dumps(item, ensure_ascii=False))


@main.command("zero-shot-image", help="Classify one image with the admitted native CLIP profile.")
@click.argument("model", type=click.Path(exists=True, file_okay=False))
@click.argument("image", type=click.Path(exists=True, dir_okay=False))
@click.option("--label", "labels", multiple=True, required=True, help="Candidate label (1–10).")
@click.option("--top-k", type=click.IntRange(min=1, max=10))
@click.option("--json-output", is_flag=True)
def zero_shot_image_command(model, image, labels, top_k, json_output):
    from mlx_one.classification import zero_shot_classify

    try:
        result = zero_shot_classify(model, image, labels, top_k=top_k)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if json_output:
        click.echo(result.to_json())
    else:
        for label in result.labels:
            click.echo(f"{label['label']}\t{label['score']:.8f}")


@main.command("embed", help="Create embeddings with a supported native retrieval model.")
@click.argument("model")
@click.argument("texts", nargs=-1, required=True)
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local files or cached Hub assets.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
@click.option("--input-type", type=click.Choice(["query", "document"]), default="document")
@click.option("--instruction", help="Retrieval instruction for query embeddings.")
@click.option("--dimensions", type=click.IntRange(min=1))
@click.option("--max-length", type=click.IntRange(min=1), default=None,
              help="Token limit; defaults to the checkpoint capacity, bounded at 8192.")
@click.option("--apply-prefix/--raw-text", default=True,
              help="Apply the checkpoint's query/document prefix, or embed already formatted text.")
@click.option("--batch-size", type=click.IntRange(min=1), default=8, show_default=True)
@click.option("--json-output", "as_json", is_flag=True)
def embed_command(
    model: str,
    texts: tuple[str, ...],
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    input_type: str,
    instruction: str | None,
    dimensions: int | None,
    max_length: int | None,
    apply_prefix: bool,
    batch_size: int,
    as_json: bool,
) -> None:
    """Embed one or more texts through the native retrieval API."""
    try:
        result = embed_texts(
            model,
            texts,
            input_type=input_type,  # type: ignore[arg-type]
            instruction=instruction,
            dimensions=dimensions,
            apply_prefix=apply_prefix,
            max_length=max_length,
            batch_size=batch_size,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(result.to_json())
        return
    for index, vector in enumerate(result.embeddings):
        click.echo(f"{index}\t{json.dumps(vector)}")


@main.command("rerank", help="Rerank documents with a native sequence-pair or Qwen3 scorer.")
@click.argument("model")
@click.argument("query")
@click.argument("documents", nargs=-1, required=True)
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local files or cached Hub assets.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
@click.option("--instruction", help="Retrieval instruction used to judge each pair.")
@click.option("--top-k", type=click.IntRange(min=1))
@click.option("--max-length", type=click.IntRange(min=1), default=None,
              help="Token limit; defaults to the checkpoint's validated capacity.")
@click.option("--batch-size", type=click.IntRange(min=1), default=8, show_default=True)
@click.option("--json-output", "as_json", is_flag=True)
def rerank_command(
    model: str,
    query: str,
    documents: tuple[str, ...],
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    instruction: str | None,
    top_k: int | None,
    max_length: int | None,
    batch_size: int,
    as_json: bool,
) -> None:
    """Score and sort documents through the native retrieval API."""
    try:
        result = rerank_documents(
            model,
            query,
            documents,
            instruction=instruction,
            top_k=top_k,
            max_length=max_length,
            batch_size=batch_size,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(result.to_json())
        return
    for item in result.items:
        click.echo(
            f"{item.index}\t{item.score:.6f}\t{item.probability:.6f}\t{item.document}"
        )


@main.group(help="Estimate text workload memory without loading model weights.")
def plan() -> None:
    """Build metadata-only inference and training plans."""


def _emit_plan(result, *, as_json: bool, output: str | None) -> None:
    try:
        saved = write_plan_result(result, output) if output else None
    except PlanningError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json() if as_json else format_plan_result(result))
    if saved is not None and not as_json:
        click.echo(f"Saved JSON: {saved}")


@plan.command("inference", help="Plan a text inference workload.")
@click.option("--model", required=True, help="Hugging Face model ID or local directory.")
@click.option("--hardware", "hardware_value", default="local", show_default=True)
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local or cached metadata.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
@click.option("--precision", type=click.Choice([item.value for item in Precision]), default="auto")
@click.option("--context-length", type=click.IntRange(min=1), default=2048, show_default=True)
@click.option("--batch-size", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--generation-length", type=click.IntRange(min=1), default=32, show_default=True)
@click.option("--json-output", "as_json", is_flag=True)
@click.option("--output", type=click.Path(dir_okay=False, path_type=str))
def plan_inference_command(
    model: str,
    hardware_value: str,
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    precision: str,
    context_length: int,
    batch_size: int,
    generation_length: int,
    as_json: bool,
    output: str | None,
) -> None:
    try:
        result = plan_inference(
            model,
            hardware=hardware_value,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
            precision=precision,
            context_length=context_length,
            batch_size=batch_size,
            generation_length=generation_length,
        )
    except (InspectionError, HardwareProfileError, PlanningError) as exc:
        raise click.ClickException(str(exc)) from exc
    _emit_plan(result, as_json=as_json, output=output)


@plan.command("train", help="Plan full, LoRA, QLoRA, or scratch text training.")
@click.option("--model", required=True, help="Hugging Face model ID or local directory.")
@click.option("--hardware", "hardware_value", default="local", show_default=True)
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local or cached metadata.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=str))
@click.option(
    "--method", type=click.Choice([item.value for item in TrainingMethod]), default="auto"
)
@click.option("--precision", type=click.Choice([item.value for item in Precision]), default="auto")
@click.option("--context-length", type=click.IntRange(min=1), default=2048, show_default=True)
@click.option("--batch-size", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--lora-rank", type=click.IntRange(min=1), default=8, show_default=True)
@click.option("--lora-layers", type=click.IntRange(min=1), default=16, show_default=True)
@click.option("--gradient-checkpointing", is_flag=True)
@click.option("--optimizer", default="adamw", show_default=True)
@click.option("--json-output", "as_json", is_flag=True)
@click.option("--output", type=click.Path(dir_okay=False, path_type=str))
def plan_train_command(
    model: str,
    hardware_value: str,
    revision: str | None,
    offline: bool,
    cache_dir: str | None,
    method: str,
    precision: str,
    context_length: int,
    batch_size: int,
    lora_rank: int,
    lora_layers: int,
    gradient_checkpointing: bool,
    optimizer: str,
    as_json: bool,
    output: str | None,
) -> None:
    try:
        result = plan_training(
            model,
            hardware=hardware_value,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
            method=method,
            precision=precision,
            context_length=context_length,
            batch_size=batch_size,
            lora_rank=lora_rank,
            lora_layers=lora_layers,
            gradient_checkpointing=gradient_checkpointing,
            optimizer=optimizer,
        )
    except (InspectionError, HardwareProfileError, PlanningError) as exc:
        raise click.ClickException(str(exc)) from exc
    _emit_plan(result, as_json=as_json, output=output)


@main.group(help="Run reproducible hardware calibration matrices.")
def calibrate() -> None:
    """Run reference calibration workloads."""


@calibrate.command("text", help="Run a pinned text inference and PEFT matrix.")
@click.option("--matrix", "matrix_value", required=True)
@click.option("--output", required=True, type=click.Path(file_okay=False, path_type=str))
@click.option(
    "--artifacts-dir",
    default=str(Path.home() / ".cache" / "mlx-one" / "calibration-models"),
    show_default=True,
    type=click.Path(file_okay=False, path_type=str),
)
@click.option("--resume", is_flag=True)
@click.option("--retry", is_flag=True, help="Retry failed or invalid existing cells.")
@click.option("--dry-run", is_flag=True, help="Expand and validate without loading models.")
@click.option("--select", help="Run only cell IDs matching this regular expression.")
def calibrate_text_command(
    matrix_value: str,
    output: str,
    artifacts_dir: str,
    resume: bool,
    retry: bool,
    dry_run: bool,
    select: str | None,
) -> None:
    try:
        summary = run_calibration(
            matrix_value,
            output=output,
            artifacts_dir=artifacts_dir,
            resume=resume,
            retry=retry,
            dry_run=dry_run,
            select=select,
        )
    except CalibrationError as exc:
        raise click.ClickException(str(exc)) from exc
    if dry_run:
        click.echo(f"Matrix: {summary['matrix_id']}")
        click.echo(f"Cells: {summary['cell_count']}")
        for cell in summary["cells"]:
            click.echo(f"  {cell}")
    else:
        click.echo(json.dumps(summary, indent=2, sort_keys=True))


@main.command("eval", help="Run pinned text quality evaluation.")
@click.option("--model")
@click.option("--revision")
@click.option("--dataset", type=click.Path(exists=True, dir_okay=False, path_type=str))
@click.option("--predictions", type=click.Path(exists=True, dir_okay=False, path_type=str))
@click.option("--adapter", type=click.Path(exists=True, path_type=str))
@click.option(
    "--profile",
    type=click.Choice(TEXT_PROFILES + ASR_PROFILES),
    default=TEXT_EXACT_MATCH_PROFILE,
    show_default=True,
)
@click.option("--max-tokens", type=click.IntRange(min=1), default=128)
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=str), default="runs")
@click.option("--run-id")
@click.option("--json-output", "as_json", is_flag=True)
def eval_command(
    model: str | None,
    revision: str | None,
    dataset: str | None,
    predictions: str | None,
    adapter: str | None,
    profile: str,
    max_tokens: int,
    runs_dir: str,
    run_id: str | None,
    as_json: bool,
) -> None:
    """Evaluate precomputed text outputs under a pinned exact-match protocol."""
    if model is None and revision is None and dataset is None and predictions is None:
        raise click.UsageError("--model, --revision, and --dataset are required")
    if not all((model, revision, dataset)):
        raise click.UsageError("--model, --revision, and --dataset are required")
    try:
        dataset_hash = hashlib.sha256(Path(dataset).read_bytes()).hexdigest()
        asr_profile = profile in ASR_PROFILES
        spec = RunSpec(
            run_id=run_id or f"eval-{uuid.uuid4().hex[:12]}",
            operation=Operation.EVALUATE,
            model=ModelSpec(
                model_id=model,
                revision=revision,
                modality=Modality.ASR if asr_profile else Modality.TEXT,
            ),
            hardware=detect_hardware(),
            profile=profile,
            dataset_revisions={Path(dataset).stem: dataset_hash},
            generation={
                "source": (
                    "precomputed"
                    if predictions
                    else ("native-whisper" if asr_profile else "text-generation-router")
                ),
                "deterministic": True,
                "max_tokens": max_tokens,
                "adapter": bool(adapter),
            },
        )
        generated = None
        if predictions is None and asr_profile:
            records = load_asr_records(dataset)
            generated = [
                transcribe(
                    model,
                    record["audio"],
                    revision=revision,
                    language=record.get("language"),
                ).text
                for record in records
            ]
        elif predictions is None:
            records = load_evaluation_records(dataset)
            generated = generate_predictions(
                model,
                revision,
                [item["prompt"] for item in records],
                max_tokens=max_tokens,
                adapter_path=adapter,
            )
        evaluator = evaluate_asr if asr_profile else evaluate_text
        result = evaluator(
            spec,
            dataset,
            predictions=predictions,
            generated_predictions=generated,
            store=RunStore(runs_dir),
        )
    except (ASREvaluationError, EvaluationError, GenerationError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    metric_name = next(name for name in result.metrics if name.startswith("quality."))
    score = result.metrics[metric_name]["value"]
    click.echo(result.to_json() if as_json else f"Run: {result.run_id}\n{metric_name}: {score:.4f}")


main.add_command(eval_command, "evaluate")


@main.command(help="Compare result files and apply quality gates.")
@click.argument("baseline", required=False, type=click.Path(exists=True, dir_okay=False))
@click.argument("candidate", required=False, type=click.Path(exists=True, dir_okay=False))
@click.option("--gate", type=click.Path(exists=True, dir_okay=False, path_type=str))
@click.option("--allow-incompatible", is_flag=True)
@click.option("--format", "output_format", type=click.Choice(["json", "markdown"]), default="json")
@click.option("--output", type=click.Path(dir_okay=False, path_type=str))
def compare(
    baseline: str | None,
    candidate: str | None,
    gate: str | None,
    allow_incompatible: bool,
    output_format: str,
    output: str | None,
) -> None:
    """Compare compatible result files and apply optional quality gates."""
    if baseline is None and candidate is None:
        click.echo("Comparison and quality gates — planned for v0.2.0")
        return
    if baseline is None or candidate is None:
        raise click.UsageError("BASELINE and CANDIDATE are both required")
    try:
        report = compare_results(
            load_result(baseline),
            load_result(candidate),
            gates=load_gates(gate),
            allow_incompatible=allow_incompatible,
        )
    except ComparisonError as exc:
        raise click.ClickException(str(exc)) from exc
    rendered = report.to_json() if output_format == "json" else report.to_markdown()
    if output:
        target = Path(output)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(rendered + ("" if rendered.endswith("\n") else "\n"), encoding="utf-8")
        temporary.replace(target)
    click.echo(rendered)
    if not report.passed:
        raise click.exceptions.Exit(1)


@main.group(help="Validate local training datasets without starting MLX.")
def data() -> None:
    """Inspect local dataset structure and optional token masks."""


@data.command("validate")
@click.option(
    "--dataset", required=True, type=click.Path(exists=True, dir_okay=False, path_type=str)
)
@click.option(
    "--layout",
    default="auto",
    type=click.Choice(["auto", "instruction", "messages", "prompt-completion", "text"]),
)
@click.option("--tokenizer", "tokenizer_ref")
@click.option("--max-seq-length", type=click.IntRange(min=2), default=2048)
def data_validate(
    dataset: str, layout: str, tokenizer_ref: str | None, max_seq_length: int
) -> None:
    try:
        spec = dataset_spec_from_path(dataset, layout=layout)
        records = load_records(spec)
        result: dict[str, object] = {
            "dataset": spec.to_dict(),
            "record_count": len(records),
            "structurally_valid": True,
        }
        if tokenizer_ref:
            from mlx_one.text.loading import _load_tokenizer, _resolve_tokenizer

            tokenizer_root = _resolve_tokenizer(
                tokenizer_ref, revision=None, offline=False, cache_dir=None
            )
            tokenizer = _load_tokenizer(tokenizer_root, "")
            result["tokenization"] = preview_dataset(spec, tokenizer, max_length=max_seq_length)
    except (DatasetError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2, sort_keys=True))


@main.command("train", help="Run native MLX LoRA/QLoRA SFT from a strict configuration.")
@click.option("--model", required=True)
@click.option("--revision", required=True)
@click.option(
    "--dataset", required=True, type=click.Path(exists=True, dir_okay=False, path_type=str)
)
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
)
@click.option("--resume-from", type=click.Path(exists=True, dir_okay=False, path_type=str))
def train_command(
    model: str, revision: str, dataset: str, config_path: str, resume_from: str | None
) -> None:
    try:
        trainer = SFTTrainer(
            model=model,
            revision=revision,
            train_dataset=dataset,
            args=load_train_config(config_path),
        )
        result = trainer.train(resume_from_checkpoint=resume_from)
    except TrainingError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json())


@main.command("export", help="Verify and export an adapter checkpoint bundle.")
@click.option(
    "--checkpoint", required=True, type=click.Path(exists=True, dir_okay=False, path_type=str)
)
@click.option("--output", required=True, type=click.Path(file_okay=False, path_type=str))
@click.option("--smoke-prompt")
@click.option("--max-tokens", type=click.IntRange(min=1), default=16, show_default=True)
def export_command(checkpoint: str, output: str, smoke_prompt: str | None, max_tokens: int) -> None:
    try:
        exported = export_adapter(
            checkpoint, output, smoke_prompt=smoke_prompt, max_tokens=max_tokens
        )
    except TrainingError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Exported adapter bundle: {exported}")


@main.group(help="Inspect the evidence-backed model capability registry.")
def registry() -> None:
    """Query built-in exact-revision support evidence."""


@registry.command("list")
@click.option("--model")
@click.option("--operation", type=click.Choice([item.value for item in Operation]))
def registry_list(model: str | None, operation: str | None) -> None:
    try:
        catalog = CapabilityRegistry.builtin()
        entries = catalog.entries if model is None else catalog.find(model, operation=operation)
    except RegistryError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps([entry.to_dict() for entry in entries], indent=2, sort_keys=True))


@registry.command("validate")
@click.argument("registry_path", type=click.Path(exists=True, dir_okay=False, path_type=str))
def registry_validate(registry_path: str) -> None:
    """Validate every capability in a registry file."""
    try:
        catalog = CapabilityRegistry.from_file(registry_path)
    except (RegistryError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Valid registry: {len(catalog.entries)} entries")


@registry.command("import")
@click.option(
    "--entry", required=True, type=click.Path(exists=True, dir_okay=False, path_type=str)
)
@click.option("--registry", "registry_path", required=True, type=click.Path(dir_okay=False))
def registry_import(entry: str, registry_path: str) -> None:
    """Validate and import one candidate capability entry."""
    try:
        target = Path(registry_path)
        catalog = CapabilityRegistry.from_file(target) if target.exists() else CapabilityRegistry()
        payload = json.loads(Path(entry).read_text(encoding="utf-8"))
        catalog.add(CapabilitySpec.from_dict(payload))
        catalog.write(target)
    except (RegistryError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Imported capability into {registry_path}")


@registry.command("promote")
@click.option(
    "--entry", required=True, type=click.Path(exists=True, dir_okay=False, path_type=str)
)
@click.option(
    "--result", required=True, type=click.Path(exists=True, dir_okay=False, path_type=str)
)
@click.option("--registry", "registry_path", required=True, type=click.Path(dir_okay=False))
@click.option(
    "--status",
    required=True,
    type=click.Choice(
        [
            CapabilityStatus.INTEGRATION_TESTED.value,
            CapabilityStatus.HARDWARE_VERIFIED.value,
            CapabilityStatus.QUALITY_VERIFIED.value,
        ]
    ),
)
def registry_promote(entry: str, result: str, registry_path: str, status: str) -> None:
    """Promote a capability using a matching completed run result."""
    try:
        target = Path(registry_path)
        catalog = CapabilityRegistry.from_file(target) if target.exists() else CapabilityRegistry()
        capability = CapabilitySpec.from_dict(json.loads(Path(entry).read_text(encoding="utf-8")))
        run = RunResult.from_json(Path(result).read_text(encoding="utf-8"))
        promoted = catalog.promote_from_result(capability, run, result, status)
        catalog.write(target)
    except (RegistryError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(promoted.to_json())


@main.group(help="Validate and publish privacy-safe run evidence.")
def evidence() -> None:
    """Work with publishable lifecycle evidence."""


@evidence.command("publish")
@click.option(
    "--result", required=True, type=click.Path(exists=True, dir_okay=False, path_type=str)
)
@click.option("--output", required=True, type=click.Path(dir_okay=False, path_type=str))
def evidence_publish(result: str, output: str) -> None:
    """Sanitize, validate, and checksum one completed run result."""
    try:
        path, digest = publish_run_evidence(result, output)
    except EvidenceError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Published evidence: {path}\nSHA-256: {digest}")


@main.group(help="Measure model performance in isolated MLX workers.")
def benchmark() -> None:
    """Run reproducible hardware performance workloads."""


@benchmark.command("inference")
@click.option("--model", required=True)
@click.option("--revision", required=True)
@click.option(
    "--prompts",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
)
@click.option("--runs-dir", default="runs", type=click.Path(file_okay=False, path_type=str))
@click.option("--max-tokens", type=click.IntRange(min=1), default=32)
@click.option("--repeats", type=click.IntRange(min=1), default=3)
@click.option("--run-id")
def benchmark_inference_command(
    model: str,
    revision: str,
    prompts: str,
    runs_dir: str,
    max_tokens: int,
    repeats: int,
    run_id: str | None,
) -> None:
    try:
        result = benchmark_inference(
            model,
            revision,
            load_prompts(prompts),
            store=RunStore(runs_dir),
            max_tokens=max_tokens,
            repeats=repeats,
            run_id=run_id,
        )
    except BenchmarkError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json())


@main.group(help="Run resumable end-to-end reference workflows.")
def workflow() -> None:
    """Orchestrate complete model lifecycle workflows."""


@workflow.command("text-sft")
@click.option(
    "--config", "config_path", required=True, type=click.Path(exists=True, dir_okay=False)
)
@click.option("--resume", is_flag=True, help="Skip stages already recorded as completed.")
def workflow_text_sft(config_path: str, resume: bool) -> None:
    """Run inspect, plan, SFT, evaluation, export, benchmark, and comparison."""
    try:
        report = run_text_workflow(config_path, resume=resume)
    except WorkflowError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Workflow completed: {report}")


@main.command(help="Merge model weights.")
def merge() -> None:
    """Placeholder for model merging."""
    click.echo("MLX-native text model merging — planned for v0.5.0")


@main.command(help="Build and optionally publish a validated release bundle.")
def ship() -> None:
    """Placeholder for release bundles and publishing."""
    click.echo("Quality-gated release bundles — planned for v1.0.0")


# Keep the existing top-level transcription commands as compatible entry points.
main.add_command(audio_group)

from mlx_one.image.cli import image_group  # noqa: E402
from mlx_one.video.cli import video_group  # noqa: E402

main.add_command(image_group)
main.add_command(video_group)


main.add_command(ocr_command)


@main.command("seq2seq",help="Generate bounded text-to-text outputs with native T5.")
@click.argument("model")
@click.argument("text")
@click.option("--revision")
@click.option("--offline",is_flag=True)
@click.option("--max-new-tokens",type=click.IntRange(1,511),default=32)
@click.option("--json-output",is_flag=True)
def seq2seq_command(model: str,text: str,revision: str | None,offline: bool,
                    max_new_tokens: int,json_output: bool) -> None:
    """Use encoder-decoder generation without a causal-chat wrapper."""
    from mlx_one.seq2seq import generate

    try:
        result=generate(model,text,revision=revision,offline=offline,max_new_tokens=max_new_tokens)
    except (OSError,RuntimeError,ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json() if json_output else result.texts[0])


@main.command("classify-image",help="Classify RGB images with a native supervised ViT.")
@click.argument("model")
@click.argument("images",nargs=-1,required=True,type=click.Path(exists=True,dir_okay=False,path_type=Path))
@click.option("--revision")
@click.option("--offline",is_flag=True)
@click.option("--top-k",type=click.IntRange(1),default=5)
@click.option("--json-output",is_flag=True)
def classify_image_command(model: str,images: tuple[Path,...],revision: str | None,
                           offline: bool,top_k: int,json_output: bool) -> None:
    """Use the checkpoint's trained labels rather than zero-shot CLIP candidates."""
    from mlx_one.classification.image import classify_image

    try:
        result=classify_image(model,images,revision=revision,offline=offline,top_k=top_k)
    except (OSError,RuntimeError,ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json() if json_output else "\n".join(
        prediction["labels"][0]["label"] for prediction in result.predictions))


@main.command("embed-multi",help="Return native BGE-M3 dense, learned sparse and token vectors.")
@click.argument("model")
@click.argument("texts",nargs=-1,required=True)
@click.option("--revision")
@click.option("--offline",is_flag=True)
@click.option("--max-length",type=click.IntRange(2,8192),default=512)
@click.option("--json-output",is_flag=True)
def multi_embedding_command(model: str,texts: tuple[str,...],revision: str | None,
                             offline: bool,max_length: int,json_output: bool) -> None:
    """Expose all three trained representation heads as distinct result fields."""
    from mlx_one.retrieval import encode_multi

    try:
        result=encode_multi(model,texts,revision=revision,offline=offline,max_length=max_length)
    except (OSError,RuntimeError,ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json())


@main.command("tts",help="Synthesize English with a safely converted native Kokoro bundle.")
@click.argument("model")
@click.argument("text")
@click.option("--output",required=True,type=click.Path(dir_okay=False,path_type=Path))
@click.option("--voice",default="af_heart")
@click.option("--language",default="en-us")
@click.option("--phonemes",is_flag=True)
@click.option("--speed",type=click.FloatRange(0.5,2),default=1.0)
@click.option("--json-output",is_flag=True)
def tts_command(model: str,text: str,output: Path,voice: str,language: str,
                phonemes: bool,speed: float,json_output: bool) -> None:
    """Write mono PCM16 WAV and retain explicit voice/sample-rate metadata."""
    from mlx_one.audio.kokoro import synthesize

    try:
        result=synthesize(model,text,voice=voice,language=language,phonemes=phonemes,speed=speed)
        result.save(output)
    except (OSError,RuntimeError,ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(result.to_json() if json_output else str(output))


if __name__ == "__main__":
    main()
