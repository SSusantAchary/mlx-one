"""Interactive local text chat using the native generation engine."""

from __future__ import annotations

import os
import signal
import threading
import uuid
from contextlib import closing
from pathlib import Path

import click

from mlx_one import __version__
from mlx_one.engine.device_executor import DeviceExecutor, device_iterator
from mlx_one.text import LoadedTextModel, TextGenerationOptions

# MLX and the divider use gray. ONE uses the orange sampled from the project logo.
_WORDMARK = (
    ("█   █  █      ", "█   █     ", " ███   █   █  █████"),
    ("██ ██  █      ", " █ █      ", "█   █  ██  █  █"),
    ("█ █ █  █      ", "  █   ███ ", "█   █  █ █ █  ████"),
    ("█   █  █      ", " █ █      ", "█   █  █  ██  █"),
    ("█   █  █████  ", "█   █     ", " ███   █   █  █████"),
)
_LOGO_GRAY = (148, 148, 148)
_LOGO_ORANGE = (254, 87, 1)

# A checkpoint or file can contain terminal control bytes.
_TERMINAL_CONTROLS = dict.fromkeys(
    code for code in (*range(32), *range(127, 160)) if code not in (9, 10)
)
_MAX_FILE_BYTES = 1024 * 1024
_CHAT_ERRORS = (OSError, RuntimeError, ValueError)


def _brand_style(text: str, *, gray: bool = False, bold: bool | None = None) -> str:
    term = os.getenv("TERM", "")
    if os.getenv("NO_COLOR") or term == "dumb":
        return text
    if os.getenv("COLORTERM", "").lower() in {"truecolor", "24bit"}:
        color = _LOGO_GRAY if gray else _LOGO_ORANGE
    elif "256color" in term:
        color = 246 if gray else 202
    else:
        color = "white" if gray else "bright_red"
    return click.style(text, fg=color, bold=bold)


@click.command("chat", help="Chat interactively with a native text checkpoint in the terminal.")
@click.argument("model")
@click.option("--revision", help="Hugging Face branch, tag, or commit.")
@click.option("--offline", is_flag=True, help="Use only local files or cached Hub assets.")
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--max-tokens", type=click.IntRange(min=1), default=512, show_default=True)
@click.option("--temperature", type=click.FloatRange(min=0), default=0.0, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--show-thinking", is_flag=True, help="Show reasoning when the model exposes it.")
def chat_command(
    model: str,
    revision: str | None,
    offline: bool,
    cache_dir: Path | None,
    max_tokens: int,
    temperature: float,
    seed: int,
    show_thinking: bool,
) -> None:
    from mlx_one.server.generation_engine import GenerationEngine
    from mlx_one.server.model_manager import ModelManager

    manager = ModelManager()
    device = DeviceExecutor.shared()
    engine = GenerationEngine(manager)
    try:
        click.echo(f"Loading {model.translate(_TERMINAL_CONTROLS)} …")
        bundle = manager.load(model, revision=revision, offline=offline, cache_dir=cache_dir)
        if not isinstance(bundle, LoadedTextModel) or bundle.chat_template is None:
            raise ValueError("terminal chat requires a native text checkpoint with a chat template")
        metadata = manager.model_info()
        click.echo()
        for left, middle, right in _WORDMARK:
            click.echo(_brand_style(left + middle, gray=True) + _brand_style(right))
        title = _brand_style("MLX-", gray=True, bold=True) + _brand_style("One", bold=True)
        click.echo(f"{title} {__version__}  ·  Native MLX  ·  Text chat")
        click.echo(f"Model  {metadata.id.translate(_TERMINAL_CONTROLS)}")
        click.echo(f"Context  {metadata.context_length:,} tokens")
        click.echo()
        click.echo("/clear    Start a new conversation")
        click.echo("/read     Attach a UTF-8 text file to the next prompt")
        click.echo("/regen    Try the last prompt again")
        click.echo("/exit     Leave chat  ·  Ctrl+C stops a response or exits at the prompt")
        _session(
            engine,
            device,
            metadata.id,
            TextGenerationOptions(
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
            ),
            show_thinking,
        )
    except _CHAT_ERRORS as exc:
        raise click.ClickException(str(exc).translate(_TERMINAL_CONTROLS)) from exc
    finally:
        try:
            device.call(id(engine), engine.close)
        finally:
            manager.unload()


def _session(engine, device, model, options, show_thinking):
    history: list[dict[str, str]] = []
    attachments: list[str] = []
    namespace = f"terminal-chat:{uuid.uuid4().hex}"
    stdin = click.get_text_stream("stdin")
    while True:
        click.echo()
        click.echo(_brand_style("you › "), nl=False)
        try:
            line = stdin.readline()
        except KeyboardInterrupt:
            click.echo()
            return
        if not line:
            click.echo()
            return
        line = line.rstrip("\r\n")
        if not line.strip():
            continue

        command, *arguments = line.split(maxsplit=1)
        if command == "/exit":
            return
        if command == "/clear":
            device.call(id(engine), engine.clear_caches)
            history.clear()
            attachments.clear()
            click.echo("Conversation cleared.")
            continue
        if command == "/read":
            if not arguments:
                click.echo("Usage: /read path/to/file.txt", err=True)
                continue
            path = Path(arguments[0].strip()).expanduser()
            try:
                if not path.is_file():
                    raise ValueError("choose a regular text file")
                with path.open("rb") as source:
                    content = source.read(_MAX_FILE_BYTES + 1)
                if len(content) > _MAX_FILE_BYTES:
                    raise ValueError("text attachments can be at most 1 MiB")
                attachments.append(f"[File: {path.name}]\n{content.decode('utf-8')}\n[/File]")
                filename = path.name.translate(_TERMINAL_CONTROLS)
                click.echo(f"Attached {filename} to the next prompt.")
            except _CHAT_ERRORS as exc:
                click.echo(f"Cannot attach file: {exc}".translate(_TERMINAL_CONTROLS), err=True)
            continue

        regenerate = command == "/regen"
        if regenerate:
            if not history:
                click.echo("Send a prompt before using /regen.", err=True)
                continue
            messages = history[:-1]
        else:
            content = "\n\n".join([*attachments, line])
            messages = [*history, {"role": "user", "content": content}]
        try:
            answer = _stream_turn(
                engine,
                device,
                model,
                messages,
                options,
                namespace,
                show_thinking,
            )
        except _CHAT_ERRORS as exc:
            click.echo(f"\nGeneration failed: {exc}".translate(_TERMINAL_CONTROLS), err=True)
            continue
        if answer is not None:
            history = [*messages, {"role": "assistant", "content": answer}]
            if not regenerate:
                attachments.clear()


def _stream_turn(engine, device, model, messages, options, namespace, show_thinking):
    cancel = threading.Event()
    response: list[str] = []
    metrics = None
    completed = False
    channel = None

    def interrupt(_signum, _frame):
        cancel.set()

    use_signal = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, interrupt) if use_signal else None
    stream = engine.stream(
        model=model,
        messages=messages,
        options=options,
        cancel=cancel,
        cache_prompt=True,
        cache_namespace=namespace,
    )
    try:
        with closing(device_iterator(device, id(engine), stream)) as events:
            for event in events:
                if cancel.is_set():
                    break
                if show_thinking and event.reasoning_content:
                    if channel != "thinking":
                        click.secho("\nModel reasoning", fg="bright_black")
                        channel = "thinking"
                    click.secho(
                        event.reasoning_content.translate(_TERMINAL_CONTROLS),
                        fg="bright_black",
                        nl=False,
                    )
                if event.text:
                    if channel == "thinking":
                        click.echo("\n")
                    channel = "answer"
                    click.echo(event.text.translate(_TERMINAL_CONTROLS), nl=False)
                    response.append(event.text)
                if event.finish_reason is not None:
                    completed = True
                    metrics = event.metrics
    finally:
        if use_signal:
            signal.signal(signal.SIGINT, previous)
    if channel is not None:
        click.echo()
    if cancel.is_set():
        click.echo(_brand_style("Generation stopped."))
        return None
    if not completed:
        raise RuntimeError("response ended without a completion event")
    if metrics:
        stats = []
        for label, key, unit in (
            ("Prefill", "prompt_tokens_per_second", "tok/s"),
            ("Decode", "decode_tokens_per_second", "tok/s"),
            ("TTFT", "time_to_first_token_ms", "ms"),
        ):
            if (value := metrics.get(key)) is not None:
                stats.append(f"{label} {value:,.1f} {unit}")
        if stats:
            click.echo(f"{_brand_style('↳')} {'  ·  '.join(stats)}")
    return "".join(response)
