"""Curses views for live and recorded MLX-One telemetry."""

from __future__ import annotations

import curses
import threading
import unicodedata
from collections import deque
from datetime import datetime
from queue import Empty, SimpleQueue
from urllib.parse import urlsplit

from mlx_one.monitor import (
    HISTORY_LIMIT,
    MonitorConnectionError,
    fetch_sample,
    runtime_client,
    write_capture,
)

_VIEWS = ("Overview", "Timeline", "Compare")
_SPARK = "▁▂▃▄▅▆▇█"
_TEXT, _MUTED, _ACCENT, _SELECTED, _TRACK, _VALUE = range(1, 7)


def _fmt(value, precision=0, unit=""):
    return f"{value:,.{precision}f}{unit}" if value is not None else "—"


def _gib(value):
    return _fmt(None if value is None else value / 1024**3, 2, " GiB")


def _memory_usage(used, total):
    if used is None or total is None:
        return _gib(used)
    return f"{used / 1024**3:.1f} / {total / 1024**3:.1f} GiB"


def _disk_rate(value):
    return _fmt(None if value is None else value / 1_000_000, 1, " MB/s")


def _clock(sample):
    return datetime.fromtimestamp(sample.sampled_at).strftime("%H:%M:%S")


def _spark(samples, field, width):
    history = samples[-40:]
    if len(history) > width:
        history = [history[index * (len(history) - 1) // (width - 1)] for index in range(width)]
    values = [getattr(sample, field) for sample in history]
    peak = max((value for value in values if value is not None), default=0) or 1
    return "".join(" " if value is None else _SPARK[round(7 * value / peak)] for value in values)


def _usage(value, capacity):
    return f"{_fmt(value)} / {_fmt(capacity)}"


def _truncate(text, width):
    remaining = width
    for index, char in enumerate(text):
        columns = 0 if unicodedata.combining(char) else (
            2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
        )
        if columns > remaining:
            return text[:index]
        remaining -= columns
    return text


class Monitor:
    def __init__(self, endpoint, samples, baseline):
        self.endpoint = endpoint
        self.samples = deque(samples, maxlen=HISTORY_LIMIT)
        self.baseline = baseline
        self.paused = endpoint is None
        self.cursor = len(self.samples) - 1
        self.frozen = tuple(self.samples) if self.paused else None
        self.request_offset = 0
        self.request_rows = 5
        self.view = 0
        self.status = ""
        self.error = None

    def update(self, sample, error):
        self.error = error
        if sample is not None:
            self.samples.append(sample)
            if not self.paused:
                self.cursor = len(self.samples) - 1

    def visible_samples(self):
        return list(self.frozen if self.frozen is not None else self.samples)

    def browse(self, amount):
        if not self.paused:
            self.frozen = tuple(self.samples)
            self.paused = True
        self.cursor = max(0, min(len(self.frozen) - 1, self.cursor + amount))
        self.request_offset = 0

    def handle(self, key):
        if ord("A") <= key <= ord("Z"):
            key += ord("a") - ord("A")
        if key in (ord("q"), 27):
            return False
        if ord("1") <= key <= ord("3"):
            self.view = key - ord("1")
        elif key in (curses.KEY_LEFT, curses.KEY_RIGHT):
            self.view = (self.view + (1 if key == curses.KEY_RIGHT else -1)) % len(_VIEWS)
        elif key in (ord(" "), ord("p")) and self.endpoint is not None and self.samples:
            if self.paused:
                self.paused = False
                self.frozen = None
                self.cursor = len(self.samples) - 1
                self.request_offset = 0
            else:
                self.browse(0)
        elif self.samples:
            if key in (curses.KEY_UP, curses.KEY_DOWN, ord("k"), ord("j")):
                delta = 1 if key in (curses.KEY_DOWN, ord("j")) else -1
                if self.view == 0 and key in (curses.KEY_UP, curses.KEY_DOWN):
                    requests = self.visible_samples()[self.cursor].recent_requests
                    self.request_offset = max(
                        0, min(len(requests) - self.request_rows, self.request_offset + delta)
                    )
                else:
                    self.browse(delta)
            elif key == ord("b"):
                self.baseline = self.visible_samples()[self.cursor]
                self.status = f"Baseline set at {_clock(self.baseline)}"
                self.view = 2
            elif key == ord("s"):
                try:
                    self.status = f"Saved {write_capture(self.samples)}"
                except OSError:
                    self.status = "Capture could not be saved."
                except ValueError as exc:
                    self.status = str(exc)
        return True


class Screen:
    def __init__(self, screen):
        self.screen = screen
        self.height, self.width = screen.getmaxyx()
        self.palette = {
            _TEXT: curses.A_NORMAL, _MUTED: curses.A_DIM,
            _ACCENT: curses.A_BOLD, _SELECTED: curses.A_REVERSE,
            _TRACK: curses.A_DIM, _VALUE: curses.A_BOLD,
        }
        self.saved_colors = {}
        if curses.has_colors():
            curses.start_color()
        if getattr(curses, "COLOR_PAIRS", 0) > _VALUE and curses.has_colors():
            orange = 208 if curses.COLORS >= 256 else curses.COLOR_YELLOW
            grey = 248 if curses.COLORS >= 256 else curses.COLOR_WHITE
            light = 231 if curses.COLORS >= 256 else curses.COLOR_WHITE
            track = 236 if curses.COLORS >= 256 else curses.COLOR_WHITE
            black = 16 if curses.COLORS >= 256 else curses.COLOR_BLACK
            if curses.COLORS >= 256 and curses.can_change_color():
                for index, rgb in (
                    (orange, (255, 122, 0)), (grey, (170, 170, 170)),
                    (track, (51, 51, 51)), (light, (255, 255, 255)), (black, (0, 0, 0)),
                ):
                    try:
                        self.saved_colors[index] = curses.color_content(index)
                        curses.init_color(index, *((value * 1000 + 254) // 255 for value in rgb))
                    except curses.error:
                        pass
            for style, foreground, background in (
                (_TEXT, light, black), (_MUTED, grey, black),
                (_ACCENT, orange, black), (_SELECTED, light, orange),
                (_TRACK, track, black), (_VALUE, light, black),
            ):
                curses.init_pair(style, foreground, background)
                weight = curses.A_BOLD if style in (_ACCENT, _SELECTED, _VALUE) else 0
                self.palette[style] = curses.color_pair(style) | weight
            if curses.COLORS < 256:
                self.palette[_TRACK] |= curses.A_DIM
                self.palette[_MUTED] |= curses.A_DIM
            screen.bkgd(" ", self.palette[_TEXT])

    def restore_colors(self):
        for index, color in self.saved_colors.items():
            try:
                curses.init_color(index, *color)
            except curses.error:
                pass

    def put(self, row, col, text, style=_TEXT, width=None):
        room = self.width - col - 1
        if width is not None:
            room = min(room, width)
        if room > 0 and 0 <= row < self.height:
            try:
                cell = _truncate(text, room)
                self.screen.addnstr(row, col, cell, len(cell), self.palette[style])
            except curses.error:
                pass  # The terminal may resize between layout and drawing.

    def rule(self, row):
        self.put(row, 2, "─" * (self.width - 4), _TRACK)

    def gauge(self, row, col, width, value, capacity):
        self.put(row, col, "░" * width, _TRACK)
        if value is not None and capacity:
            span = min(1, value / capacity) * width
            filled = int(span)
            self.put(row, col, "█" * filled, _ACCENT)
            if span > filled:
                fractions = "▏▎▍▌▋▊▉"
                index = max(0, round((span - filled) * len(fractions)) - 1)
                self.put(row, col + filled, fractions[index], _ACCENT)

    def card(self, row, col, width, height, title, value, detail, chart):
        self.put(row, col, "┌" + "─" * (width - 2) + "┐", _MUTED)
        self.put(row, col + 2, f" {title} ", _ACCENT, width - 4)
        for line in range(row + 1, row + height - 1):
            self.put(line, col, "│", _MUTED)
            self.put(line, col + width - 1, "│", _MUTED)
        self.put(row + 1, col + 2, value, _VALUE, width - 4)
        if detail and height == 5:
            self.put(row + 2, col + 2, detail, _MUTED, width - 4)
        chart(row + height - 2, col + 2, width - 4)
        self.put(row + height - 1, col, "└" + "─" * (width - 2) + "┘", _MUTED)

    def draw(self, monitor):
        self.height, self.width = self.screen.getmaxyx()
        self.screen.erase()
        if self.width < 80 or self.height < 24:
            self.put(1, 1, "Resize to at least 80 × 24.  Q Exit", _ACCENT)
            self.screen.refresh()
            return

        samples = monitor.visible_samples()
        sample = samples[monitor.cursor] if samples else None
        state = ("REPLAY" if monitor.endpoint is None
                 else "OFFLINE" if not sample and isinstance(monitor.error, MonitorConnectionError)
                 else "RETRYING" if monitor.error
                 else "PAUSED" if monitor.paused else "LIVE" if sample else "CONNECTING")
        self.put(0, 2, "MLX-", _VALUE)
        self.put(0, 6, "ONE", _ACCENT)
        self.put(0, 10, "Monitor", _VALUE)
        self.put(0, self.width - len(state) - 15, f" {state} ", _SELECTED)
        clock = _clock(sample) if sample else datetime.now().strftime("%H:%M:%S")
        self.put(0, self.width - 10, clock, _MUTED)
        model = sample.model if sample and sample.model else "—"
        self.put(1, 2, f"{model} · {monitor.endpoint or 'Recorded telemetry'}", _MUTED)
        for index, name in enumerate(_VIEWS):
            style = _SELECTED if index == monitor.view else _MUTED
            self.put(2, 2 + index * 14, f" {index + 1} {name} ", style)
        self.rule(3)

        if sample is not None:
            if monitor.view == 0:
                panel_row = self.overview(sample, samples[:monitor.cursor + 1])
                monitor.request_rows = min(8, self.height - panel_row - 4)
                max_offset = max(0, len(sample.recent_requests) - monitor.request_rows)
                monitor.request_offset = min(monitor.request_offset, max_offset)
                self.lower_panel(panel_row, sample, monitor.request_offset, monitor.request_rows)
            elif monitor.view == 1:
                self.timeline(samples, monitor.cursor)
            else:
                self.compare(sample, monitor.baseline)
        else:
            self.connection(monitor)

        status = str(monitor.error) if sample is not None and monitor.error else monitor.status
        if status:
            self.put(self.height - 2, 2, status, _ACCENT if monitor.error else _MUTED)
        self.put(self.height - 1, 2,
                 "← → Tabs   ↑ ↓ Browse   Space Pause   B Baseline   S Save   Q Detach", _MUTED)
        self.screen.refresh()

    def connection(self, monitor):
        if monitor.error is None:
            self.put(8, 2, "Waiting for the first runtime sample…", _MUTED)
            return
        self.put(8, 2, str(monitor.error), _ACCENT)
        if isinstance(monitor.error, MonitorConnectionError):
            url = urlsplit(monitor.endpoint)
            if url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}:
                self.put(10, 2, "Start a server in a second terminal", _MUTED)
                self.put(11, 2, f"mlx-one serve LiquidAI/LFM2-350M --port {url.port or 80}")
            else:
                self.put(10, 2, "Check that the server is running at the URL above.", _MUTED)
            self.put(13, 2, "Retries automatically. To select a server, use --url.", _MUTED)

    def overview(self, sample, history):
        self.put(4, 2, "Model state", _ACCENT)
        bar_value, bar_capacity = sample.active, sample.slots
        model_state = "Active" if sample.active else "Queued" if sample.queued else (
            "Idle" if sample.active == 0 and sample.queued == 0 else "—"
        )
        stats = f"Slots {_usage(sample.active, sample.slots)} · Queue {_fmt(sample.queued)}"
        if sample.generation_budget and sample.generated_tokens is not None:
            model_state = "Reasoning" if sample.generation_phase == "reasoning" else "Generating"
            bar_value, bar_capacity = sample.generated_tokens, sample.generation_budget
            percent = min(100, 100 * bar_value / bar_capacity)
            stats = f"{_usage(bar_value, bar_capacity)} output tokens · {percent:.0f}%"
        self.put(4, 15, model_state, _VALUE)
        self.put(4, self.width - len(stats) - 2, stats, _MUTED)
        self.gauge(5, 2, self.width - 4, bar_value, bar_capacity)

        roomy = self.height >= 28
        card_height = 5 if roomy else 4
        card_start = 7 if roomy else 6
        card_gap = 2 if self.width >= 100 else 1
        grid_width = self.width - 4 - 3 * card_gap
        card_width, extra = divmod(grid_width, 4)

        def trend(field):
            def draw(row, col, width):
                strip = _spark(history, field, width)
                self.gauge(row, col, width, None, None)
                if strip.strip():
                    self.put(row, col, strip, _ACCENT, width)
            return draw

        def meter(value, capacity):
            def draw(row, col, width):
                self.gauge(row, col, width, value, capacity)
            return draw

        memory_label, memory_detail = "VRAM", ""
        used, budget = sample.vram_used_bytes, sample.vram_total_bytes
        if sample.gpu_unified_bytes is not None:
            memory_label, memory_detail = "Unified VRAM", "GPU / shared RAM"
            used, budget = sample.gpu_unified_bytes, sample.system_ram_total_bytes
        elif used is None and budget is None:
            memory_label, memory_detail = "Unified VRAM", "MLX / process budget"
            used, budget = sample.memory_bytes, sample.memory_budget_bytes
        gpu_load = _fmt(sample.gpu_load_pct, 0, "%")
        gpu_model = sample.gpu_name or ""
        gpu_detail = gpu_model
        if gpu_model and sample.gpu_cores:
            gpu_detail = f"{gpu_model} · {_fmt(sample.gpu_cores)} cores"
        if not roomy and gpu_model:
            gpu_load = f"{gpu_load} · {gpu_model}"
        bandwidth = ("PCIe", _fmt(sample.pcie_gbps, 1, " GB/s"), "", trend("pcie_gbps"))
        if sample.memory_gbps is not None:
            bandwidth = ("Memory BW", _fmt(sample.memory_gbps, 2, " GB/s"), "Unified memory",
                         trend("memory_gbps"))
        rows = (
            (
                ("Speed", _fmt(sample.decode_rate, 1, " tok/s"),
                 "Live decode" if sample.generation_budget else "Latest response",
                 trend("decode_rate")),
                ("GPU load", gpu_load, gpu_detail, meter(sample.gpu_load_pct, 100)),
                (memory_label, _memory_usage(used, budget), memory_detail, meter(used, budget)),
                ("GPU temp", _fmt(sample.gpu_temp_c, 0, "°C"), "", trend("gpu_temp_c")),
            ),
            (
                ("Power", _fmt(sample.power_w, 1, " W"), "GPU package", trend("power_w")),
                bandwidth,
                ("Server CPU", _fmt(sample.cpu_pct, 1, "%"), "Process share",
                 meter(sample.cpu_pct, 100)),
                ("Disk Read", _disk_rate(sample.disk_read_bytes_per_second),
                 f"Write {_disk_rate(sample.disk_write_bytes_per_second)}",
                 trend("disk_read_bytes_per_second")),
            ),
        )

        stride = card_height + roomy
        for index, cards in enumerate(rows):
            col = 2
            for position, card in enumerate(cards):
                width = card_width + (position < extra)
                self.card(card_start + index * stride, col, width, card_height, *card)
                col += width + card_gap
        return card_start + 2 * stride + (not roomy)

    def lower_panel(self, row, sample, offset, visible):
        body_width = self.width - 4
        meter_width = min(body_width // 3, body_width - 58)
        rate = None if sample.context_used is None or not sample.context_capacity else (
            min(100, 100 * sample.context_used / sample.context_capacity)
        )
        self.put(row, 2, "Context fill", _ACCENT)
        used = _usage(sample.context_used, sample.context_capacity)
        context = f"{used}  {_fmt(rate, 1, '%')}" if rate is not None else used
        self.put(row + 1, 2, context if len(context) <= meter_width else used, _VALUE, meter_width)
        self.gauge(row + 2, 2, meter_width, sample.context_used, sample.context_capacity)
        self.put(row + 3, 2, "System RAM", _ACCENT)
        ram_used, ram_total = sample.system_ram_used_bytes, sample.system_ram_total_bytes
        self.put(row + 4, 2, _memory_usage(ram_used, ram_total), _VALUE, meter_width)
        self.gauge(row + 5, 2, meter_width, ram_used, ram_total)
        self.put(row + 6, 2, f"Reuse {_usage(sample.reused_tokens, sample.prompt_tokens)}",
                 _MUTED, meter_width)
        if row + 7 < self.height - 2:
            self.gauge(row + 7, 2, meter_width, sample.reused_tokens, sample.prompt_tokens)

        self.requests(row, meter_width + 4, body_width - meter_width - 2,
                      sample.recent_requests, offset, visible)

    def requests(self, row, origin, width, requests, offset, visible):
        self.put(row, origin, "Recent requests", _ACCENT)
        if len(requests) > visible:
            page = f"{offset + 1}–{min(offset + visible, len(requests))} of {len(requests)}"
            self.put(row, origin + width - len(page), page, _MUTED)

        # Text columns on the left and a stable right edge for numeric values.
        compact = width < 60
        columns = (8, 9, width - 46, 6, 6, 5, 6) if compact else (8, 9, width - 52, 7, 7, 7, 8)
        headings = ("TIME", "STATUS", "PROMPT", "REUSED", "OUTPUT", "TOK/S",
                    "DUR" if compact else "DURATION")
        col = origin
        for index, (label, cell_width) in enumerate(zip(headings, columns, strict=True)):
            self.put(row + 1, col, label.rjust(cell_width) if index >= 3 else label, _MUTED)
            col += cell_width + 1
        if not requests:
            self.put(row + 2, origin, "No completed requests yet", _MUTED)
        for line, request in enumerate(requests[offset:offset + visible], row + 2):
            prompt = request.prompt or _fmt(request.prompt_tokens, 0, " tok" if compact else "")
            if _truncate(prompt, columns[2]) != prompt:
                prompt = _truncate(prompt, columns[2] - 1) + "…"
            duration = None if request.duration_ms is None else request.duration_ms / 1000
            values = (
                datetime.fromtimestamp(request.finished_at).strftime("%H:%M:%S"),
                request.status or "—", prompt, _fmt(request.reused_tokens),
                _fmt(request.generated_tokens), _fmt(request.decode_rate, 1),
                _fmt(duration, 1, "s"),
            )
            col = origin
            for index, (value, cell_width) in enumerate(zip(values, columns, strict=True)):
                style = _ACCENT if index == 1 and request.status else _TEXT
                if index >= 3:
                    value = value.rjust(cell_width) if len(value) <= cell_width else (
                        value[:cell_width - 1] + "…"
                    )
                self.put(line, col, value, style, cell_width)
                col += cell_width + 1

    def timeline(self, samples, cursor):
        self.put(7, 2, "SAMPLED RUNTIME HISTORY", _ACCENT)
        self.put(8, 2, "TIME       SLOTS  QUEUED      TOK/S      TTFT       KV", _MUTED)
        rows = self.height - 13
        start = max(0, min(cursor - rows // 2, len(samples) - rows))
        for pos, sample in enumerate(samples[start:start + rows], start):
            text = (
                f"{_clock(sample):<10} {_fmt(sample.active):>5}  {_fmt(sample.queued):>6}  "
                f"{_fmt(sample.decode_rate, 1):>9}  {_fmt(sample.ttft_ms, 0, ' ms'):>9}  "
                f"{_gib(sample.kv_bytes):>9}"
            )
            self.put(9 + pos - start, 2, text, _SELECTED if pos == cursor else _TEXT)

    def compare(self, current, baseline):
        self.put(7, 2, "BASELINE COMPARISON", _ACCENT)
        if baseline is None:
            self.put(9, 2, "Press B to pin a sample or load one with --baseline.", _MUTED)
            return
        description = f"{baseline.model or 'Model unavailable'} · {_clock(baseline)}"
        self.put(8, 2, description, _MUTED)
        if current.model != baseline.model:
            self.put(9, 2, "Different model IDs", _ACCENT)
        self.put(10, 2, f"{'METRIC':<19}{'BASELINE':>12}{'SELECTED':>12}{'DELTA':>13}", _MUTED)
        for row, (label, field, unit, scale) in enumerate((
            ("Decode speed", "decode_rate", " tok/s", 1),
            ("First token", "ttft_ms", " ms", 1),
            ("Decode gap p95", "token_gap_p95_ms", " ms", 1),
            ("Queue wait", "queue_ms", " ms", 1),
            ("Process memory", "memory_bytes", " GiB", 1024**3),
            ("Physical KV", "kv_bytes", " GiB", 1024**3),
        ), 11):
            if row >= self.height - 4:
                break
            a, b = getattr(baseline, field), getattr(current, field)
            left, right = (_fmt(None if v is None else v / scale, 1, unit) for v in (a, b))
            delta = "—" if a is None or b is None else f"{(b - a) / scale:+.1f}{unit}"
            self.put(row, 2, f"{label:<19}{left:>12}{right:>12}", _TEXT)
            self.put(row, 45, f"{delta:>13}", _ACCENT)


def _poll(endpoint, interval, updates, stop):
    with runtime_client() as client:
        while not stop.is_set():
            try:
                updates.put((fetch_sample(client, endpoint), None))
            except ValueError as exc:
                updates.put((None, exc))
            stop.wait(interval)


def run_monitor(endpoint, interval, samples, baseline):
    monitor = Monitor(endpoint, samples, baseline)
    updates = SimpleQueue()
    stop = threading.Event()
    worker = None
    if endpoint is not None:
        worker = threading.Thread(
            target=_poll, args=(endpoint, interval, updates, stop), daemon=True,
            name="mlx-one-monitor",
        )

    def session(screen):
        screen.keypad(True)
        screen.timeout(125)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        view = Screen(screen)
        if worker is not None:
            worker.start()
        dirty = True
        try:
            while True:
                try:
                    while True:
                        monitor.update(*updates.get_nowait())
                        dirty = dirty or not monitor.paused
                except Empty:
                    pass
                if dirty:
                    view.draw(monitor)
                    dirty = False
                key = screen.getch()
                if key != -1:
                    if not monitor.handle(key):
                        return
                    dirty = True
        finally:
            view.restore_colors()

    try:
        curses.wrapper(session)
    except KeyboardInterrupt:
        pass
    except curses.error as exc:
        raise ValueError("Could not open the terminal monitor. Use --once for JSON.") from exc
    finally:
        stop.set()
        if worker is not None and worker.ident is not None:
            worker.join(timeout=3)
