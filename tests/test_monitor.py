import json
from dataclasses import asdict, replace

import httpx
import pytest
from click.testing import CliRunner

from mlx_one.monitor import (
    HISTORY_LIMIT,
    MonitorConnectionError,
    MonitorSample,
    RecentRequest,
    endpoint_for,
    fetch_sample,
    monitor_command,
    read_capture,
    write_capture,
)


def test_monitor_projects_runtime_metrics_and_ignores_extra_data():
    sample = MonitorSample.from_runtime({
        "model": {"id": "local/model\x1b\n", "context_length": 32768},
        "server": {"context_length": 8192},
        "scheduler": {"active_slots": 2, "queue_depth": 0, "forward_traces": ["private"]},
        "inference": {
            "latest_completed_request": {
                "decode_tokens_per_second": 42.75,
                "reused_prompt_tokens": 200,
                "time_to_first_token_ms": float("nan"),
                "prompt": "private",
            },
            "memory_pressure": {"state": "normal"},
        },
        "cache": {"physical_bytes": 4096},
        "memory_budget": {"process_bytes": 8192},
    }, sampled_at=1234)
    assert sample.model == "local/model"
    assert sample.context_capacity == 8192
    assert sample.active == 2
    assert sample.queued == 0
    assert sample.decode_rate == 42.75
    assert sample.ttft_ms is None
    assert sample.reused_tokens == 200
    assert sample.pressure == "normal"
    assert sample.kv_bytes == 4096
    assert sample.memory_budget_bytes == 8192
    assert "private" not in str(asdict(sample))


def test_live_sample_uses_in_flight_tokens_instead_of_last_request():
    sample = MonitorSample.from_runtime({
        "inference": {"latest_completed_request": {"decode_tokens_per_second": 10,
                                                   "context_used": 9}},
        "active_request": {"phase": "generating", "generated_tokens": 18, "max_tokens": 64,
                           "decode_tokens_per_second": 21.0, "context_used": 22},
        "hardware": {"gpu_load_pct": 76, "gpu_name": "Apple M4", "gpu_temp_c": 67.5,
                     "disk_read_bytes_per_second": 12_000_000, "system_ram_total_bytes": 32,
                     "power_w": 4.5, "memory_gbps": 12.5},
    }, sampled_at=1000)
    assert (sample.generated_tokens, sample.generation_budget, sample.generation_phase) == (
        18, 64, "generating",
    )
    assert (sample.context_used, sample.decode_rate, sample.gpu_load_pct) == (22, 21.0, 76)
    assert (sample.gpu_name, sample.gpu_temp_c) == ("Apple M4", 67.5)
    assert sample.disk_read_bytes_per_second == 12_000_000
    assert sample.system_ram_total_bytes == 32
    assert (sample.power_w, sample.memory_gbps) == (4.5, 12.5)


@pytest.mark.parametrize(("base", "target"), [
    ("http://127.0.0.1:8888", "http://127.0.0.1:8888/v1/runtime"),
    ("https://server.example/mlx/v1/", "https://server.example/mlx/v1/runtime"),
    ("https://server.example/v1/runtime", "https://server.example/v1/runtime"),
])
def test_endpoint_preserves_proxy_prefix(base, target):
    assert endpoint_for(base) == target


def test_endpoint_rejects_embedded_credentials():
    with pytest.raises(ValueError, match="without credentials"):
        endpoint_for("https://name:secret@server.example/")


def test_fetch_sample_uses_compact_get_and_reports_authentication_errors():
    def handler(request):
        assert request.method == "GET"
        assert request.url.params["compact"] == "true"
        if request.headers.get("Authorization") == "Bearer token":
            return httpx.Response(200, json={"scheduler": {"active_slots": 1}})
        return httpx.Response(401)

    transport = httpx.MockTransport(handler)
    url = endpoint_for("http://127.0.0.1:8888")
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ValueError, match="Authentication required"):
            fetch_sample(client, url)
        client.headers["Authorization"] = "Bearer token"
        assert fetch_sample(client, url).active == 1


def test_refused_connection_is_distinguished_from_a_slow_server():
    url = endpoint_for("http://127.0.0.1:8888")

    def disconnected(request):
        raise httpx.ConnectError("connection refused", request=request)

    def timed_out(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(disconnected)) as client:
        with pytest.raises(MonitorConnectionError, match="Cannot open a connection"):
            fetch_sample(client, url)
    with httpx.Client(transport=httpx.MockTransport(timed_out)) as client:
        with pytest.raises(ValueError, match="endpoint timed out"):
            fetch_sample(client, url)


def test_capture_is_replayable_without_a_server_and_cannot_overwrite(tmp_path):
    capture = tmp_path / "capture.json"
    rows = [MonitorSample(1000, model="one"), MonitorSample(1001, model="two", active=2)]
    write_capture(rows, capture)
    assert read_capture(capture) == rows
    with pytest.raises(FileExistsError):
        write_capture(rows[:1], capture)

    result = CliRunner().invoke(monitor_command, ["--replay", str(capture), "--once"])
    assert result.exit_code == 0
    assert json.loads(result.output)["model"] == "two"


def test_capture_keeps_request_metrics_without_prompt_previews(tmp_path):
    capture = tmp_path / "capture.json"
    request = RecentRequest(1000, status="Done", prompt="private", prompt_tokens=123)
    write_capture([MonitorSample(1001, recent_requests=(request,))], capture)

    assert "private" not in capture.read_text()
    assert read_capture(capture)[0].recent_requests == (
        RecentRequest(1000, status="Done", prompt_tokens=123),
    )


def test_timeline_pause_pins_sample_while_live_samples_arrive():
    from mlx_one.monitor_ui import Monitor

    a, b, c = (MonitorSample(n) for n in (1, 2, 3))
    monitor = Monitor("http://server/v1/runtime", [a, b], None)
    assert monitor.handle(ord("k"))
    for n in range(HISTORY_LIMIT):
        monitor.update(MonitorSample(n + 4), None)
    monitor.update(c, None)
    assert a not in monitor.samples
    assert monitor.visible_samples()[monitor.cursor] == a
    assert monitor.handle(ord("b"))
    assert monitor.baseline == a
    assert monitor.handle(ord(" "))
    assert monitor.samples[monitor.cursor] == c
    assert not monitor.handle(ord("q"))


@pytest.mark.parametrize(("height", "width", "panel_row", "page_size"), [
    (24, 80, 15, 5), (26, 80, 15, 7), (28, 104, 19, 5), (32, 120, 19, 8),
])
def test_overview_renders_history_bars_and_segmented_meters(
    height, width, panel_row, page_size, monkeypatch,
):
    from mlx_one.monitor_ui import Monitor, Screen, curses

    class TextWindow:
        def getmaxyx(self):
            return height, width

        def erase(self):
            self.rows = [[" "] * width for _ in range(height)]

        def addnstr(self, row, col, text, count, _style):
            text = text[:count]
            self.rows[row][col:col + len(text)] = list(text)

        def refresh(self):
            pass

    monkeypatch.setattr(curses, "has_colors", lambda: False)
    window = TextWindow()
    requests = tuple(
        RecentRequest(
            1000 - i, status="Done", prompt=f"Request {i} " + "x" * 80,
            prompt_tokens=200, reused_tokens=21, generated_tokens=10,
            decode_rate=60, duration_ms=1200,
        )
        for i in range(10)
    )
    samples = [
        MonitorSample(1000, decode_rate=30, gpu_load_pct=66),
        MonitorSample(
            1001, model="lfm2-monitor", decode_rate=60, active=2, slots=4, queued=0,
            context_used=2048, context_capacity=4096, gpu_load_pct=96,
            memory_bytes=2 * 1024**3, memory_budget_bytes=8 * 1024**3,
            gpu_name="Apple M4", gpu_cores=10, gpu_temp_c=67.5, cpu_pct=28,
            gpu_unified_bytes=3 * 1024**3, system_ram_used_bytes=16 * 1024**3,
            system_ram_total_bytes=32 * 1024**3, disk_read_bytes_per_second=12_000_000,
            disk_write_bytes_per_second=1_000_000, prompt_tokens=1500, reused_tokens=500,
            recent_requests=requests,
        ),
    ]
    screen = Screen(window)
    monitor = Monitor("http://127.0.0.1:8896/v1/runtime", samples, None)
    screen.draw(monitor)

    rendered = "\n".join("".join(row) for row in window.rows)
    for label in (
        "lfm2-monitor", "LIVE", "Speed", "GPU load", "Unified VRAM", "GPU temp",
        "Power", "PCIe", "Server CPU", "Disk Read", "Context fill", "Recent requests",
        "Model state", "Active", "Slots 2 / 4 · Queue 0", "System RAM", "Reuse",
        "Apple M4", "68°C", "12.0 MB/s", "16.0 / 32.0 GiB",
    ):
        assert label in rendered
    assert "▅█" in rendered
    half = (width - 4) // 2
    assert "".join(window.rows[5]).strip() == "█" * half + "░" * half
    card_start = 7 if height >= 28 else 6
    assert window.rows[card_start].count("┌") == 4
    assert window.rows[card_start + (6 if height >= 28 else 4)].count("┌") == 4
    assert window.rows[card_start + 1].count("│") == 8
    assert "3.0 / 32.0 GiB" in rendered
    assert "—" in rendered
    body_width = width - 4
    meter_width = min(body_width // 3, body_width - 58)
    context_half = meter_width // 2
    assert "".join(window.rows[panel_row + 2][2:2 + context_half]) == "█" * context_half
    assert "".join(window.rows[panel_row + 5][2:2 + context_half]) == "█" * context_half
    assert "Recent requests" in "".join(window.rows[panel_row][meter_width + 4:])
    assert "".join(window.rows[panel_row + 1][meter_width + 4:]).split() == [
        "TIME", "STATUS", "PROMPT", "REUSED", "OUTPUT", "TOK/S",
        "DUR" if width < 100 else "DURATION",
    ]
    assert f"1–{page_size} of 10" in rendered
    assert "Request 0" in rendered and "…" in rendered
    assert "Request 9" not in rendered
    for _ in range(20):
        monitor.handle(curses.KEY_DOWN)
    assert monitor.request_offset == 10 - page_size
    screen.draw(monitor)
    assert "Request 9" in "".join(window.rows[panel_row + 1 + page_size])
    monitor.handle(curses.KEY_UP)
    assert monitor.request_offset == 9 - page_size
    monitor.handle(curses.KEY_RIGHT)
    screen.draw(monitor)
    assert "SAMPLED RUNTIME HISTORY" in "".join(window.rows[7])

    monitor.handle(ord("1"))
    monitor.update(replace(samples[-1], generation_budget=64, generated_tokens=16), None)
    screen.draw(monitor)
    assert "Generating" in "".join(window.rows[4])
    assert "16 / 64 output tokens · 25%" in "".join(window.rows[4])
    assert "".join(window.rows[5]).strip() == "█" * (half // 2) + "░" * (half + half // 2)
