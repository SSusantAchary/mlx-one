"""Run from /tmp using a fresh wheel interpreter, never the editable checkout."""

import argparse
import importlib.abc
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flavor", choices=("native", "standard"), required=True)
    parser.add_argument("--checkpoint-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    class Guard(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "mlx" or fullname.startswith("mlx."):
                raise AssertionError("eager backend import")

    guard = Guard()
    sys.meta_path.insert(0, guard)
    import mlx_one
    from mlx_one.mlxboost.g03 import G03Config, gemv
    from mlx_one.mlxboost.native import NativeKernelUnavailable, native_status

    assert Path(mlx_one.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert "mlx.core" not in sys.modules
    assert not G03Config.from_env().enabled
    sys.meta_path.remove(guard)
    for package in ("transformers", "mlx-lm"):
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
        else:
            raise AssertionError("unexpected runtime reference dependency: " + package)

    # Precompiled native execution must not require an on-device compiler.
    original_path = os.environ.get("PATH")
    os.environ["PATH"] = "/nonexistent-mlxboost-compiler"
    try:
        status = native_status()
        import mlx.core as mx

        rows = []
        for bits in (4, 8):
            for dtype in (mx.float16, mx.bfloat16):
                for group in (32, 64, 128):
                    mx.random.seed(7)
                    x = mx.random.normal((1, 256)).astype(dtype)
                    w, s, b = mx.quantize(
                        mx.random.normal((33, 256)).astype(dtype), bits=bits, group_size=group
                    )
                    ref = mx.quantized_matmul(
                        x, w, scales=s, biases=b, bits=bits, group_size=group, transpose=True
                    )
                    out, default = gemv(
                        x, w, s, b, bits=bits, group_size=group, return_decision=True
                    )
                    mx.eval(out, ref)
                    assert default.reason == "g03_disabled" and bool(mx.all(out == ref).item())
                    out, fallback = gemv(
                        x,
                        w,
                        s,
                        b,
                        bits=bits,
                        group_size=group,
                        config=G03Config(enabled=True),
                        return_decision=True,
                    )
                    mx.eval(out)
                    assert bool(mx.all(out == ref).item())
                    expected = (
                        "missing_evidence" if args.flavor == "native" else "extension_unavailable"
                    )
                    assert fallback.reason == expected
                    try:
                        gemv(
                            x,
                            w,
                            s,
                            b,
                            bits=bits,
                            group_size=group,
                            config=G03Config(enabled=True, strict=True),
                        )
                    except NativeKernelUnavailable as exc:
                        assert exc.reason == expected
                    else:
                        raise AssertionError("strict unqualified execution accepted")
                    count = 0
                    if args.flavor == "native":
                        from mlx_one.mlxboost.g03.schemas import TOLERANCES
                        from mlx_one.mlxboost.native.capabilities import load_extension

                        module = load_extension()
                        trace = module.GemvTrace()
                        candidate = module.quantized_gemv(
                            x, w, s, b, bits=bits, group_size=group, trace=trace
                        )
                        mx.eval(candidate)
                        mx.synchronize()
                        count = trace.dispatches
                        assert count == 1
                        tolerance = TOLERANCES[str(dtype).rsplit(".", 1)[-1]]
                        assert bool(
                            mx.allclose(candidate, ref, atol=tolerance[0], rtol=tolerance[1]).item()
                        )
                    rows.append(
                        dict(
                            bits=bits,
                            dtype=str(dtype),
                            group=group,
                            native_dispatches=count,
                            fallback=fallback.reason,
                            default_off="PASS",
                            parity="PASS",
                            strict="PASS",
                        )
                    )
    finally:
        if original_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = original_path

    cli = subprocess.run(
        [str(Path(sys.executable).with_name("mlx-one")), "--help"],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Usage:" in cli.stdout
    from mlx_one import CacheConfig, Engine

    checkpoint = json.loads(args.checkpoint_record.read_text())
    cli_generation = subprocess.run(
        [
            str(Path(sys.executable).with_name("mlx-one")),
            "generate",
            checkpoint["path"],
            "The city was",
            "--revision",
            checkpoint["revision"],
            "--offline",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--json-output",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert isinstance(json.loads(cli_generation.stdout)["text"], str)
    with Engine(
        checkpoint["path"],
        offline=True,
        inference_mode="reference_dense",
        cache_config=CacheConfig(prefix_cache_enabled=False),
    ) as engine:
        result = engine.generate("The city was", max_tokens=4, temperature=0)
        assert result.generation_tokens == 4
        assert engine.runtime_stats()["cache_stats"]["active_handles"] == 0

    from fastapi.testclient import TestClient

    from mlx_one.server.app import create_app
    from mlx_one.server.config import ServerConfig
    from mlx_one.server.generation_engine import GenerationEngine
    from mlx_one.server.model_manager import ModelManager

    manager = ModelManager()
    bundle = manager.load(checkpoint["path"], offline=True)
    server_engine = GenerationEngine(manager, inference_mode="reference_dense")
    app = create_app(
        manager,
        server_engine,
        config=ServerConfig(
            warmup=False, cache_prompt=False, inference_mode="reference_dense", reasoning="off"
        ),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        payload = dict(model=bundle.model_id, prompt="The city was", max_tokens=4, temperature=0)
        completion = client.post("/v1/completions", json=payload)
        completion.raise_for_status()
        stream = client.post("/v1/completions", json={**payload, "stream": True})
        stream.raise_for_status()
        chunks = [
            json.loads(line[6:])
            for line in stream.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert (
            "".join(c["choices"][0]["text"] for c in chunks)
            == completion.json()["choices"][0]["text"]
        )
        assert stream.text.count("data: [DONE]") == 1
        assert server_engine.cache_stats()["active_handles"] == 0
    missing_asset = "standard wheel has no native assets"
    if args.flavor == "native":
        from mlx_one.mlxboost.native.capabilities import ROOT

        asset = ROOT / "mlxboost.metallib"
        disabled = ROOT / "mlxboost.metallib.disabled-for-smoke"
        assert not disabled.exists()
        asset.rename(disabled)
        try:
            code = """
import mlx.core as mx
from mlx_one.mlxboost.g03 import G03Config, gemv
from mlx_one.mlxboost.native import NativeKernelUnavailable
x=mx.ones((1,128),dtype=mx.float16)
w,s,b=mx.quantize(mx.ones((3,128),dtype=mx.float16),bits=4,group_size=64)
y,d=gemv(x,w,s,b,bits=4,group_size=64,config=G03Config(enabled=True),return_decision=True)
ref=mx.quantized_matmul(x,w,scales=s,biases=b,bits=4,group_size=64,transpose=True)
mx.eval(y,ref)
assert d.reason=="extension_assets_missing" and bool(mx.all(y==ref).item())
try:
    gemv(x,w,s,b,bits=4,group_size=64,config=G03Config(enabled=True,strict=True))
except NativeKernelUnavailable as exc:
    assert exc.reason=="extension_assets_missing"
else:
    raise AssertionError("strict missing-asset execution accepted")
print("PASS")
"""
            completed = subprocess.run(
                [sys.executable, "-c", code], check=True, text=True, capture_output=True
            )
            assert completed.stdout.strip() == "PASS"
            missing_asset = "PASS: missing metallib fallback and strict error in fresh process"
        finally:
            disabled.rename(asset)
    args.output.write_text(
        json.dumps(
            dict(
                status="PASS",
                flavor=args.flavor,
                installed_module=mlx_one.__file__,
                python=sys.executable,
                cwd=str(Path.cwd()),
                compiled_status=status,
                compiler_absent_runtime="PASS",
                missing_asset_runtime=missing_asset,
                reference_dependencies_absent=True,
                g03_cases=rows,
                python_api="PASS",
                cli="PASS",
                http="PASS",
                sse="PASS",
                checkpoint=checkpoint["repo"],
                revision=checkpoint["revision"],
                g03_model_runtime="default-off, reference_dense",
            ),
            indent=2,
        )
        + "\n"
    )
    print(args.flavor, "PASS")


if __name__ == "__main__":
    main()
