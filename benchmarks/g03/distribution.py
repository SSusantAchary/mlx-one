"""Build and execute both wheels independently after the GPU campaign finishes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    runroot = args.run.resolve()
    repo = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "MLX_ONE_NATIVE": "0",
        "MLX_ONE_G03": "0",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    journal = runroot / "distribution-commands.jsonl"

    def execute(name, command, *, cwd=repo, extra=None, expected=(0,)):
        started = time.time()
        with (runroot / (name + ".log")).open("x") as log:
            result = subprocess.run(
                command,
                cwd=cwd,
                env={**env, **(extra or {})},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        with journal.open("a") as out:
            out.write(
                json.dumps(
                    dict(
                        name=name,
                        command=[str(x) for x in command],
                        cwd=str(cwd),
                        environment=extra,
                        start_unix=started,
                        elapsed_seconds=time.time() - started,
                        exit_code=result.returncode,
                    )
                )
                + "\n"
            )
        print(name, result.returncode, flush=True)
        if result.returncode not in expected:
            raise SystemExit(result.returncode)

    execute(
        "full-regressions",
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "-q",
            "--no-cov",
            "--junitxml=" + str(runroot / "full-regressions.xml"),
        ],
        extra={"MLXBOOST_G03_GPU_TESTS": "1", "MLXBOOST_PHASE0_GPU_TESTS": "1"},
        expected=(0, 1),
    )  # existing failures retained and compared by identity later
    wheels = {}
    for flavor in ("native", "standard"):
        output = runroot / "wheels" / flavor
        execute(
            "build-" + flavor,
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(output)],
            extra={"MLX_ONE_BUILD_NATIVE": "1" if flavor == "native" else "0"},
        )
        matches = list(output.glob("*.whl"))
        if len(matches) != 1:
            raise RuntimeError("expected one wheel per flavor")
        wheel = matches[0]
        with zipfile.ZipFile(wheel) as archive:
            files = archive.namelist()
            assets = [p for p in files if p.endswith((".so", ".dylib", ".metallib"))]
            assert bool(assets) is (flavor == "native")
            assert "mlx_one/mlxboost/g03/NOTICE.txt" in files
        prefix = runroot / ("venv-" + flavor)
        execute("venv-" + flavor, [sys.executable, "-m", "venv", str(prefix)])
        python = prefix / "bin/python"
        execute(
            "install-" + flavor,
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--cache-dir",
                str(runroot / "pip-cache"),
                "--constraint",
                str(runroot / "wheel-constraints.txt"),
                str(wheel) + "[dev]",
            ],
        )
        execute("pip-check-" + flavor, [str(python), "-m", "pip", "check"], cwd=Path("/tmp"))
        execute(
            "freeze-" + flavor,
            [str(python), "-m", "pip", "list", "--format=json"],
            cwd=Path("/tmp"),
        )
        execute(
            "phase0-smoke-" + flavor,
            [
                str(python),
                str(repo / "benchmarks/native/wheel_smoke.py"),
                "--flavor",
                flavor,
                "--output",
                str(runroot / ("phase0-smoke-" + flavor + ".json")),
            ],
            cwd=Path("/tmp"),
        )
        execute(
            "g03-smoke-" + flavor,
            [
                str(python),
                str(repo / "benchmarks/g03/wheel_smoke.py"),
                "--flavor",
                flavor,
                "--checkpoint-record",
                str(repo / "local/mlxboost-g03/qwen25-q8-path.json"),
                "--output",
                str(runroot / ("g03-smoke-" + flavor + ".json")),
            ],
            cwd=Path("/tmp"),
        )
        execute(
            "wheel-tests-" + flavor,
            [
                str(python),
                "-m",
                "pytest",
                str(repo / "tests/native"),
                str(repo / "tests/g03"),
                "-q",
                "--no-cov",
                "-o",
                "pythonpath=",
                "--rootdir=/tmp",
                "--junitxml=" + str(runroot / ("wheel-tests-" + flavor + ".xml")),
            ],
            cwd=Path("/tmp"),
            extra={
                "MLXBOOST_G03_GPU_TESTS": "1" if flavor == "native" else "0",
                "MLXBOOST_PHASE0_GPU_TESTS": "1",
            },
        )
        wheels[flavor] = dict(
            path=str(wheel.relative_to(runroot)),
            sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
            native_assets=assets,
            prefix=str(prefix),
            status="PASS",
        )
    (runroot / "wheels.json").write_text(json.dumps(wheels, indent=2) + "\n")


if __name__ == "__main__":
    main()
