"""Serial exclusive-GPU campaign; child processes isolate checkpoint lifetimes."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "MLX_ONE_G03": "0",
        "MLX_ONE_NATIVE": "0",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    snapshot = args.output / "source-snapshot"
    sources = [root / p for p in ("pyproject.toml", "setup.py", "MANIFEST.in")]
    for directory in (
        "src/mlx_one/mlxboost/g03",
        "src/mlx_one/mlxboost/native",
        "benchmarks/g03",
        "tests/g03",
        "tests/native",
    ):
        sources += [
            p for p in (root / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts
        ]
    hashes = {}
    for path in sources:
        relative = path.relative_to(root)
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "executed-source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")

    def run(name, arguments, extra_env=None):
        command = [sys.executable, *arguments]
        started = time.time()
        print("START", name, flush=True)
        with (args.output / (name + ".log")).open("x") as log:
            result = subprocess.run(
                command,
                cwd=root,
                env={**env, **(extra_env or {})},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        row = dict(
            name=name,
            command=command,
            cwd=str(root),
            start_unix=started,
            elapsed_seconds=time.time() - started,
            exit_code=result.returncode,
            explicit_environment={
                key: env[key]
                for key in (
                    "MLX_ONE_G03",
                    "MLX_ONE_NATIVE",
                    "HF_HUB_OFFLINE",
                    "TOKENIZERS_PARALLELISM",
                )
            },
            extra_environment=extra_env,
        )
        with (args.output / "commands.jsonl").open("a") as journal:
            journal.write(json.dumps(row) + "\n")
        print("END", name, result.returncode, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)

    run(
        "correctness",
        [
            "-m",
            "pytest",
            "tests/g03",
            "tests/native",
            "-q",
            "--no-cov",
            "--junitxml=" + str(args.output / "correctness.xml"),
        ],
        {"MLXBOOST_G03_GPU_TESTS": "1", "MLXBOOST_PHASE0_GPU_TESTS": "1"},
    )
    run(
        "kernel-matrix",
        [
            "benchmarks/g03/kernel_matrix.py",
            "--output",
            str(args.output / "kernel-matrix"),
            "--trials",
            "50",
        ],
    )
    for label in ("qwen25-q8", "qwen3-q8", "llama-q4", "qwen25-15-q4"):
        checkpoint = "local/mlxboost-g03/" + label + "-path.json"
        destination = args.output / "models" / label
        run(
            label,
            [
                "benchmarks/g03/model_campaign.py",
                "--checkpoint-record",
                checkpoint,
                "--output",
                str(destination),
                "--contexts",
                "128",
                "4096",
                "32768",
                "--repeats",
                "5",
                "--kernel-trials",
                "50",
            ],
        )
        plans = list((destination / "plans").glob("*.json"))
        if len(plans) != 1:
            raise RuntimeError("expected one exact experimental plan")
        for backend in ("mlx_reference", "g03_custom", "g03_unfiltered"):
            run(
                "cold-" + label + "-" + backend,
                [
                    "benchmarks/g03/cold_model.py",
                    "--checkpoint-record",
                    checkpoint,
                    "--plan",
                    str(plans[0]),
                    "--backend",
                    backend,
                    "--context",
                    "128",
                    "--output",
                    str(args.output / "cold" / label / backend),
                ],
            )


if __name__ == "__main__":
    main()
