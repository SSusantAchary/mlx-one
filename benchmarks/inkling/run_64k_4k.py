"""Run the local Inkling checkpoint, defaulting to 65,536 input and 4,096 output tokens."""
import argparse
import importlib.util
import json
import os
import signal
from pathlib import Path


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("prepare", "reference", "optimized", "dspark", "mtplx",
                         "flash", "panel", "target"),
    )
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--smoke", action="store_true",
                       help="For panel mode, use 1,024 input and 128 output tokens.")
    sizes.add_argument("--short", action="store_true",
                       help="For panel mode, use 2,048 input and 1,024 output tokens.")
    sizes.add_argument("--screen", action="store_true",
                       help="Use 8,192 input and 256 output tokens.")
    sizes.add_argument("--long-gate", action="store_true",
                       help="Use 32,768 input and 256 output tokens.")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--grouped-experts", action="store_true",
                          help="For panel mode, enable the grouped NVFP4 expert projections.")
    variants.add_argument("--prefix-commit", action="store_true",
                          help="For panel mode, construct only the consumed cache prefix.")
    parser.add_argument("--adaptive", action="store_true",
                        help="For panel mode, select depth using committed-token throughput.")
    parser.add_argument("--async-draft-commit", action="store_true",
                        help="For panel mode, queue drafter commits on the MLX stream.")
    parser.add_argument("--projection-bank", action="store_true",
                        help="Enable the parity-checked packed attention projection bank.")
    parser.add_argument("--continuous-dspark", action="store_true",
                        help="Verify directly from the last emitted token each round.")
    parser.add_argument("--prefill-overlap", action="store_true",
                        help="Queue bounded prefill work on Metal before waiting.")
    parser.add_argument("--window-panel", action="store_true",
                        help="Fuse native sliding-window attention for verification panels.")
    parser.add_argument("--metal-replay", choices=("panel", "round"),
                        help="Qualify and replay four-row panels or complete depth-three rounds.")
    parser.add_argument("--prefill-group-512", action="store_true",
                        help="Submit four native 128-row prefill tiles per request step.")
    parser.add_argument("--verify-affine", choices=("auto", "panel", "rowwise"),
                        default="auto",
                        help="Force the verifier's packed projection path.")
    args = parser.parse_args()
    if args.metal_replay and (args.mode != "panel" or args.adaptive):
        parser.error("--metal-replay requires fixed-depth panel mode")
    if args.metal_replay:
        args.continuous_dspark = True
    if args.prefill_group_512:
        if args.mode not in ("panel", "optimized"):
            parser.error("--prefill-group-512 requires panel or optimized mode")
        args.prefill_overlap = True
    if args.smoke and args.mode != "panel":
        parser.error("--smoke requires panel mode")
    if args.short and args.mode != "panel":
        parser.error("--short requires panel mode")
    if args.grouped_experts and args.mode != "panel":
        parser.error("--grouped-experts requires panel mode")
    if args.prefix_commit and args.mode != "panel":
        parser.error("--prefix-commit requires panel mode")
    if args.verify_affine != "auto" and args.mode not in ("panel", "target"):
        parser.error("--verify-affine requires panel or target mode")
    if (args.adaptive or args.async_draft_commit) and args.mode not in ("panel", "target"):
        parser.error("--adaptive and --async-draft-commit require panel or target mode")
    if args.projection_bank and args.mode not in ("optimized", "flash", "panel", "target"):
        parser.error("--projection-bank requires an optimized native mode")
    if args.continuous_dspark and (args.mode not in ("panel", "target") or args.adaptive):
        parser.error("--continuous-dspark requires fixed-depth panel or target mode")
    if args.prefill_overlap and args.mode not in ("optimized", "flash", "panel", "target"):
        parser.error("--prefill-overlap requires an optimized native mode")
    if args.window_panel and args.mode not in ("panel", "target"):
        parser.error("--window-panel requires panel or target mode")
    if (args.screen or args.long_gate) and args.mode not in ("optimized", "flash", "panel", "target"):
        parser.error("--screen and --long-gate require an optimized native mode")

    os.environ["HF_HUB_OFFLINE"] = "1"
    here = Path(__file__).resolve().parents[2] / "local" / "inkling-64k-4k"
    source = Path(__file__).with_name("run_32k_8k.py")
    spec = importlib.util.spec_from_file_location("inkling_fixed_length", source)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    bench.ROOT = here
    bench.PROMPT, bench.OUTPUT = 65536, 4096
    bench.CONTEXT = bench.PROMPT + bench.OUTPUT
    prompt_file = here / "prompt.json"
    if args.mode == "prepare" or not prompt_file.is_file():
        bench.prepare()
    if args.mode == "prepare":
        return

    prompt = json.loads(prompt_file.read_text())
    ids = prompt["ids"]
    if (len(ids), prompt["requested_output_tokens"], prompt["sha256"]) != (
        bench.PROMPT, bench.OUTPUT, bench.digest(ids)
    ):
        raise SystemExit("Prompt fixture does not match 64k input and 4k output. Run prepare again.")

    suffix = ""
    if args.smoke or args.short or args.screen or args.long_gate:
        bench.PROMPT, bench.OUTPUT, suffix = (
            (2048, 1024, "-2k-1k") if args.short else
            (8192, 256, "-8k-256") if args.screen else
            (32768, 256, "-32k-256") if args.long_gate else (1024, 128, "-smoke")
        )
        ids = [*ids[:bench.PROMPT - 64], *ids[-64:]]
        bench.CONTEXT = bench.PROMPT + bench.OUTPUT
    variant = "-".join(k for k, enabled in (
        ("grouped", args.grouped_experts), ("prefix-commit", args.prefix_commit),
        ("adaptive", args.adaptive), ("async-commit", args.async_draft_commit),
        ("projection-bank", args.projection_bank),
        ("continuous", args.continuous_dspark), ("overlap", args.prefill_overlap),
        ("window-panel", args.window_panel), ("prefill-group512", args.prefill_group_512),
        (f"affine-{args.verify_affine}", args.verify_affine != "auto"),
        (f"{args.metal_replay}-replay", args.metal_replay),
    ) if enabled)
    name = f"{args.mode}-{variant}{suffix}" if variant else args.mode + suffix

    signal.signal(signal.SIGTERM, interrupted)
    if args.mode in ("optimized", "flash", "panel", "target"):
        os.environ["MLX_ONE_INKLING_LONG_ATTN"] = "1"
        os.environ["MLX_ONE_INKLING_FUSED_CONV"] = "1"
        flash = args.mode in ("flash", "target")
        panel = args.mode in ("panel", "target")
        os.environ["MLX_ONE_INKLING_FLASH_PROMPT"] = str(int(flash))
        os.environ["MLX_ONE_INKLING_VERIFY_PANEL"] = str(int(panel))
        os.environ["MLX_ONE_INKLING_GROUPED_EXPERTS"] = str(int(args.grouped_experts))
        os.environ["MLX_ONE_INKLING_PANEL_PREFIX_COMMIT"] = str(int(args.prefix_commit))
        os.environ["MLX_ONE_INKLING_ADAPTIVE_DSPARK"] = str(int(args.adaptive))
        os.environ["MLX_ONE_INKLING_ASYNC_DRAFT_COMMIT"] = str(int(args.async_draft_commit))
        os.environ["MLX_ONE_INKLING_PROJECTION_BANK"] = str(int(args.projection_bank))
        os.environ["MLX_ONE_INKLING_CONTINUOUS_DSPARK"] = str(int(args.continuous_dspark))
        os.environ["MLX_ONE_INKLING_PREFILL_OVERLAP"] = str(int(args.prefill_overlap))
        os.environ["MLX_ONE_INKLING_WINDOW_PANEL"] = str(int(args.window_panel))
        os.environ["MLX_ONE_INKLING_METAL_REPLAY"] = args.metal_replay or ""
        os.environ["MLX_ONE_INKLING_PREFILL_GROUP_512"] = str(int(args.prefill_group_512))
        os.environ["MLX_ONE_INKLING_VERIFY_AFFINE"] = args.verify_affine
        if variant:
            prior = here / f"mlx-one-{args.mode}{suffix}.json"
        elif suffix and args.mode in ("flash", "panel", "target"):
            prior = here / f"mlx-one-optimized{suffix}.json"
        else:
            prior = here / ("mlx-one.json" if args.mode == "optimized" else "mlx-one-optimized.json")
        baseline = json.loads(prior.read_text()) if prior.is_file() else {}
        same_prompt = baseline.get("prompt_sha256") == bench.digest(ids)
        prefix = baseline.get("generated_tokens", 0) if same_prompt else 0
        if variant and (
                baseline.get("status") != "complete" or prefix != bench.OUTPUT
                or not baseline.get("output_sha256")):
            size_flag = (' --short' if args.short else ' --smoke' if args.smoke else
                         ' --screen' if args.screen else ' --long-gate' if args.long_gate else '')
            stock = args.mode + size_flag
            raise SystemExit(f"Run '{stock}' successfully before the candidate comparison.")
        from mlx_one.models.language.inkling2.long_attention import _qualified
        from mlx_one.models.language.inkling2.prompt_attention import _ready

        class OptimizedMeasure(bench.Measure):
            def write(self, phase, **extra):
                self.engine = f"mlx-one-{name}"
                checks = {str(k): v for k, v in _qualified.items()}
                if prefix and len(self.tokens) >= prefix:
                    extra["reference_prefix_tokens"] = prefix
                    extra["reference_prefix_equal"] = (
                        bench.digest(self.tokens[:prefix]) == baseline["output_sha256"])
                super().write(phase, attention_checks=checks, fused_conv_enabled=True,
                              prompt_flash_active=dict(_ready),
                              verify_affine_mode=args.verify_affine, **extra)

        bench.Measure = OptimizedMeasure
        result_file = here / f"mlx-one-{name}.json"
        bench.mlxf(ids, spec="draft-mtp" if panel else "none")
    elif args.mode == "mtplx":
        os.environ["MTPLX_SUSTAINED_PREFILL"] = "1"
        os.environ["MTPLX_PREFILL_CHUNK_SIZE"] = "512"
        result_file = here / "mtplx.json"
        bench.mtpf(ids)
    else:
        mtp = args.mode == "dspark"
        bench.reference_native_flags()
        result_file = here / ("mlx-one-dspark.json" if mtp else "mlx-one.json")
        bench.mlxf(ids, spec="draft-mtp" if mtp else "none")

    result = json.loads(result_file.read_text())
    if result["status"] != "complete":
        raise SystemExit(f"Incomplete benchmark. Progress is saved in {result_file}.")
    if args.short:
        print(f"{result['prompt_tokens']} in / {result['generated_tokens']} out | "
              f"TTFT {result['ttft_seconds']:.2f}s | "
              f"decode {result['decode_tokens_per_second']:.2f} tok/s | "
              f"peak MLX {result['peak_mlx_bytes'] / 2**30:.2f} GiB", flush=True)
    if args.mode == "optimized" and not suffix:
        proofs = result["attention_checks"]
        if not proofs or not all(proofs.values()) or result.get("reference_prefix_equal") is False:
            raise SystemExit(f"Native qualification failed. Results saved to {result_file}.")
    if args.mode in ("flash", "panel", "target"):
        if result.get("reference_prefix_equal") is False:
            print("The generated IDs differed from the saved native reference.", flush=True)
        if args.mode in ("flash", "target") and not all(
                result["prompt_flash_active"].get(k) for k in ("0", "1024")):
            print("Flash attention did not activate on both visit kinds.", flush=True)
        if args.mode in ("panel", "target") and not result.get("verified_panels"):
            print("Verification stayed on the chronological fallback.", flush=True)
            if args.smoke or args.short:
                raise SystemExit(f"Native panel did not qualify. See {result_file}.")
    if args.grouped_experts:
        grouped = {name: passed for event in result.get("panel_proofs", [])
                   for name, passed in event["stages"].items() if "grouped_nvfp4" in name}
        print(f"Grouped NVFP4 forms passed {sum(grouped.values())}/{len(grouped)}", flush=True)
        if not any(grouped.values()):
            raise SystemExit(f"Grouped NVFP4 did not qualify. See {result_file}.")
    if args.projection_bank:
        checks = result.get("projection_bank_checks", {})
        print(f"Projection bank forms passed {sum(checks.values())}/{len(checks)}", flush=True)
        if not any(checks.values()):
            raise SystemExit(f"Projection bank did not activate. See {result_file}.")
    if args.metal_replay and not result.get("metal_replay", {}).get(args.metal_replay + "_served"):
        raise SystemExit(f"Metal {args.metal_replay} replay did not serve any rounds. "
                         f"See {result_file} for the decline reason.")
    if args.prefill_group_512 and not result.get("prefill_width_counts", {}).get("512"):
        raise SystemExit(f"512-token prefill groups did not run. See {result_file}.")
    if args.continuous_dspark and not result.get("continuous_rounds"):
        raise SystemExit(f"Continuous DSpark did not activate. See {result_file}.")
    if args.window_panel and not any(
            passed for event in result.get("panel_proofs", [])
            for key, passed in event["stages"].items() if "window_attention" in key):
        raise SystemExit(f"Window-panel attention did not activate. See {result_file}.")
    if variant:
        if (result.get("reference_prefix_tokens") != bench.OUTPUT
                or result.get("reference_prefix_equal") is not True):
            raise SystemExit(f"Candidate output parity failed. See {result_file}.")
        old = baseline["decode_tokens_per_second"]
        new = result["decode_tokens_per_second"]
        print(f"All {bench.OUTPUT} output IDs match | decode {(new / old - 1):+.1%} vs stock",
              flush=True)
    print(f"Complete. Results saved to {result_file}", flush=True)


if __name__ == "__main__":
    main()
