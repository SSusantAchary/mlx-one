"""Audit tracked public files for machine paths, secrets, and large media.

Historical qualification evidence is hash-pinned to the release that produced
it, so absolute paths there are reported but not rewritten. New evidence must
stay path-clean. The command exits non-zero on secrets or on path findings
outside the historical evidence roots.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

PATH_PATTERNS = {
    "users": re.compile(r"/Users/[^/\s\"']+"),
    "home": re.compile(r"/home/[^/\s\"']+"),
    "private": re.compile(r"/private/[^\s\"']+"),
    "windows": re.compile(r"[A-Za-z]:\\\\[^\s\"']+"),
}
SECRET_PATTERNS = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "generic_secret": re.compile(
        r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]"
        r"[A-Za-z0-9_\-]{16,}['\"]"
    ),
}
MEDIA_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".wav", ".mp3", ".mp4", ".mov", ".pdf",
}
HISTORICAL_ROOTS = (
    "docs/qualification/",
    "docs/benchmarks/",
    "docs/releases/",
    "docs/validation/",
    "docs/integration/",
)
# Files whose absolute-path strings are sanitizers, audit patterns, or privacy
# fixtures rather than machine-specific evidence.
ALLOWLIST = {
    "scripts/qualification/batch1_archive.py",
    "scripts/release/audit_public_files.py",
    "scripts/release/package_audit.py",
    "tests/api/test_alpha_error_privacy.py",
    "tests/test_batch1_http_contracts.py",
    "tests/test_next_slice.py",
    "tests/fixtures/moe_metadata/gpt_oss/tokenizer_config.json",
    "tests/fixtures/vlm_checkpoints/mlx-community--Qwen2.5-VL-3B-Instruct-4bit/"
    "tokenizer-metadata.json",
}
LARGE_BYTES = 5 * 1024 * 1024


def is_binary(data: bytes) -> bool:
    return b"\0" in data[:8192]


def tracked_files(root: Path) -> list[str]:
    output = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=root, text=False
    )
    return [name for name in output.decode().split("\0") if name]


def audit(root: Path) -> dict:
    files = tracked_files(root)
    path_files: list[str] = []
    path_occurrences = 0
    path_kinds: Counter[str] = Counter()
    secret_files: list[str] = []
    secret_kinds: Counter[str] = Counter()
    large_files: list[dict] = []
    media: Counter[str] = Counter()
    for relative in files:
        path = root / relative
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in MEDIA_SUFFIXES:
            media[suffix] += 1
        size = path.stat().st_size
        if size > LARGE_BYTES:
            large_files.append({"path": relative, "bytes": size})
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if is_binary(data):
            continue
        text = data.decode("utf-8", errors="ignore")
        matched_path = False
        for kind, pattern in PATH_PATTERNS.items():
            count = len(pattern.findall(text))
            if count:
                path_kinds[kind] += count
                path_occurrences += count
                matched_path = True
        if matched_path and relative not in ALLOWLIST:
            path_files.append(relative)
        for kind, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                secret_kinds[kind] += 1
                secret_files.append(relative)
                break
    historical = [name for name in path_files if name.startswith(HISTORICAL_ROOTS)]
    new = [name for name in path_files if not name.startswith(HISTORICAL_ROOTS)]
    status = "PASS" if not secret_files and not new else "REVIEW"
    return {
        "status": status,
        "tracked_files": len(files),
        "path_findings": {
            "files": len(path_files),
            "occurrences": path_occurrences,
            "kinds": dict(path_kinds),
            "historical_files": len(historical),
            "new_files": new,
        },
        "secret_findings": {
            "files": len(secret_files),
            "kinds": dict(secret_kinds),
            "paths": secret_files,
        },
        "large_files": sorted(large_files, key=lambda row: row["bytes"], reverse=True),
        "media_files": dict(media),
        "disposition": (
            "Historical evidence under docs/qualification and docs/benchmarks keeps "
            "its original absolute paths because it is hash-pinned to the release "
            "that produced it. New evidence must be path-clean."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
