"""Pinned RIFE 4.25 decoder metadata."""

from __future__ import annotations

from pathlib import Path

RIFE_VERSION = "4.25"
RIFE_REPO_ID = "mlx-community/RIFE-4.25"
RIFE_REVISION = "6b650eaa5664aab280119511fe944861491aa15e"
RIFE_CONFIG_SHA256 = "ea2ed44511141528db10b78461073ec2106a64bd7439849b01b56cd83296fa2e"
RIFE_MODEL_SHA256 = "40bd5bdc9b41d22ad2fad79da325dcd68988a90d8b8e8fb7b67ed5eedebccf5f"
RIFE_SOURCE_REPOSITORY = "hao-ai-lab/FastVideo"
RIFE_SOURCE_COMMIT = "1b96b7ad978ad60377546a1fd3e1f069c14b0d58"
RIFE_SOURCE_PATH = "fastvideo/third_party/rife_mlx"
RIFE_CACHE_DIR = Path.home() / ".cache" / "mlx-one" / "video" / "rife" / "RIFE-4.25"
