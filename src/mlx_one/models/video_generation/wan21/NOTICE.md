# Wan 2.1 source notices

MLX-One uses Apache-2.0. The checkpoint licenses and third-party source licenses
apply separately.

- The Wan 2.1 T2V 1.3B implementation in `config.py`, `tokenizer.py`, `t5.py`,
  `rope.py`, `layers.py`, `model.py`, `sampler.py`, `vae_layers.py`, `vae.py`,
  and `pipeline.py` follows Apple's MLX Wan 2.1 reference implementation,
  copyright 2026 Apple Inc., under the repository's MIT license.
  [Pinned Apple MLX source](https://github.com/ml-explore/mlx-examples/tree/796f5b53cab69a3d48a44233ce21aae889e94a08/video/wan2.1)
- The checkpoint parameter layouts and pipeline contracts follow the official
  Wan 2.1 release, copyright 2024-2025 The Alibaba Wan Team, Apache-2.0.
  [Pinned Wan 2.1 source](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315)
  [Wan 2.1 T2V 1.3B checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)
- The UniPC flow-matching scheduler follows Hugging Face Diffusers v0.31.0,
  Apache-2.0, copyright 2025 the HuggingFace Team.
  [Pinned Diffusers source](https://github.com/huggingface/diffusers/tree/v0.31.0)

The Wan 2.1 T2V 1.3B checkpoint identity is pinned in the video registry. This
distribution contains no checkpoint weights.
