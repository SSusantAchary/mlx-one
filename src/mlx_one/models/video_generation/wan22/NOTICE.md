# Wan 2.2 source notices

MLX-One uses Apache-2.0. The checkpoint licenses and third-party source licenses
apply separately.

- The Wan 2.2 TI2V 5B DiT implementation in `config.py`, `model.py`,
  `checkpoint.py`, and `pipeline.py` follows the official Wan 2.2 release,
  copyright 2024-2025 The Alibaba Wan Team, Apache-2.0, and the MLX Wan 2
  implementation in `Blaizzy/mlx-video`, copyright the mlx-video contributors,
  Apache-2.0.
  [Pinned Wan 2.2 source](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff)
  [Pinned mlx-video source](https://github.com/Blaizzy/mlx-video/tree/87db56a51758fefb748a359b90a5283bb8ba4837)
  [Wan 2.2 TI2V 5B checkpoint](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)
- The Wan 2.2 VAE implementation in `vae.py` and `vae_mapping.py` follows the
  official Wan 2.2 `vae2_2.py`, copyright 2024-2025 The Alibaba Wan Team,
  Apache-2.0.
- The UniPC flow-matching scheduler follows Hugging Face Diffusers v0.31.0,
  Apache-2.0, copyright 2025 the HuggingFace Team.
  [Pinned Diffusers source](https://github.com/huggingface/diffusers/tree/v0.31.0)

The Wan 2.2 TI2V 5B checkpoint identity is pinned in the video registry. This
distribution contains no checkpoint weights.
