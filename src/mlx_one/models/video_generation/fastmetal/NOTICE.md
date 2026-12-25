# FastMetal source notices

MLX-One uses Apache-2.0. The checkpoint licenses and third-party source licenses
apply separately.

- The packed INT8 DiT loader, DMD sampler, and native TAEHV decode path in
  `config.py`, `quant.py`, `model.py`, `checkpoint.py`, `dmd.py`, `taehv.py`,
  and `pipeline.py` follow FastVideo's MLX runtime, Apache-2.0.
  [Pinned FastVideo source](https://github.com/hao-ai-lab/FastVideo/tree/4c41c999980f4597d768342d5be3dd7dcd5d25b9)
  [FastMetal 1.3B MLX entry point](https://github.com/hao-ai-lab/FastVideo/blob/4c41c999980f4597d768342d5be3dd7dcd5d25b9/examples/inference/basic/mlx_wan_prompt_to_video.py)
  [FastMetal 5B MLX entry point](https://github.com/hao-ai-lab/FastVideo/blob/4c41c999980f4597d768342d5be3dd7dcd5d25b9/examples/inference/basic/mlx_wan22_generate.py)
- TAEHV is by Ollin Boer Bohan (madebyollin/taehv), MIT.
  [TAEHV source](https://github.com/madebyollin/taehv)
- The Wan 2.1 and Wan 2.2 checkpoint layouts follow the official Wan releases,
  Apache-2.0, copyright 2024-2025 The Alibaba Wan Team.
  [Wan 2.1 source](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315)
  [Wan 2.2 source](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff)

The FastMetal 1.3B and 5B checkpoint identities are pinned in the video
registry. This distribution contains no checkpoint weights.
