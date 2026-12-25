# LFM3 reference implementation

Adapted from [MLX-VLM](https://github.com/Blaizzy/mlx-vlm/tree/4a59281a189a9c01ca8c4570436bbb8881829ff7/mlx_vlm/models)
at revision 4a59281a189a9c01ca8c4570436bbb8881829ff7. The text decoder adapts
lfm3/language.py for native hybrid caches, packed tensor names and feature taps.
The vision tower adapts lfm3_vl/vision.py and the projector from lfm3_vl/lfm3_vl.py.
DSpark uses the proposal math from speculative/drafters/{dspark,qwen3_dflash}
with a native convolution rollback path and fixed-width greedy verification.
The target files carry Hugging Face Apache-2.0 notices (LICENSE). The MLX-VLM
repository's MIT notice is included in MIT_LICENSE. Weights are fetched separately
and subject to LiquidAI's model license.
