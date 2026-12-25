"""LiquidAI MLX packed language namespace and dense shape validation."""

from mlx_one.core.weights import WeightContract
from mlx_one.models.language.lfm2.weights import sanitize_weights as sanitize_hybrid
from mlx_one.models.language.lfm2.weights import weight_contract as hybrid_contract


def sanitize_weights(weights, config):
    tensors = {}
    for name, value in weights.items():
        dest = name.removeprefix("language_model.")
        if dest in tensors:
            raise ValueError(f"duplicate LFM3 tensor {dest}")
        tensors[dest] = value
    return sanitize_hybrid(tensors, config)


def weight_contract(config):
    shapes = {}
    for key, shape in hybrid_contract(config).expected.items():
        if ".self_attn." in key:
            key = key.replace(".out_proj.", ".o_proj.")
            key = key.replace(".q_layernorm.", ".q_norm.").replace(".k_layernorm.", ".k_norm.")
        shapes[key] = shape
    for i, kind in enumerate(config.layer_types):
        prefix = f"model.layers.{i}"
        if config.use_sandwich_norm:
            for name in ("post_operator_norm", "post_ffn_norm"):
                shapes[f"{prefix}.{name}.weight"] = (config.hidden_size,)
        if kind != "conv":
            shapes[f"{prefix}.self_attn.gate_proj.weight"] = (
                config.num_attention_heads,
                config.hidden_size,
            )
    return WeightContract(shapes)
