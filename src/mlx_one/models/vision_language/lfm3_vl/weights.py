"""Map LiquidAI's MLX spatial convolutions and packed language weights."""

from mlx_one.core.weights import WeightContract
from mlx_one.models.language.lfm3.weights import sanitize_weights as sanitize_text
from mlx_one.models.language.lfm3.weights import weight_contract as text_contract


def sanitize_weights(weights, config):
    language = {k: v for k, v in weights.items() if k.startswith("language_model.")}
    result = {
        "language_model." + k: v for k, v in sanitize_text(language, config.text_config).items()
    }
    for key, value in weights.items():
        if key in language:
            continue
        if key.endswith(".spatial_conv.weight") and value.shape[1] == 1:
            value = value.transpose(0, 2, 3, 1)
        result[key] = value
    return result


def weight_contract(config):
    text, vision = config.text_config, config.vision_config
    shapes = {"language_model." + key: dims for key, dims in text_contract(text).expected.items()}
    d, ff = vision.hidden_size, vision.intermediate_size
    head = d // vision.num_attention_heads
    kv = head * vision.num_key_value_heads
    patch = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    shapes["vision_tower.patchifier.weight"] = (d, patch)
    shapes["vision_tower.embedding_norm.weight"] = (d,)
    for i, kind in enumerate(vision.layer_types):
        prefix = f"vision_tower.layers.{i}."
        shapes[prefix + "operator_norm.weight"] = (d,)
        shapes[prefix + "ffn_norm.weight"] = (d,)
        for name in ("w1", "w2", "w3"):
            shapes[prefix + f"feed_forward.{name}.weight"] = (d, ff) if name == "w2" else (ff, d)
        if kind == "conv":
            kernel = vision.conv_kernel_size
            shapes[prefix + "conv.spatial_conv.weight"] = (d, kernel, kernel, 1)
            shapes[prefix + "conv.in_proj.weight"] = (3 * d, d)
            shapes[prefix + "conv.out_proj.weight"] = (d, d)
        else:
            for name in ("q", "k", "v", "out"):
                shapes[prefix + f"self_attn.{name}_proj.weight"] = (
                    kv if name in ("k", "v") else d,
                    d,
                )
            for name in ("q", "k"):
                shapes[prefix + f"self_attn.{name}_layernorm.weight"] = (head,)
    p = "multi_modal_projector."
    for suffix in ("weight", "bias"):
        shapes[p + "layer_norm." + suffix] = (d,)
    m = config.projector_hidden_size
    shapes[p + "linear_1.weight"] = (m, d * vision.spatial_merge_size**2)
    shapes[p + "linear_2.weight"] = (text.hidden_size, m)
    if config.projector_bias:
        shapes[p + "linear_1.bias"] = (m,)
        shapes[p + "linear_2.bias"] = (text.hidden_size,)
    return WeightContract(shapes)
