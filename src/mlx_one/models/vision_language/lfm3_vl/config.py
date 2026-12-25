"""LFM3 static-image checkpoint geometry."""

from dataclasses import dataclass

from mlx_one.models.language.lfm3.config import Lfm3Config


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    rope_parameters: dict
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    conv_kernel_size: int = 3
    in_channels: int = 3
    norm_eps: float = 1e-5
    model_type: str = "lfm3_vl_vision"

    def __post_init__(self):
        if (
            len(self.layer_types) != self.num_hidden_layers
            or set(self.layer_types) - {"conv", "full_attention"}
            or self.rope_parameters.get("rope_type") != "axial"
            or self.hidden_size % (4 * self.num_attention_heads)
            or self.num_attention_heads % self.num_key_value_heads
            or self.spatial_merge_size < 1
            or self.in_channels != 3
        ):
            raise ValueError("invalid LFM3 vision configuration")


@dataclass(frozen=True)
class Lfm3VLConfig:
    text_config: Lfm3Config
    vision_config: VisionConfig
    image_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    projector_hidden_size: int
    projector_layer_norm_eps: float = 1e-6
    projector_bias: bool = True
    model_type: str = "lfm3_vl"

    @classmethod
    def from_dict(cls, data):
        raw = data["vision_config"]
        vision = VisionConfig(**{k: raw[k] for k in VisionConfig.__dataclass_fields__ if k in raw})
        if (
            data.get("downsample_factor", 2) != vision.spatial_merge_size
            or data.get("projector_hidden_act", "gelu") != "gelu"
        ):
            raise ValueError("unsupported LFM3 projector")
        options = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        options.update(text_config=Lfm3Config.from_dict(data["text_config"]), vision_config=vision)
        return cls(**options)
