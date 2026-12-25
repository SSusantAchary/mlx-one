"""LFM3 uses independent rotary parameters for global and sliding attention."""

from dataclasses import dataclass, fields

from mlx_one.core.config import ConfigError
from mlx_one.models.language.lfm2.config import Lfm2Config


@dataclass(frozen=True)
class Lfm3Config(Lfm2Config):
    model_type: str = "lfm3"
    use_sandwich_norm: bool = True
    block_auto_adjust_ff_dim: bool = False

    def __post_init__(self):
        if self.model_type != "lfm3" or not self.layer_types:
            raise ConfigError("LFM3 requires explicit layer_types")
        # Reuse hybrid geometry validation without applying LFM2's flat RoPE config.
        shared = {f.name: getattr(self, f.name) for f in fields(Lfm2Config)}
        shared.update(model_type="lfm2", rope_parameters=None)
        hybrid = Lfm2Config(**shared)
        for name in ("full_attn_idxs", "layer_types", "block_dim", "block_ff_dim"):
            object.__setattr__(self, name, getattr(hybrid, name))
        if not self.tie_embedding or self.conv_bias or self.block_auto_adjust_ff_dim:
            raise ConfigError("LFM3 requires tied embeddings and bias-free unadjusted blocks")
        for kind in set(self.layer_types) - {"conv"}:
            params = (self.rope_parameters or {}).get(kind, {})
            if params.get("rope_type", "default") != "default" or not params.get("rope_theta"):
                raise ConfigError(f"missing or unsupported LFM3 rotary parameters for {kind}")
            pairs = int(self.head_dim * params.get("partial_rotary_factor", 1)) // 2
            if not 0 < pairs <= self.head_dim // 2:
                raise ConfigError("invalid LFM3 partial rotary factor")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, data):
        payload = dict(data)
        if any(
            type(payload.get(k)) is not int or payload[k] <= 0
            for k in ("hidden_size", "num_attention_heads")
        ):
            raise ConfigError("missing LFM3 hidden size or attention heads")
        width = payload["hidden_size"] // payload["num_attention_heads"]
        if payload.get("head_dim", width) != width:
            raise ConfigError("LFM3 head dimension mismatch")
        return super().from_dict(payload)
