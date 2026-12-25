# Copyright 2026 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static images for LiquidAI LFM3-VL, using native mlx-one prompt packing."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_one.models.language.lfm3.model import Lfm3ForCausalLM
from mlx_one.vision.processing import QwenImageProcessor

from .vision import VisionModel


class Lfm3Processor(QwenImageProcessor):
    _MEAN = _STD = (0.5, 0.5, 0.5)

    def prepare(self, prompt, images):
        # The publisher's chat template emits the complete wrapped placeholder.
        marker = "<|vision_start|><|image|><|vision_end|>"
        return super().prepare(prompt.replace(marker, "<image>"), images)


class ImageProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        v = config.vision_config
        self.layer_norm = nn.LayerNorm(v.hidden_size, eps=config.projector_layer_norm_eps)
        self.linear_1 = nn.Linear(
            v.hidden_size * v.spatial_merge_size**2,
            config.projector_hidden_size,
            bias=config.projector_bias,
        )
        self.linear_2 = nn.Linear(
            config.projector_hidden_size, config.text_config.hidden_size, bias=config.projector_bias
        )

    def __call__(self, patches):
        dtype = self.layer_norm.weight.dtype
        patches = self.layer_norm(patches.astype(dtype)).reshape(-1, self.linear_1.weight.shape[1])
        return self.linear_2(nn.gelu(self.linear_1(patches)))


class Lfm3VLForConditionalGeneration(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_tower = VisionModel(config.vision_config)
        self.multi_modal_projector = ImageProjector(config)
        self.language_model = Lfm3ForCausalLM(config.text_config)

    def make_cache(self):
        return self.language_model.make_cache()

    def __call__(
        self, input_ids, *, pixel_values=None, image_grid_thw=(), mm_token_type_ids=None, **kwargs
    ):
        if pixel_values is None:
            return self.language_model(input_ids, **kwargs)
        if input_ids.shape[0] != 1:
            raise ValueError("LFM3-VL supports a single image prompt per request")
        merge = self.config.vision_config.spatial_merge_size
        if not len(image_grid_thw) or any(
            t != 1 or h < 1 or w < 1 or h % merge or w % merge for t, h, w in image_grid_thw
        ):
            raise ValueError("LFM3-VL requires one grid per static image")
        indices = np.flatnonzero(np.asarray(input_ids[0]) == self.config.image_token_id)
        count = sum(h * w for _, h, w in image_grid_thw)
        if len(indices) != count // merge**2:
            raise ValueError("LFM3-VL placeholder count differs from visual feature count")
        patches = self.vision_tower(pixel_values, image_grid_thw)
        features = self.multi_modal_projector(patches)
        embeddings = self.language_model.model.embed_tokens(input_ids)
        embeddings[0, mx.array(indices)] = features.astype(embeddings.dtype)
        return self.language_model(None, input_embeddings=embeddings, **kwargs)
