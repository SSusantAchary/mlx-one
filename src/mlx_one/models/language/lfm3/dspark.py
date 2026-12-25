# SPDX-License-Identifier: MIT
"""Greedy, single-request DSpark on LFM3 hybrid caches.

Equations follow the pinned MLX-VLM DSpark/DFlash reference (see UPSTREAM.md).
Only verified target features are appended to the drafter's context.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn

from mlx_one.core.cache import ConvCache, KVCache
from mlx_one.ops.logits import LogitsMode

# Both sidecars have identical shapes and different training targets.
SIDECARS = {
    "lfm3": (
        "LiquidAI/LFM3-1.7B-DSpark",
        "c1e21ea78e304d36c2f110563feba34c10cdb53b",
        "151e206e98a02544d33aa26771c7819042bb0800e18d97943de9fabcdf170f39",
    ),
    "lfm3_vl": (
        "LiquidAI/LFM3-VL-2B-DSpark",
        "443e8b24c83b3d04af543f42e3a6f8d25de08e51",
        "d4d337727838178623d3d8cbf9ccfa4f0dac2411aaddb834ea06fa3e365b1f67",
    ),
}
TAPS = (2, 6, 10, 18, 22)
MASK_ID = 124893
BLOCK_SIZE = 9


class DraftAttention(nn.Module):
    def __init__(self, dim, heads, kv_heads, eps, theta):
        super().__init__()
        self.width = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.width, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=eps)
        self.k_norm = nn.RMSNorm(self.width, eps=eps)
        self.rope = nn.RoPE(self.width, traditional=True, base=theta)

    def __call__(self, x, context, state):
        def heads(y):
            return y.reshape(1, y.shape[1], -1, self.width).transpose(0, 2, 1, 3)

        def kv(y, pos):
            return self.rope(self.k_norm(heads(self.k_proj(y))), offset=pos), heads(self.v_proj(y))

        keys, values = state.update(*kv(context, state.offset))
        # Proposal positions attend bidirectionally to their block. Never commit mask K/V.
        query = self.rope(self.q_norm(heads(self.q_proj(x))), offset=state.offset)
        k, v = kv(x, state.offset)
        attn = mx.fast.scaled_dot_product_attention(
            query,
            mx.concatenate([keys, k], axis=2),
            mx.concatenate([values, v], axis=2),
            scale=self.width**-0.5,
        )
        return self.o_proj(attn.transpose(0, 2, 1, 3).reshape(x.shape))


class DraftMLP(nn.Module):
    def __init__(self, dim, ff):
        super().__init__()
        self.gate_proj = nn.Linear(dim, ff, bias=False)
        self.up_proj = nn.Linear(dim, ff, bias=False)
        self.down_proj = nn.Linear(ff, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftLayer(nn.Module):
    def __init__(self, dim, ff, heads, kv_heads, eps, theta):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(dim, eps=eps)
        self.self_attn = DraftAttention(dim, heads, kv_heads, eps, theta)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=eps)
        self.mlp = DraftMLP(dim, ff)

    def __call__(self, x, context, cache):
        x = x + self.self_attn(self.input_layernorm(x), context, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class DSpark(nn.Module):
    """Liquid's five-layer hidden-state predictor with token-transition corrections."""

    def __init__(
        self,
        dim=2048,
        ff=6144,
        heads=16,
        kv_heads=4,
        vocab=128000,
        rank=256,
        layers=5,
        taps=TAPS,
        mask_id=MASK_ID,
        eps=1e-5,
        theta=1e6,
    ):
        super().__init__()
        self.taps = taps
        self.mask_id = mask_id
        self.fc = nn.Linear(dim * len(taps), dim, bias=False)
        self.hidden_norm = nn.RMSNorm(dim, eps=eps)
        self.layers = [DraftLayer(dim, ff, heads, kv_heads, eps, theta) for _ in range(layers)]
        self.norm = nn.RMSNorm(dim, eps=eps)
        self.markov_head = {
            "markov_w1": nn.Embedding(vocab, rank),
            "markov_w2": nn.Linear(rank, vocab, bias=False),
        }
        # Published with the draft, reserved for adaptive proposal length.
        self.confidence_head = {"proj": nn.Linear(dim + rank, 1)}

    def propose(self, embedding, states, anchor, cache, count):
        context = self.hidden_norm(self.fc(mx.concatenate(states, axis=-1)))
        ids = mx.array([[anchor] + [self.mask_id] * (BLOCK_SIZE - 1)])
        x = embedding(ids).astype(context.dtype)
        for layer, entry in zip(self.layers, cache, strict=True):
            x = layer(x, context, entry)
        scores = embedding.as_linear(self.norm(x[:, :count]))
        previous = mx.array([anchor])
        drafts = []
        for i in range(count):
            vector = self.markov_head["markov_w1"](previous)
            previous = mx.argmax(scores[:, i] + self.markov_head["markov_w2"](vector), axis=-1)
            drafts.append(previous)
        return mx.stack(drafts, axis=1)


def load_dspark(bundle, checkpoint=None, *, offline=False, cache_dir=None):
    """Bind only the matching, pinned BF16 sidecar. A local path works offline."""
    from mlx_one.text.loading import _resolve

    if bundle.architecture not in SIDECARS:
        raise ValueError("DSpark requires an LFM3 text or vision target")
    language = getattr(bundle.model, "language_model", bundle.model)
    cfg = language.config
    if (cfg.hidden_size, cfg.vocab_size, cfg.num_hidden_layers) != (2048, 128000, 24):
        raise ValueError("incompatible LFM3 DSpark target geometry")
    repo, revision, digest = SIDECARS[bundle.architecture]
    root = _resolve(checkpoint or repo, revision=revision, offline=offline, cache_dir=cache_dir)
    path = root / "model.safetensors"
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"expected the matching {repo} weights")
    draft = DSpark()
    draft.load_weights(list(mx.load(str(path)).items()), strict=True)
    draft.target_architecture = bundle.architecture
    draft.eval()
    mx.eval(draft.parameters())
    return draft


@dataclass(frozen=True)
class DSparkResult:
    text: str
    token_ids: tuple[int, ...]
    drafted: int
    accepted: int
    rounds: int
    prefill_seconds: float
    decode_seconds: float


class _VerificationConv(ConvCache):
    """Save the gated convolution inputs for a single verification panel."""

    def update(self, values):
        self.panel = super().update(values)
        return self.panel

    def trim(self, count):
        if count:
            end = self.panel.shape[1] - count
            self.values = self.panel[:, end - self.kernel_size + 1 : end]
            self._offset -= count
        self.panel = None
        return True


def _verification_cache(model):
    return tuple(
        _VerificationConv(c.kernel_size) if isinstance(c, ConvCache) else c
        for c in model.make_cache()
    )


def generate_dspark(bundle, prompt, drafter=None, *, images=(), max_tokens=128, draft_tokens=4):
    """Greedy B=1 generation. Pass None for the matching plain target baseline."""
    from mlx_one.vision.generation import _media_kwargs

    if (
        bundle.architecture not in SIDECARS
        or type(draft_tokens) is not int
        or type(max_tokens) is not int
        or not 1 <= draft_tokens < BLOCK_SIZE
        or max_tokens < 1
    ):
        raise ValueError("expected LFM3, 1..8 draft tokens and a positive generation limit")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("DSpark requires a non-empty prompt")
    if drafter is not None and drafter.target_architecture != bundle.architecture:
        raise ValueError("DSpark sidecar does not match the target family")
    model = bundle.model
    language = getattr(model, "language_model", model)
    media = {}
    if bundle.architecture == "lfm3_vl":
        prepared = bundle.processor.prepare(prompt, images)
        ids = prepared.input_ids
        media = _media_kwargs(prepared)
    else:
        if images:
            raise ValueError("images require LFM3-VL")
        from mlx_one.text.prompts import completion_token_ids

        ids = mx.array([completion_token_ids(bundle, prompt)], dtype=mx.int32)
    if not ids.shape[1] or ids.shape[1] + max_tokens > bundle.context_length:
        raise ValueError("empty prompt or LFM3 context limit exceeded")
    if drafter is not None and ids.shape[1] + max_tokens > 128000:
        raise ValueError("DSpark context limit exceeded")
    taps = drafter.taps if drafter is not None else ()
    cache = _verification_cache(model) if drafter is not None else model.make_cache()
    draft_cache = [KVCache() for _ in drafter.layers] if drafter is not None else []
    started = perf_counter()
    out = model(ids, cache=cache, taps=taps, logits_mode=LogitsMode.LAST_ONLY, **media)
    anchor = int(mx.argmax(out.logits[0, -1]).item())
    # Clear prompt-only references before block verification.
    for entry in cache:
        if isinstance(entry, _VerificationConv):
            entry.panel = None
    prefill = perf_counter() - started
    generated = []
    accepted = drafted = rounds = 0
    while len(generated) < max_tokens and anchor not in bundle.eos_token_ids:
        generated.append(anchor)
        remaining = max_tokens - len(generated)
        if not remaining:
            break
        if drafter is None or remaining == 1:
            out = language(mx.array([[anchor]]), cache=cache, logits_mode=LogitsMode.LAST_ONLY)
            anchor = int(mx.argmax(out.logits[0, -1]).item())
            continue
        proposal = drafter.propose(
            language.model.embed_tokens,
            out.hidden_states,
            anchor,
            draft_cache,
            min(remaining - 1, draft_tokens),
        )
        panel = mx.concatenate([mx.array([[anchor]]), proposal], axis=1)
        checked = language(panel, cache=cache, taps=taps, logits_mode=LogitsMode.ALL)
        predictions = mx.argmax(checked.logits[0], axis=-1)
        matches = mx.cumprod((predictions[:-1] == proposal[0]).astype(mx.int32))
        # Transfer once for both acceptance and correction, even on complete rejection.
        decision = mx.concatenate([mx.sum(matches)[None], predictions.astype(mx.int32)]).tolist()
        keep = decision[0]
        drafted += proposal.shape[1]
        accepted += keep
        rounds += 1
        for token in decision[1 : keep + 1]:
            if token in bundle.eos_token_ids:
                return _result(bundle, generated, drafted, accepted, rounds, prefill, started)
            generated.append(token)
        anchor = decision[keep + 1]
        reject = proposal.shape[1] - keep
        for entry in cache:
            if not entry.trim(reject):
                raise RuntimeError("LFM3 verification requires reversible caches")
        # Anchor and accepted prefix are committed, the correction is still pending.
        out = checked
        out.hidden_states = tuple(t[:, : keep + 1] for t in checked.hidden_states)
    return _result(bundle, generated, drafted, accepted, rounds, prefill, started)


def _result(bundle, generated, drafted, accepted, rounds, prefill, started):
    elapsed = perf_counter() - started - prefill
    return DSparkResult(
        bundle.tokenizer.decode(generated),
        tuple(generated),
        drafted,
        accepted,
        rounds,
        prefill,
        elapsed,
    )
