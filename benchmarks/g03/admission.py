"""Backend-free, shared warm/cold campaign admission. No prompt substitution."""


def admit(context, context_limit, vocab_size, resident_bytes, budget_bytes=8 * 1024**3):
    if context <= 0 or min(context_limit, vocab_size, budget_bytes) <= 0 or resident_bytes < 0:
        raise ValueError("invalid admission dimensions")
    minimum = context * vocab_size * 4 + resident_bytes
    reason = None
    if context + 16 > context_limit:
        reason = "model_context_limit"
    elif minimum > budget_bytes:
        reason = "8GiB_working_budget"
    return dict(
        context=context,
        admitted=reason is None,
        reason=reason,
        minimum_estimated_bytes=minimum,
        budget_bytes=budget_bytes,
        estimate_scope="resident MLX allocation plus full FP32 prefill logits; lower bound",
    )
