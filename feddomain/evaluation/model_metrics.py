"""Utility (effect) metrics: token-weighted validation loss and perplexity,
computed per client or on a global held-out set. Reuses the generic,
already-tested NLL scorer from lora_privacy_audit (works for any
AutoModelForCausalLM + tokenizer, not tied to WikiText-2)."""

from __future__ import annotations

import math

from lora_privacy_audit.scoring import score_texts

from ..data.domain_partition import Sample


def corpus_perplexity(
    model, tokenizer, samples: list[Sample], device: str, max_length: int, batch_size: int = 8
) -> dict:
    if not samples:
        return {"perplexity": float("nan"), "mean_nll": float("nan"), "num_samples": 0, "num_tokens": 0}
    scores = score_texts(
        model,
        tokenizer,
        texts=[s.text for s in samples],
        sample_ids=[s.sample_id for s in samples],
        split="eval",
        device=device,
        max_length=max_length,
        batch_size=batch_size,
    )
    total_nll = sum(s.total_nll for s in scores)
    total_tokens = sum(s.num_tokens for s in scores)
    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "perplexity": math.exp(mean_nll) if total_tokens else float("nan"),
        "mean_nll": mean_nll,
        "num_samples": len(samples),
        "num_tokens": total_tokens,
    }
