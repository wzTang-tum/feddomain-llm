"""Model / LoRA plumbing shared by the client trainer and the server
aggregator. Deliberately framework-agnostic (no Flower here) so it can be
unit-tested with plain numpy and reused by both the in-process orchestrator
and the Flower adapter.

Two responsibilities live here:
1. Loading a base causal-LM + wrapping/unwrapping it with a PEFT LoRA
   adapter, and moving adapter weights in/out as plain numpy arrays.
2. The linear algebra behind heterogeneous-rank aggregation: turning a
   (A, B) LoRA pair into its dense update matrix and back via truncated
   SVD, so a rank-R server aggregate can be losslessly (up to truncation)
   handed out to clients at any rank <= R. See `scale_lora_pair`.
"""

from __future__ import annotations

import numpy as np

GPT2_FAMILY_PREFIXES = ("gpt2", "distilgpt2")


def uses_conv1d(model_name: str) -> bool:
    """GPT-2's attention projection (c_attn) is a transformers Conv1D
    (a transposed nn.Linear); PEFT needs fan_in_fan_out=True for those and
    False for standard nn.Linear-based models (Qwen2/Llama/Mistral family)."""
    name = model_name.lower()
    return any(name.startswith(p) or f"/{p}" in name for p in GPT2_FAMILY_PREFIXES)


def default_target_modules(model_name: str) -> list[str]:
    if uses_conv1d(model_name):
        return ["c_attn"]
    return ["q_proj", "v_proj"]


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        # Several small causal LMs (GPT-2 family) ship without a pad token;
        # padding positions are masked via attention_mask/labels=-100 so
        # reusing eos is safe (mirrors lora_privacy_audit.model.load_tokenizer).
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name: str, device: str, dtype: str = "float32"):
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    return model.to(device)


def apply_lora(model, rank: int, alpha: float, dropout: float, target_modules: list[str], fan_in_fan_out: bool):
    """Wrap a plain base model with a *fresh* (untrained) LoRA adapter at
    `rank`. Call `model.unload()` (if `model` is already a PeftModel) before
    re-wrapping at a different rank rather than mutating layers in place --
    simpler and version-robust across peft releases."""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=list(target_modules),
        fan_in_fan_out=fan_in_fan_out,
    )
    return get_peft_model(model, cfg)


def get_lora_arrays(model) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{module_path: (A (r, in), B (out, r))} for every LoRA-wrapped module,
    in a stable sorted order."""
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            a = module.lora_A["default"].weight.detach().cpu().numpy().copy()
            b = module.lora_B["default"].weight.detach().cpu().numpy().copy()
            arrays[name] = (a, b)
    return dict(sorted(arrays.items()))


def set_lora_arrays(model, arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Load A/B arrays into a model whose LoRA layers were already created
    at the matching rank (via `apply_lora(rank=...)`). Shapes are asserted
    rather than silently reshaped/truncated -- callers are responsible for
    creating the model at the right rank first."""
    import torch

    named = dict(model.named_modules())
    for name, (a, b) in arrays.items():
        if name not in named:
            raise KeyError(f"model has no module named {name!r}; target_modules mismatch?")
        module = named[name]
        a_t = module.lora_A["default"].weight
        b_t = module.lora_B["default"].weight
        if tuple(a_t.shape) != tuple(a.shape) or tuple(b_t.shape) != tuple(b.shape):
            raise ValueError(
                f"LoRA shape mismatch at {name}: model has A{tuple(a_t.shape)}/B{tuple(b_t.shape)}, "
                f"incoming A{a.shape}/B{b.shape}. Re-create with apply_lora(rank=...) matching "
                "the incoming arrays before calling set_lora_arrays."
            )
        with torch.no_grad():
            a_t.copy_(torch.tensor(a, device=a_t.device, dtype=a_t.dtype))
            b_t.copy_(torch.tensor(b, device=b_t.device, dtype=b_t.dtype))


def num_lora_params(arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(a.size + b.size for a, b in arrays.values())


def lora_bytes(arrays: dict[str, tuple[np.ndarray, np.ndarray]], bytes_per_param: int = 4) -> int:
    """Payload size of an adapter update, for communication-cost accounting."""
    return num_lora_params(arrays) * bytes_per_param


# --------------------------------------------------------------------------
# Heterogeneous-rank aggregation math (pure numpy, unit-testable without a
# GPU or even without transformers/peft installed).
# --------------------------------------------------------------------------


def reconstruct_delta_w(a: np.ndarray, b: np.ndarray, alpha: float, rank: int) -> np.ndarray:
    """Dense update matrix implied by a LoRA pair: (alpha/rank) * B @ A."""
    scaling = alpha / rank
    return scaling * (b.astype(np.float64) @ a.astype(np.float64))


def svd_factor_delta_w(delta_w: np.ndarray, max_rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Unscaled, importance-ordered SVD factors of `delta_w`, truncated to
    `max_rank` components: (sqrt(S) V^T, U sqrt(S)). NOT yet a valid LoRA
    pair on their own -- call `scale_lora_pair(..., rank, alpha)` for any
    rank <= max_rank to get runtime-correct (A, B) weights. Keeping the
    factors unscaled here is what makes truncating a rank-R global adapter
    down to a lower-resource client's rank r_i mathematically consistent
    (see scale_lora_pair's docstring)."""
    u, s, vt = np.linalg.svd(delta_w.astype(np.float64), full_matrices=False)
    r = min(max_rank, s.shape[0])
    sqrt_s = np.sqrt(np.clip(s[:r], a_min=0.0, a_max=None))
    b_raw = u[:, :r] * sqrt_s  # (out, r)
    a_raw = sqrt_s[:, None] * vt[:r, :]  # (r, in)
    return a_raw, b_raw


def scale_lora_pair(a_raw: np.ndarray, b_raw: np.ndarray, rank: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Take the first `rank` (already importance-ordered) raw SVD components
    and rescale them so that a LoRA layer configured with (r=rank,
    lora_alpha=alpha) reconstructs the corresponding truncated-SVD update
    exactly:

        (alpha / rank) * B @ A == U[:, :rank] @ diag(S[:rank]) @ V^T[:rank, :]

    Because rank appears in the runtime (alpha/rank) scaling, the correction
    factor sqrt(rank/alpha) must be recomputed per target rank -- you can't
    just slice a pre-scaled (A, B) pair and expect a different rank to stay
    correct, which is precisely the bug naive zero-padding sidesteps by
    never truncating (see aggregator.zero_pad_aggregate for that baseline).
    """
    if rank > a_raw.shape[0]:
        raise ValueError(f"requested rank {rank} exceeds available raw components {a_raw.shape[0]}")
    a = a_raw[:rank, :]
    b = b_raw[:, :rank]
    c = np.sqrt(rank / alpha)
    return (c * a).astype(np.float32), (c * b).astype(np.float32)


def materialize_for_rank(
    arrays: dict[str, tuple[np.ndarray, np.ndarray]], is_raw: bool, rank: int, alpha: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Turn a server-side global adapter state into concrete (A, B) weights
    ready to hand to a client at `rank`. When `is_raw` (the
    resource_aware_svd strategy, including its round-0 initial state -- see
    orchestrator), `arrays` holds unscaled SVD factors and every rank
    <= the factors' own rank is servable via `scale_lora_pair`. Otherwise
    `arrays` is already concrete at a single fixed rank (fedavg/zero_pad
    style) and `rank` must match it exactly."""
    if not is_raw:
        any_a, _ = next(iter(arrays.values()))
        if any_a.shape[0] != rank:
            raise ValueError(
                f"strategy stores a fixed-rank adapter (rank {any_a.shape[0]}); cannot serve rank {rank}. "
                "Only resource_aware_svd supports per-client rank heterogeneity."
            )
        return arrays
    return {name: scale_lora_pair(a_raw, b_raw, rank, alpha) for name, (a_raw, b_raw) in arrays.items()}


def delta_w_to_lora_pair(delta_w: np.ndarray, rank: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Convenience: one-shot SVD-decompose `delta_w` directly into a valid
    (A, B) LoRA pair at `rank`. Equivalent to
    `scale_lora_pair(*svd_factor_delta_w(delta_w, rank), rank, alpha)`."""
    a_raw, b_raw = svd_factor_delta_w(delta_w, rank)
    return scale_lora_pair(a_raw, b_raw, min(rank, a_raw.shape[0]), alpha)
