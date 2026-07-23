"""Aggregation strategies for (possibly heterogeneous-rank) LoRA updates.

Baselines vs. the proposed method (see project write-up section 5, RQ2):

- ``fedavg_lora`` / ``fedprox_lora`` -- require every participating client to
  train at the *same* rank (``global_rank``); the server just takes a
  weighted average of the raw A/B factors. This is standard FedAvg applied
  naively to adapter weights and is well known to be mathematically shaky
  for anything other than identical ranks (averaging low-rank factors is not
  the same as averaging the update matrices they represent).
- ``zero_pad`` -- the naive fix for heterogeneous ranks: zero-pad every
  client's (A, B) up to ``global_rank`` before averaging. Runs without
  error at mixed ranks but the result has no principled interpretation
  (the padded zero rows/cols are not "no information", they just dilute the
  average) -- kept as the textbook baseline to contrast against below.
- ``resource_aware_svd`` (proposed) -- reconstructs each client's dense
  update matrix, averages *those* (mathematically the correct operation),
  then re-compresses via truncated SVD. This is also the only strategy that
  can subsequently serve a principled lower-rank slice back to a
  low-resource client next round (see ``lora_core.scale_lora_pair``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..lora_core import reconstruct_delta_w, svd_factor_delta_w

LoraArrays = dict[str, tuple[np.ndarray, np.ndarray]]


@dataclass
class ClientUpdate:
    client_id: str
    rank: int
    num_examples: int
    round_time_s: float
    arrays: LoraArrays
    val_loss: float | None = None
    metadata: dict = field(default_factory=dict)


def compute_weights(
    updates: list[ClientUpdate],
    data_alpha: float = 1.0,
    quality_beta: float = 0.0,
    time_lambda: float = 0.0,
) -> dict[str, float]:
    """w_i \\propto n_i^data_alpha * q_i^quality_beta / (1 + time_lambda * t_i),
    normalised to sum to 1. q_i = exp(-val_loss) when val_loss is available
    and quality_beta > 0, else the quality term is a no-op (1.0)."""
    raw: dict[str, float] = {}
    for u in updates:
        n_term = max(u.num_examples, 1) ** data_alpha
        if quality_beta > 0 and u.val_loss is not None:
            q_term = float(np.exp(-u.val_loss)) ** quality_beta
        else:
            q_term = 1.0
        t_term = 1.0 / (1.0 + time_lambda * max(u.round_time_s, 0.0))
        raw[u.client_id] = float(n_term * q_term * t_term)
    total = sum(raw.values()) or 1.0
    return {k: v / total for k, v in raw.items()}


def zero_pad_aggregate(updates: list[ClientUpdate], weights: dict[str, float], global_rank: int) -> LoraArrays:
    module_names = sorted(updates[0].arrays)
    out: LoraArrays = {}
    for name in module_names:
        a_acc = b_acc = None
        for u in updates:
            a, b = u.arrays[name]
            if a.shape[0] > global_rank or b.shape[1] > global_rank:
                raise ValueError(f"client {u.client_id} rank {a.shape[0]} exceeds global_rank {global_rank}")
            w = weights[u.client_id]
            a_pad = np.zeros((global_rank, a.shape[1]), dtype=np.float64)
            a_pad[: a.shape[0], :] = a
            b_pad = np.zeros((b.shape[0], global_rank), dtype=np.float64)
            b_pad[:, : b.shape[1]] = b
            a_acc = a_pad * w if a_acc is None else a_acc + a_pad * w
            b_acc = b_pad * w if b_acc is None else b_acc + b_pad * w
        out[name] = (a_acc.astype(np.float32), b_acc.astype(np.float32))
    return out


def resource_aware_svd_aggregate(
    updates: list[ClientUpdate], weights: dict[str, float], global_rank: int, alpha: float
) -> LoraArrays:
    """Returns *raw* unscaled SVD factors per module (see
    ``lora_core.svd_factor_delta_w``) -- callers must run
    ``lora_core.scale_lora_pair(raw_a, raw_b, rank, alpha)`` per recipient
    client before sending, which is what makes per-client rank
    heterogeneity possible with this strategy."""
    module_names = sorted(updates[0].arrays)
    out: LoraArrays = {}
    for name in module_names:
        acc = None
        for u in updates:
            a, b = u.arrays[name]
            w = weights[u.client_id]
            delta = reconstruct_delta_w(a, b, alpha=alpha, rank=u.rank)
            acc = delta * w if acc is None else acc + delta * w
        out[name] = svd_factor_delta_w(acc, max_rank=global_rank)
    return out


STRATEGIES = ("fedavg_lora", "fedprox_lora", "zero_pad", "resource_aware_svd")


def aggregate(
    strategy: str,
    updates: list[ClientUpdate],
    global_rank: int,
    alpha: float,
    data_alpha: float = 1.0,
    quality_beta: float = 0.0,
    time_lambda: float = 0.0,
) -> tuple[LoraArrays, dict[str, float], bool]:
    """Returns (aggregated_arrays, weights_used, is_raw_svd_factors).

    ``is_raw_svd_factors=True`` only for ``resource_aware_svd``: the caller
    must scale before handing arrays to a client (see module docstring).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown aggregation strategy {strategy!r}, choose from {STRATEGIES}")
    if not updates:
        raise ValueError("aggregate() called with no client updates")

    weights = compute_weights(updates, data_alpha=data_alpha, quality_beta=quality_beta, time_lambda=time_lambda)

    if strategy in ("fedavg_lora", "fedprox_lora"):
        ranks = {u.rank for u in updates}
        if len(ranks) > 1:
            raise ValueError(
                f"{strategy} requires every participating client to train at the same rank, got {ranks}; "
                "use zero_pad or resource_aware_svd for heterogeneous client ranks"
            )
        arrays = zero_pad_aggregate(updates, weights, global_rank)
        return arrays, weights, False

    if strategy == "zero_pad":
        arrays = zero_pad_aggregate(updates, weights, global_rank)
        return arrays, weights, False

    arrays = resource_aware_svd_aggregate(updates, weights, global_rank, alpha)
    return arrays, weights, True
