"""Pure-numpy tests for the heterogeneous-rank LoRA aggregation math.

No torch/transformers/peft/flwr import needed here -- this is the part of
the platform where a silent scaling bug would be hardest to notice later
(the loss would just look "a bit worse"), so it gets a numeric proof.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddomain.lora_core import (
    delta_w_to_lora_pair,
    reconstruct_delta_w,
    scale_lora_pair,
    svd_factor_delta_w,
)


def test_full_rank_roundtrip_is_exact():
    rng = np.random.default_rng(0)
    delta_w = rng.normal(size=(12, 8))
    full_rank = min(delta_w.shape)
    alpha = 16.0

    a, b = delta_w_to_lora_pair(delta_w, rank=full_rank, alpha=alpha)
    recon = reconstruct_delta_w(a, b, alpha=alpha, rank=full_rank)

    assert recon.shape == delta_w.shape
    np.testing.assert_allclose(recon, delta_w, atol=1e-5)


def test_truncated_rank_matches_best_rank_k_approximation():
    rng = np.random.default_rng(1)
    delta_w = rng.normal(size=(20, 15))
    alpha = 16.0
    k = 5

    a, b = delta_w_to_lora_pair(delta_w, rank=k, alpha=alpha)
    recon = reconstruct_delta_w(a, b, alpha=alpha, rank=k)

    # Eckart-Young: the best rank-k approximation error equals the tail
    # singular values; our reconstruction must match that optimum exactly,
    # not just "be smaller than the full matrix".
    u, s, vt = np.linalg.svd(delta_w, full_matrices=False)
    best_rank_k = (u[:, :k] * s[:k]) @ vt[:k, :]
    np.testing.assert_allclose(recon, best_rank_k, atol=1e-5)


def test_truncating_a_global_rank_to_a_lower_client_rank_is_self_consistent():
    """This is the operation the server performs when a low-resource client
    (rank r_i) receives a slice of the rank-R global adapter: the truncated
    slice, used on its own with a LoRA layer configured at rank r_i, must
    reconstruct the best rank-r_i approximation of the *original* delta_w --
    not some rank-R-scaled variant of it."""
    rng = np.random.default_rng(2)
    delta_w = rng.normal(size=(16, 16))
    alpha = 16.0
    global_rank = 8
    client_rank = 3

    a_raw, b_raw = svd_factor_delta_w(delta_w, max_rank=global_rank)
    a_client, b_client = scale_lora_pair(a_raw, b_raw, rank=client_rank, alpha=alpha)
    recon_client = reconstruct_delta_w(a_client, b_client, alpha=alpha, rank=client_rank)

    u, s, vt = np.linalg.svd(delta_w, full_matrices=False)
    best_rank_client = (u[:, :client_rank] * s[:client_rank]) @ vt[:client_rank, :]
    np.testing.assert_allclose(recon_client, best_rank_client, atol=1e-4)


def test_scale_lora_pair_rejects_rank_above_available_components():
    a_raw = np.zeros((4, 10))
    b_raw = np.zeros((6, 4))
    with pytest.raises(ValueError):
        scale_lora_pair(a_raw, b_raw, rank=5, alpha=16.0)
