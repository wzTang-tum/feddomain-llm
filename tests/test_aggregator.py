from __future__ import annotations

import numpy as np
import pytest

from feddomain.lora_core import reconstruct_delta_w
from feddomain.server.aggregator import (
    ClientUpdate,
    aggregate,
    compute_weights,
    resource_aware_svd_aggregate,
    zero_pad_aggregate,
)

MODULE = "layer0.q_proj"


def _update(client_id: str, rank: int, num_examples: int, seed: int, val_loss=None, round_time_s=1.0) -> ClientUpdate:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(rank, 8)).astype(np.float32)
    b = rng.normal(size=(6, rank)).astype(np.float32)
    return ClientUpdate(
        client_id=client_id,
        rank=rank,
        num_examples=num_examples,
        round_time_s=round_time_s,
        arrays={MODULE: (a, b)},
        val_loss=val_loss,
    )


def test_compute_weights_uniform_when_all_terms_disabled():
    updates = [_update("a", 4, 100, 0), _update("b", 4, 10, 1)]
    weights = compute_weights(updates, data_alpha=0.0, quality_beta=0.0, time_lambda=0.0)
    assert weights["a"] == pytest.approx(weights["b"])
    assert sum(weights.values()) == pytest.approx(1.0)


def test_compute_weights_proportional_to_data_size():
    updates = [_update("a", 4, 300, 0), _update("b", 4, 100, 1)]
    weights = compute_weights(updates, data_alpha=1.0, quality_beta=0.0, time_lambda=0.0)
    assert weights["a"] == pytest.approx(0.75)
    assert weights["b"] == pytest.approx(0.25)


def test_compute_weights_penalizes_slow_clients():
    updates = [
        _update("fast", 4, 100, 0, round_time_s=1.0),
        _update("slow", 4, 100, 1, round_time_s=100.0),
    ]
    weights = compute_weights(updates, data_alpha=0.0, quality_beta=0.0, time_lambda=1.0)
    assert weights["fast"] > weights["slow"]


def test_zero_pad_aggregate_matches_hand_computed_weighted_average():
    a1 = np.ones((2, 3), dtype=np.float32)
    b1 = np.ones((4, 2), dtype=np.float32)
    a2 = np.full((2, 3), 3.0, dtype=np.float32)
    b2 = np.full((4, 2), 3.0, dtype=np.float32)
    updates = [
        ClientUpdate("a", rank=2, num_examples=1, round_time_s=1.0, arrays={MODULE: (a1, b1)}),
        ClientUpdate("b", rank=2, num_examples=3, round_time_s=1.0, arrays={MODULE: (a2, b2)}),
    ]
    weights = {"a": 0.25, "b": 0.75}
    out = zero_pad_aggregate(updates, weights, global_rank=2)
    a_out, b_out = out[MODULE]
    # 0.25*1 + 0.75*3 = 2.5 everywhere, no padding needed since both are rank 2
    np.testing.assert_allclose(a_out, np.full((2, 3), 2.5), atol=1e-6)
    np.testing.assert_allclose(b_out, np.full((4, 2), 2.5), atol=1e-6)


def test_zero_pad_aggregate_pads_lower_rank_clients_with_zeros():
    a_lo = np.ones((1, 3), dtype=np.float32)
    b_lo = np.ones((4, 1), dtype=np.float32)
    updates = [ClientUpdate("only", rank=1, num_examples=1, round_time_s=1.0, arrays={MODULE: (a_lo, b_lo)})]
    out = zero_pad_aggregate(updates, {"only": 1.0}, global_rank=3)
    a_out, b_out = out[MODULE]
    assert a_out.shape == (3, 3)
    assert b_out.shape == (4, 3)
    np.testing.assert_allclose(a_out[1:, :], 0.0)
    np.testing.assert_allclose(b_out[:, 1:], 0.0)
    np.testing.assert_allclose(a_out[0, :], 1.0)


def test_resource_aware_svd_aggregate_averages_in_dense_update_space():
    """The whole point of this strategy vs. zero-padding: the aggregate must
    equal the weighted average of the *reconstructed dense updates*, not
    some artifact of averaging raw low-rank factors."""
    alpha = 16.0
    rng = np.random.default_rng(0)
    a1 = rng.normal(size=(2, 5)).astype(np.float32)
    b1 = rng.normal(size=(6, 2)).astype(np.float32)
    a2 = rng.normal(size=(3, 5)).astype(np.float32)
    b2 = rng.normal(size=(6, 3)).astype(np.float32)
    updates = [
        ClientUpdate("a", rank=2, num_examples=1, round_time_s=1.0, arrays={MODULE: (a1, b1)}),
        ClientUpdate("b", rank=3, num_examples=1, round_time_s=1.0, arrays={MODULE: (a2, b2)}),
    ]
    weights = {"a": 0.5, "b": 0.5}
    out = resource_aware_svd_aggregate(updates, weights, global_rank=5, alpha=alpha)
    a_raw, b_raw = out[MODULE]

    expected_dense = 0.5 * reconstruct_delta_w(a1, b1, alpha, 2) + 0.5 * reconstruct_delta_w(a2, b2, alpha, 3)
    # a_raw/b_raw are *unscaled* SVD factors (see lora_core.svd_factor_delta_w):
    # their raw product, not reconstruct_delta_w's (alpha/rank)-scaled product,
    # recovers the aggregated dense update. global_rank=5 == min(6,5) means no
    # truncation happens, so this is lossless.
    np.testing.assert_allclose(b_raw @ a_raw, expected_dense, atol=1e-4)


def test_aggregate_rejects_heterogeneous_rank_for_fedavg():
    updates = [_update("a", 2, 10, 0), _update("b", 4, 10, 1)]
    with pytest.raises(ValueError):
        aggregate("fedavg_lora", updates, global_rank=4, alpha=16.0)


def test_aggregate_accepts_heterogeneous_rank_for_resource_aware_svd():
    updates = [_update("a", 2, 10, 0), _update("b", 4, 10, 1)]
    arrays, weights, is_raw = aggregate("resource_aware_svd", updates, global_rank=4, alpha=16.0)
    assert is_raw is True
    assert MODULE in arrays


def test_aggregate_unknown_strategy_raises():
    with pytest.raises(ValueError):
        aggregate("not_a_strategy", [_update("a", 2, 10, 0)], global_rank=2, alpha=16.0)
