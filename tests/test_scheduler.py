from __future__ import annotations

import pytest

from feddomain.config import ClientProfile
from feddomain.server.scheduler import select_clients


def _profile(cid, compute_score=1.0, rank_candidates=(2, 4, 8), epoch_candidates=(1, 2)):
    return ClientProfile(
        id=cid,
        gpu_memory_gb=8.0,
        compute_score=compute_score,
        bandwidth_mbps=50.0,
        max_round_time_s=300.0,
        lora_rank_candidates=list(rank_candidates),
        local_epoch_candidates=list(epoch_candidates),
    )


def test_select_clients_random_respects_fraction_fit():
    profiles = [_profile(f"c{i}") for i in range(10)]
    result = select_clients(
        profiles, data_sizes={}, participation_counts={}, fraction_fit=0.3,
        requested_rank=8, requested_epochs=1, strategy="random", seed=0, round_num=1,
    )
    assert len(result.selected_ids) == 3


def test_select_clients_resource_aware_prefers_more_data_and_faster_clients():
    profiles = [_profile("slow", compute_score=0.1), _profile("fast", compute_score=1.0)]
    data_sizes = {"slow": 10, "fast": 10}
    result = select_clients(
        profiles, data_sizes=data_sizes, participation_counts={"slow": 0, "fast": 0}, fraction_fit=0.5,
        requested_rank=8, requested_epochs=1, strategy="resource_aware", seed=0, round_num=1,
    )
    assert result.selected_ids == ["fast"]


def test_select_clients_resource_aware_avoids_monopolisation_via_fairness_term():
    """Equal compute/data, but one client has already participated many
    times -- the fresher client should win the tie-break."""
    profiles = [_profile("veteran"), _profile("newcomer")]
    data_sizes = {"veteran": 50, "newcomer": 50}
    participation = {"veteran": 20, "newcomer": 0}
    result = select_clients(
        profiles, data_sizes=data_sizes, participation_counts=participation, fraction_fit=0.5,
        requested_rank=8, requested_epochs=1, strategy="resource_aware", seed=0, round_num=1,
    )
    assert result.selected_ids == ["newcomer"]


def test_assigned_rank_and_epochs_are_capped_by_client_capability():
    profiles = [_profile("small", rank_candidates=(2, 4), epoch_candidates=(1,))]
    result = select_clients(
        profiles, data_sizes={"small": 10}, participation_counts={"small": 0}, fraction_fit=1.0,
        requested_rank=16, requested_epochs=5, strategy="random", seed=0, round_num=1,
    )
    assert result.assigned_rank["small"] == 4  # largest candidate <= requested, capped below 16
    assert result.assigned_epochs["small"] == 1


def test_select_clients_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        select_clients(
            [_profile("a")], data_sizes={}, participation_counts={}, fraction_fit=1.0,
            requested_rank=4, requested_epochs=1, strategy="not_a_strategy", seed=0, round_num=1,
        )


def test_select_clients_rejects_empty_profile_list():
    with pytest.raises(ValueError):
        select_clients(
            [], data_sizes={}, participation_counts={}, fraction_fit=1.0,
            requested_rank=4, requested_epochs=1, strategy="random", seed=0, round_num=1,
        )
