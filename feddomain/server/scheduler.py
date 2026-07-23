"""Resource-aware client selection and per-round rank/epoch assignment (RQ1 + RQ3).

Two client-selection strategies:

- ``random`` -- the FedAvg default: sample ``fraction_fit`` of clients
  uniformly at random each round.
- ``resource_aware`` -- score every client by data volume, inverse of how
  often it has already participated (so a handful of fast/high-bandwidth
  clients can't monopolise every round), and compute speed, then take the
  top ``fraction_fit``.

Either way, the *rank and local-epoch count actually assigned* to a
selected client is capped by what its resource profile can afford
(``resource_profile.feasible_rank`` / ``feasible_epochs``) -- this is the
RQ1 answer: resource-aware configuration, not just resource-aware
selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..client.resource_profile import feasible_epochs, feasible_rank
from ..config import ClientProfile

SELECTION_STRATEGIES = ("random", "resource_aware")


@dataclass
class SelectionResult:
    selected_ids: list[str]
    assigned_rank: dict[str, int]
    assigned_epochs: dict[str, int]


def _resource_aware_score(profile: ClientProfile, data_size: int, participation_count: int) -> float:
    data_term = np.log1p(max(data_size, 0))
    fairness_term = 1.0 / (1.0 + participation_count)
    speed_term = max(profile.compute_score, 1e-3)
    return float(data_term * fairness_term * speed_term)


def select_clients(
    profiles: list[ClientProfile],
    data_sizes: dict[str, int],
    participation_counts: dict[str, int],
    fraction_fit: float,
    requested_rank: int,
    requested_epochs: int,
    strategy: str,
    seed: int,
    round_num: int,
) -> SelectionResult:
    if strategy not in SELECTION_STRATEGIES:
        raise ValueError(f"unknown client_selection strategy {strategy!r}, choose from {SELECTION_STRATEGIES}")
    if not profiles:
        raise ValueError("select_clients() called with no client profiles")

    n_select = max(1, round(fraction_fit * len(profiles)))
    rng = np.random.default_rng(seed + round_num)

    if strategy == "random":
        idx = rng.choice(len(profiles), size=n_select, replace=False)
        chosen = [profiles[i] for i in idx]
    else:
        scored = sorted(
            profiles,
            key=lambda p: _resource_aware_score(p, data_sizes.get(p.id, 0), participation_counts.get(p.id, 0)),
            reverse=True,
        )
        chosen = scored[:n_select]

    assigned_rank = {p.id: feasible_rank(p, requested_rank) for p in chosen}
    assigned_epochs = {p.id: feasible_epochs(p, requested_epochs) for p in chosen}
    return SelectionResult(
        selected_ids=[p.id for p in chosen],
        assigned_rank=assigned_rank,
        assigned_epochs=assigned_epochs,
    )
