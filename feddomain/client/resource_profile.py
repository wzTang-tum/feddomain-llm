"""Resource-heterogeneity emulation.

We don't have five physically different machines, so heterogeneity is
emulated the way the project write-up's "Heterogeneity Emulator" section
sanctions: clients run sequentially on the same GPU and we record their
*real* wall-clock local-training time, then add a *simulated* network delay
derived from a per-client bandwidth budget applied to the real adapter
payload size (in bytes, from ``lora_core.lora_bytes``).
"""

from __future__ import annotations

from ..config import ClientProfile


def feasible_rank(profile: ClientProfile, requested_rank: int) -> int:
    """Largest candidate rank <= requested_rank this client can afford;
    falls back to the smallest candidate if the request is below all of
    them (so every client can still participate at some rank)."""
    affordable = [r for r in profile.lora_rank_candidates if r <= requested_rank]
    return max(affordable) if affordable else min(profile.lora_rank_candidates)


def feasible_epochs(profile: ClientProfile, requested_epochs: int) -> int:
    affordable = [e for e in profile.local_epoch_candidates if e <= requested_epochs]
    return max(affordable) if affordable else min(profile.local_epoch_candidates)


def simulated_comm_time_s(payload_bytes: int, bandwidth_mbps: float) -> float:
    """Upload + download of a same-size payload over a symmetric link."""
    bandwidth_bytes_s = max(bandwidth_mbps, 0.1) * 1e6 / 8
    return 2 * payload_bytes / bandwidth_bytes_s


def estimate_round_time_s(measured_train_time_s: float, payload_bytes: int, profile: ClientProfile) -> float:
    return measured_train_time_s + simulated_comm_time_s(payload_bytes, profile.bandwidth_mbps)


def within_deadline(round_time_s: float, profile: ClientProfile) -> bool:
    return round_time_s <= profile.max_round_time_s
