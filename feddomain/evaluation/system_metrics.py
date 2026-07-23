"""Round-by-round system-cost bookkeeping: communication bytes, wall-clock
time, and (when CUDA is available) peak GPU memory -- the efficiency half
of the platform's utility / efficiency / privacy evaluation triad."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class RoundClientMetrics:
    round: int
    client_id: str
    domain: str
    rank: int
    local_epochs: int
    num_examples: int
    train_loss: float
    val_loss: float | None
    train_time_s: float
    comm_time_s: float
    round_time_s: float
    upload_bytes: int
    download_bytes: int
    peak_gpu_mem_mb: float | None = None


@dataclass
class RoundSummary:
    round: int
    strategy: str
    selected_clients: str  # comma-joined, kept flat for a one-row-per-round CSV
    num_selected: int
    total_upload_bytes: int
    total_download_bytes: int
    wall_clock_s: float
    global_val_perplexity: float | None = None
    global_val_mean_nll: float | None = None


class MetricsLogger:
    """Accumulates dataclass rows in memory and writes CSV/JSON on demand --
    experiments here run at most a few dozen rounds x clients, so there is
    no need for incremental disk writes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rows: list[dict] = []

    def log(self, row) -> None:
        self._rows.append(asdict(row))

    def flush_csv(self) -> None:
        if not self._rows:
            return
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self._rows[0].keys()))
            writer.writeheader()
            writer.writerows(self._rows)

    def flush_json(self, path: str | Path | None = None) -> None:
        out_path = Path(path) if path else self.path.with_suffix(".json")
        out_path.write_text(json.dumps(self._rows, indent=2), encoding="utf-8")


def peak_gpu_mem_mb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024**2)


def reset_gpu_mem_stats() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
