"""Experiment configuration: one YAML file -> typed, validated dataclasses.

Mirrors the config discipline of the sibling lora-privacy-audit project
(reject unknown keys, save the *resolved* config next to results so a run
is traceable) but scoped to what this platform actually needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from pathlib import Path

import yaml

VALID_PARTITIONS = ("domain", "dirichlet", "iid")
VALID_STRATEGIES = ("fedavg_lora", "fedprox_lora", "zero_pad", "resource_aware_svd")
VALID_SELECTION = ("random", "resource_aware")


def _build(cls, data: dict, name: str):
    if data is None:
        data = {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown key(s) in {name}: {sorted(unknown)}; valid keys are {sorted(known)}")
    return cls(**data)


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: str = "float32"
    max_seq_length: int = 256
    target_modules: list[str] | None = None  # None -> auto-detect from `name`


@dataclass
class LoraConfig:
    alpha: float = 16.0
    dropout: float = 0.05
    global_rank: int = 8


@dataclass
class DataConfig:
    dataset: str = "dolly"
    partition: str = "domain"
    dirichlet_alpha: float = 0.5
    val_fraction: float = 0.15
    max_samples: int | None = None

    def __post_init__(self):
        if self.partition not in VALID_PARTITIONS:
            raise ValueError(f"data.partition must be one of {VALID_PARTITIONS}, got {self.partition!r}")
        if not (0 < self.val_fraction < 1):
            raise ValueError(f"data.val_fraction must be in (0, 1), got {self.val_fraction}")


@dataclass
class FederationConfig:
    num_rounds: int = 3
    strategy: str = "resource_aware_svd"
    fraction_fit: float = 1.0
    client_selection: str = "resource_aware"
    local_epochs: int = 1
    local_batch_size: int = 4
    learning_rate: float = 2e-4
    fedprox_mu: float = 0.01
    data_alpha: float = 1.0
    quality_beta: float = 0.0
    time_lambda: float = 0.0

    def __post_init__(self):
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(f"federation.strategy must be one of {VALID_STRATEGIES}, got {self.strategy!r}")
        if self.client_selection not in VALID_SELECTION:
            raise ValueError(f"federation.client_selection must be one of {VALID_SELECTION}")
        if not (0 < self.fraction_fit <= 1):
            raise ValueError(f"federation.fraction_fit must be in (0, 1], got {self.fraction_fit}")


@dataclass
class PrivacyConfig:
    enabled: bool = True
    num_canaries: int = 4
    canary_repeats: int = 8
    canary_client_ids: list[str] | None = None  # None -> round-robin across all clients
    num_reference_candidates: int = 200
    eval_every_n_rounds: int = 1


@dataclass
class ClientProfile:
    id: str
    gpu_memory_gb: float = 8.0
    compute_score: float = 1.0
    bandwidth_mbps: float = 50.0
    max_round_time_s: float = 300.0
    lora_rank_candidates: list[int] = field(default_factory=lambda: [2, 4, 8])
    local_epoch_candidates: list[int] = field(default_factory=lambda: [1, 2])


@dataclass
class ExperimentConfig:
    experiment_name: str = "baseline"
    seed: int = 42
    output_dir: str = "results"
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    data: DataConfig = field(default_factory=DataConfig)
    federation: FederationConfig = field(default_factory=FederationConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    clients: list[ClientProfile] = field(default_factory=list)

    @property
    def num_clients(self) -> int:
        return len(self.clients)

    def resolved_target_modules(self) -> list[str]:
        if self.model.target_modules:
            return list(self.model.target_modules)
        from .lora_core import default_target_modules

        return default_target_modules(self.model.name)


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    known_top = {f.name for f in fields(ExperimentConfig)}
    unknown_top = set(raw) - known_top
    if unknown_top:
        raise ValueError(f"unknown top-level key(s) in {path}: {sorted(unknown_top)}")

    clients_raw = raw.pop("clients", [])
    if not clients_raw:
        raise ValueError(f"{path}: 'clients' must list at least one client profile")
    clients = [_build(ClientProfile, c, f"clients[{i}]") for i, c in enumerate(clients_raw)]
    ids = [c.id for c in clients]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate client ids in {path}: {ids}")

    cfg = ExperimentConfig(
        experiment_name=raw.get("experiment_name", "baseline"),
        seed=raw.get("seed", 42),
        output_dir=raw.get("output_dir", "results"),
        model=_build(ModelConfig, raw.get("model"), "model"),
        lora=_build(LoraConfig, raw.get("lora"), "lora"),
        data=_build(DataConfig, raw.get("data"), "data"),
        federation=_build(FederationConfig, raw.get("federation"), "federation"),
        privacy=_build(PrivacyConfig, raw.get("privacy"), "privacy"),
        clients=clients,
    )

    for c in cfg.clients:
        for r in c.lora_rank_candidates:
            if r > cfg.lora.global_rank:
                raise ValueError(
                    f"client {c.id} lora_rank_candidates includes {r} > lora.global_rank={cfg.lora.global_rank}"
                )
    return cfg


def save_resolved_config(cfg: ExperimentConfig, path: str | Path) -> None:
    def to_plain(obj):
        if hasattr(obj, "__dataclass_fields__"):
            return {k: to_plain(v) for k, v in asdict(obj).items()}
        if isinstance(obj, list):
            return [to_plain(v) for v in obj]
        return obj

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(to_plain(cfg), sort_keys=False), encoding="utf-8")
