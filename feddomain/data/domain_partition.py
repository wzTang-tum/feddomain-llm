"""Domain-aware and non-IID data partitioning for federated clients.

Uses databricks-dolly-15k as the base pool: it ships a ``category`` field
(open_qa, closed_qa, information_extraction, summarization, creative_writing,
classification, brainstorming, general_qa) that we treat as a proxy for
"domain" -- the same role the proposal's Legal-QA / Contracts / Case-Law
silos play -- without needing a bespoke multi-domain corpus for the MVP.
Swapping in a real multi-domain corpus later only means writing a new
``load_*`` function; ``partition_by_domain`` / ``partition_dirichlet`` /
``partition_iid`` only depend on the generic ``Sample`` shape below.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..common import rng_for

DOLLY_CATEGORIES = (
    "open_qa",
    "closed_qa",
    "information_extraction",
    "summarization",
    "creative_writing",
    "classification",
    "brainstorming",
    "general_qa",
)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    text: str
    category: str


def format_dolly_example(instruction: str, context: str, response: str) -> str:
    if context:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Context:\n{context}\n\n"
            f"### Response:\n{response}"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"


def load_dolly(max_samples: int | None = None) -> list[Sample]:
    """Load databricks-dolly-15k and format each row as one causal-LM text."""
    from datasets import load_dataset

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    samples = []
    for i, row in enumerate(ds):
        text = format_dolly_example(row["instruction"], row.get("context") or "", row["response"])
        samples.append(Sample(sample_id=f"dolly-{i}", text=text, category=row["category"]))
    return samples


def dominant_category(samples: list[Sample]) -> str:
    if not samples:
        return "empty"
    return Counter(s.category for s in samples).most_common(1)[0][0]


def partition_by_domain(
    samples: list[Sample], num_clients: int, seed: int = 42
) -> tuple[dict[str, list[Sample]], dict[str, str]]:
    """One natural category per client -- a pure domain silo per client.

    Requires ``num_clients <= number of distinct categories``; use
    ``partition_dirichlet`` for larger client counts or graded non-IID-ness.
    """
    by_cat: dict[str, list[Sample]] = {}
    for s in samples:
        by_cat.setdefault(s.category, []).append(s)

    categories = sorted(by_cat)
    if num_clients > len(categories):
        raise ValueError(
            f"num_clients={num_clients} exceeds available categories ({len(categories)}); "
            "use partition_dirichlet or partition_iid for larger client counts."
        )

    rng = rng_for(seed, "domain_partition")
    chosen_idx = rng.choice(len(categories), size=num_clients, replace=False)
    chosen = [categories[i] for i in chosen_idx]

    client_data = {f"client_{i}": by_cat[cat] for i, cat in enumerate(chosen)}
    domains = {f"client_{i}": cat for i, cat in enumerate(chosen)}
    return client_data, domains


def partition_dirichlet(
    samples: list[Sample], num_clients: int, alpha: float = 0.5, seed: int = 42
) -> tuple[dict[str, list[Sample]], dict[str, str]]:
    """Label-skew Dirichlet partition (Hsu et al. 2019 style): for each
    category, split its samples across clients with proportions drawn from
    Dir(alpha). Small alpha -> heavily skewed / non-IID; large alpha ->
    close to IID. Every client can end up with a mix of categories, unlike
    ``partition_by_domain``.
    """
    by_cat: dict[str, list[Sample]] = {}
    for s in samples:
        by_cat.setdefault(s.category, []).append(s)

    rng = rng_for(seed, "dirichlet_partition")
    client_data: dict[str, list[Sample]] = {f"client_{i}": [] for i in range(num_clients)}
    for cat, cat_samples in by_cat.items():
        cat_samples = list(cat_samples)
        rng.shuffle(cat_samples)
        proportions = rng.dirichlet([alpha] * num_clients)
        counts = (proportions * len(cat_samples)).astype(int)
        counts[-1] = max(0, len(cat_samples) - counts[:-1].sum())
        idx = 0
        for i in range(num_clients):
            client_data[f"client_{i}"].extend(cat_samples[idx : idx + counts[i]])
            idx += counts[i]

    domains = {cid: dominant_category(data) for cid, data in client_data.items()}
    return client_data, domains


def partition_iid(
    samples: list[Sample], num_clients: int, seed: int = 42
) -> tuple[dict[str, list[Sample]], dict[str, str]]:
    """Uniform random split, ignoring category -- the IID control condition."""
    rng = rng_for(seed, "iid_partition")
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    shards = np.array_split(np.array(idx), num_clients)
    client_data = {f"client_{i}": [samples[j] for j in shard] for i, shard in enumerate(shards)}
    domains = {cid: "mixed" for cid in client_data}
    return client_data, domains


def train_val_split(
    samples: list[Sample], val_fraction: float, seed: int, client_id: str
) -> tuple[list[Sample], list[Sample]]:
    """Deterministic per-client train/val split, seeded independently per
    client so re-running with a different client count doesn't reshuffle
    every other client's split."""
    if len(samples) < 2:
        return list(samples), []
    rng = rng_for(seed, f"val_split::{client_id}")
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(samples) * val_fraction)))
    n_val = min(n_val, len(samples) - 1)
    val_idx = set(idx[:n_val])
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [s for i, s in enumerate(samples) if i in val_idx]
    return train, val


PARTITIONERS = {
    "domain": partition_by_domain,
    "dirichlet": partition_dirichlet,
    "iid": partition_iid,
}


def build_federated_dataset(
    num_clients: int,
    partition: str = "domain",
    alpha: float = 0.5,
    val_fraction: float = 0.1,
    seed: int = 42,
    max_samples: int | None = None,
) -> dict[str, dict]:
    """End-to-end: load Dolly, partition into clients, split each into
    train/val. Returns ``{client_id: {"train": [...], "val": [...], "domain": str}}``.
    """
    samples = load_dolly(max_samples=max_samples)
    if partition == "dirichlet":
        client_raw, domains = partition_dirichlet(samples, num_clients, alpha=alpha, seed=seed)
    elif partition == "iid":
        client_raw, domains = partition_iid(samples, num_clients, seed=seed)
    elif partition == "domain":
        client_raw, domains = partition_by_domain(samples, num_clients, seed=seed)
    else:
        raise ValueError(f"unknown partition strategy: {partition!r}")

    out = {}
    for cid, data in client_raw.items():
        train, val = train_val_split(data, val_fraction, seed, cid)
        out[cid] = {"train": train, "val": val, "domain": domains[cid], "num_samples": len(data)}
    return out
