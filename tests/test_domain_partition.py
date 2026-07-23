from __future__ import annotations

import pytest

from feddomain.data.domain_partition import (
    Sample,
    dominant_category,
    partition_by_domain,
    partition_dirichlet,
    partition_iid,
    train_val_split,
)


def _make_samples(n_per_category: int, categories: tuple[str, ...]) -> list[Sample]:
    out = []
    for cat in categories:
        for i in range(n_per_category):
            out.append(Sample(sample_id=f"{cat}-{i}", text=f"text {cat} {i}", category=cat))
    return out


CATS = ("open_qa", "summarization", "creative_writing", "classification")


def test_partition_iid_covers_every_sample_exactly_once():
    samples = _make_samples(20, CATS)
    client_data, domains = partition_iid(samples, num_clients=5, seed=1)

    all_ids = [s.sample_id for shard in client_data.values() for s in shard]
    assert sorted(all_ids) == sorted(s.sample_id for s in samples)
    assert len(client_data) == 5
    assert all(d == "mixed" for d in domains.values())


def test_partition_dirichlet_covers_every_sample_exactly_once():
    samples = _make_samples(50, CATS)
    client_data, domains = partition_dirichlet(samples, num_clients=6, alpha=0.5, seed=3)

    all_ids = [s.sample_id for shard in client_data.values() for s in shard]
    assert sorted(all_ids) == sorted(s.sample_id for s in samples)
    assert len(client_data) == 6


def test_partition_dirichlet_low_alpha_is_more_skewed_than_high_alpha():
    """Sanity check on the non-IID knob itself: a small alpha should produce
    a more unequal split of any single category across clients than a large
    alpha (measured by the standard deviation of per-client counts)."""
    samples = _make_samples(200, CATS)
    low_alpha, _ = partition_dirichlet(samples, num_clients=5, alpha=0.05, seed=7)
    high_alpha, _ = partition_dirichlet(samples, num_clients=5, alpha=100.0, seed=7)

    def std_of_sizes(client_data):
        import numpy as np

        sizes = [len(v) for v in client_data.values()]
        return float(np.std(sizes))

    assert std_of_sizes(low_alpha) > std_of_sizes(high_alpha)


def test_partition_by_domain_gives_one_pure_category_per_client():
    samples = _make_samples(10, CATS)
    client_data, domains = partition_by_domain(samples, num_clients=3, seed=2)

    assert len(client_data) == 3
    for cid, shard in client_data.items():
        categories_present = {s.category for s in shard}
        assert categories_present == {domains[cid]}


def test_partition_by_domain_rejects_too_many_clients():
    samples = _make_samples(5, CATS)
    with pytest.raises(ValueError):
        partition_by_domain(samples, num_clients=len(CATS) + 1, seed=0)


def test_train_val_split_covers_every_sample_exactly_once_and_is_deterministic():
    samples = _make_samples(30, ("open_qa",))
    train1, val1 = train_val_split(samples, val_fraction=0.2, seed=5, client_id="c0")
    train2, val2 = train_val_split(samples, val_fraction=0.2, seed=5, client_id="c0")

    assert [s.sample_id for s in train1] == [s.sample_id for s in train2]
    assert [s.sample_id for s in val1] == [s.sample_id for s in val2]
    assert sorted(s.sample_id for s in train1 + val1) == sorted(s.sample_id for s in samples)
    assert len(val1) == round(len(samples) * 0.2)


def test_train_val_split_different_clients_get_independent_shuffles():
    samples = _make_samples(30, ("open_qa",))
    _, val_a = train_val_split(samples, val_fraction=0.2, seed=5, client_id="client_a")
    _, val_b = train_val_split(samples, val_fraction=0.2, seed=5, client_id="client_b")
    assert {s.sample_id for s in val_a} != {s.sample_id for s in val_b}


def test_dominant_category_majority_vote():
    samples = _make_samples(3, ("open_qa",)) + _make_samples(1, ("summarization",))
    assert dominant_category(samples) == "open_qa"
    assert dominant_category([]) == "empty"
