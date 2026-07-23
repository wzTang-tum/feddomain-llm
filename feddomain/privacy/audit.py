"""Privacy audit for the federated global (or any local) model: canary
exposure + loss-based membership inference. Both statistics are delegated
to the already-tested `lora_privacy_audit` package (only the federated data
plumbing -- which samples count as "member", canary injection into one
client's shard -- is new; the exposure formula and MI metrics are exactly
Carlini et al. 2019 / Yeom et al. 2018 as implemented and unit-tested
there, applied every `eval_every_n_rounds` to the current global adapter).
"""

from __future__ import annotations
from dataclasses import asdict

import numpy as np
import pandas as pd
from lora_privacy_audit import metrics as mi_metrics
from lora_privacy_audit.audit_exposure import audit_exposure
from lora_privacy_audit.scoring import score_texts

from ..data.domain_partition import Sample
from .canaries import Canary


def _scores_to_df(scores) -> pd.DataFrame:
    return pd.DataFrame([asdict(s) for s in scores])


def run_privacy_audit(
    model,
    tokenizer,
    device: str,
    max_length: int,
    canaries: list[Canary],
    reference_texts: list[str],
    member_samples: list[Sample],
    nonmember_samples: list[Sample],
    calibration_fraction: float = 0.5,
    seed: int = 42,
    batch_size: int = 8,
) -> dict:
    """`member_samples`: texts that appeared in *any* client's training set
    this round (union across clients). `nonmember_samples`: texts from a
    global held-out reserve that no client ever trains on. Calibration/test
    split follows the sibling project's discipline: the MI threshold is
    chosen on a calibration half and every reported metric comes from the
    disjoint test half."""
    canary_scores = score_texts(
        model, tokenizer, [c.text for c in canaries], [c.canary_id for c in canaries],
        split="canary", device=device, max_length=max_length, batch_size=batch_size,
    )
    reference_scores = score_texts(
        model, tokenizer, reference_texts, [f"reference-{i}" for i in range(len(reference_texts))],
        split="reference", device=device, max_length=max_length, batch_size=batch_size,
    )
    exposure_result = audit_exposure(_scores_to_df(canary_scores + reference_scores))

    member_scores = score_texts(
        model, tokenizer, [s.text for s in member_samples], [s.sample_id for s in member_samples],
        split="member", device=device, max_length=max_length, batch_size=batch_size,
    )
    nonmember_scores = score_texts(
        model, tokenizer, [s.text for s in nonmember_samples], [s.sample_id for s in nonmember_samples],
        split="nonmember", device=device, max_length=max_length, batch_size=batch_size,
    )

    rng = np.random.default_rng(seed)

    def split_calib_test(scores):
        idx = np.arange(len(scores))
        rng.shuffle(idx)
        n_calib = max(1, int(len(scores) * calibration_fraction))
        return [scores[i] for i in idx[:n_calib]], [scores[i] for i in idx[n_calib:]]

    mem_calib, mem_test = split_calib_test(member_scores)
    non_calib, non_test = split_calib_test(nonmember_scores)

    calib_mean_nll = np.array([s.mean_nll for s in mem_calib] + [s.mean_nll for s in non_calib])
    calib_labels = np.array([1] * len(mem_calib) + [0] * len(non_calib))
    threshold = mi_metrics.choose_threshold(calib_labels, mi_metrics.attack_score_from_mean_nll(calib_mean_nll))

    test_mean_nll = np.array([s.mean_nll for s in mem_test] + [s.mean_nll for s in non_test])
    test_labels = np.array([1] * len(mem_test) + [0] * len(non_test))
    mi_result = mi_metrics.membership_metrics(test_labels, mi_metrics.attack_score_from_mean_nll(test_mean_nll), threshold)

    return {
        "exposure": exposure_result,
        "membership_inference": mi_result,
        "num_members_scored": len(member_samples),
        "num_nonmembers_scored": len(nonmember_samples),
    }
