"""Baseline: centralized training on the union of all clients' data, as if
there were no federation and no data-sharing constraint at all. This is the
usual "upper bound" reference for utility -- at the cost of every client
handing over raw data, which is exactly what federation exists to avoid.
Its main purpose here is the utility/privacy trade-off question (RQ4): does
pooling raw data leak more under the same audit than the federated runs do?

Usage:
    python -m baselines.centralized --config configs/experiments/smoke.yaml
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from feddomain.client.trainer import local_fit
from feddomain.common import set_all_seeds
from feddomain.config import ExperimentConfig, load_config, save_resolved_config
from feddomain.data.domain_partition import build_federated_dataset
from feddomain.evaluation.model_metrics import corpus_perplexity
from feddomain.lora_core import apply_lora, get_lora_arrays, load_base_model, load_tokenizer, uses_conv1d
from feddomain.privacy.audit import run_privacy_audit
from feddomain.privacy.canaries import generate_canaries, generate_reference_candidates, inject_canaries


def run_centralized(cfg: ExperimentConfig, max_privacy_samples: int = 100) -> dict:
    set_all_seeds(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_modules = cfg.resolved_target_modules()
    fan_in_fan_out = uses_conv1d(cfg.model.name)
    rank = cfg.lora.global_rank

    fed_data = build_federated_dataset(
        num_clients=cfg.num_clients,
        partition=cfg.data.partition,
        alpha=cfg.data.dirichlet_alpha,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.seed,
        max_samples=cfg.data.max_samples,
    )
    client_ids = [c.id for c in cfg.clients]
    per_client_train = {}
    val_pool = []
    for i, cid in enumerate(client_ids):
        shard = fed_data[f"client_{i}"]
        per_client_train[cid] = shard["train"]
        val_pool.extend(shard["val"])

    canaries, reference_texts = [], []
    if cfg.privacy.enabled:
        target_ids = cfg.privacy.canary_client_ids or client_ids
        canaries = generate_canaries(cfg.privacy.num_canaries, target_ids, cfg.seed)
        per_client_train = inject_canaries(per_client_train, canaries, repeats=cfg.privacy.canary_repeats, seed=cfg.seed)
        reference_texts = generate_reference_candidates(
            cfg.privacy.num_reference_candidates, {c.secret for c in canaries}, cfg.seed
        )

    train_pool = [s for cid in client_ids for s in per_client_train[cid]]

    tokenizer = load_tokenizer(cfg.model.name)
    base_model = load_base_model(cfg.model.name, device, dtype=cfg.model.dtype)
    init_model = apply_lora(base_model, rank, cfg.lora.alpha, cfg.lora.dropout, target_modules, fan_in_fan_out)
    incoming_arrays = get_lora_arrays(init_model)
    base_model = init_model.unload()

    # Same total local-epoch budget the *sum* of all federated rounds would
    # spend, for a like-for-like utility comparison against the federated runs.
    total_epochs = cfg.federation.num_rounds * cfg.federation.local_epochs

    fit_result, model = local_fit(
        base_model=base_model,
        tokenizer=tokenizer,
        train_samples=train_pool,
        val_samples=val_pool,
        incoming_arrays=incoming_arrays,
        rank=rank,
        alpha=cfg.lora.alpha,
        dropout=cfg.lora.dropout,
        target_modules=target_modules,
        fan_in_fan_out=fan_in_fan_out,
        local_epochs=total_epochs,
        batch_size=cfg.federation.local_batch_size,
        learning_rate=cfg.federation.learning_rate,
        max_seq_length=cfg.model.max_seq_length,
        device=device,
    )
    eval_metrics = corpus_perplexity(model, tokenizer, val_pool, device, cfg.model.max_seq_length)

    privacy_result = None
    if cfg.privacy.enabled and canaries:
        member_pool = [s for s in train_pool if s.category != "canary"]
        nonmember_pool = list(val_pool)
        random.Random(cfg.seed).shuffle(member_pool)
        random.Random(cfg.seed + 1).shuffle(nonmember_pool)
        privacy_result = run_privacy_audit(
            model,
            tokenizer,
            device,
            cfg.model.max_seq_length,
            canaries,
            reference_texts,
            member_pool[:max_privacy_samples],
            nonmember_pool[:max_privacy_samples],
            seed=cfg.seed,
        )

    out_dir = Path(cfg.output_dir) / f"{cfg.experiment_name}_centralized"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, out_dir / "config.resolved.yaml")
    result = {
        "num_examples": fit_result.num_examples,
        "train_loss": fit_result.train_loss,
        "val_loss": fit_result.val_loss,
        "perplexity": eval_metrics["perplexity"],
        "privacy": privacy_result,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = run_centralized(cfg)
    print(f"centralized: perplexity={result['perplexity']:.3f} val_loss={result['val_loss']:.4f}")
    if result["privacy"]:
        mi = result["privacy"]["membership_inference"]
        print(f"  MI ROC-AUC={mi['roc_auc']:.3f}, mean canary exposure={result['privacy']['exposure']['mean_exposure']:.3f}")


if __name__ == "__main__":
    main()
