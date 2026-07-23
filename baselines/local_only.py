"""Baseline: train a LoRA adapter using only ONE client's local data, with
no federation at all. Comparison point for "how much does federation
actually buy a client" -- run once per client_id and compare its
perplexity/val_loss against the same client's numbers inside a federated
run (see round_client_metrics.csv from feddomain.server.orchestrator).

Usage:
    python -m baselines.local_only --config configs/experiments/smoke.yaml
    python -m baselines.local_only --config configs/experiments/smoke.yaml --client-id client_low
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from feddomain.client.trainer import local_fit
from feddomain.common import set_all_seeds
from feddomain.config import ExperimentConfig, load_config, save_resolved_config
from feddomain.data.domain_partition import build_federated_dataset
from feddomain.evaluation.model_metrics import corpus_perplexity
from feddomain.lora_core import apply_lora, get_lora_arrays, load_base_model, load_tokenizer, uses_conv1d


def run_local_only(cfg: ExperimentConfig, client_id: str) -> dict:
    set_all_seeds(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_modules = cfg.resolved_target_modules()
    fan_in_fan_out = uses_conv1d(cfg.model.name)

    fed_data = build_federated_dataset(
        num_clients=cfg.num_clients,
        partition=cfg.data.partition,
        alpha=cfg.data.dirichlet_alpha,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.seed,
        max_samples=cfg.data.max_samples,
    )
    client_ids = [c.id for c in cfg.clients]
    idx = client_ids.index(client_id)
    shard = fed_data[f"client_{idx}"]
    profile = next(c for c in cfg.clients if c.id == client_id)
    rank = max(profile.lora_rank_candidates)

    tokenizer = load_tokenizer(cfg.model.name)
    base_model = load_base_model(cfg.model.name, device, dtype=cfg.model.dtype)
    init_model = apply_lora(base_model, rank, cfg.lora.alpha, cfg.lora.dropout, target_modules, fan_in_fan_out)
    incoming_arrays = get_lora_arrays(init_model)
    base_model = init_model.unload()

    # Same total local-epoch budget a federated client would get across every
    # round it participates in, so the comparison isn't skewed by giving the
    # local-only run more (or less) total gradient steps than federation would.
    total_epochs = cfg.federation.num_rounds * cfg.federation.local_epochs

    fit_result, model = local_fit(
        base_model=base_model,
        tokenizer=tokenizer,
        train_samples=shard["train"],
        val_samples=shard["val"],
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
    eval_metrics = corpus_perplexity(model, tokenizer, shard["val"], device, cfg.model.max_seq_length)

    out_dir = Path(cfg.output_dir) / f"{cfg.experiment_name}_local_only_{client_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, out_dir / "config.resolved.yaml")
    result = {
        "client_id": client_id,
        "domain": shard["domain"],
        "rank": rank,
        "num_examples": fit_result.num_examples,
        "train_loss": fit_result.train_loss,
        "val_loss": fit_result.val_loss,
        "perplexity": eval_metrics["perplexity"],
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--client-id", default=None, help="If omitted, runs local-only for every client in the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ids = [args.client_id] if args.client_id else [c.id for c in cfg.clients]
    for cid in ids:
        result = run_local_only(cfg, cid)
        print(f"{cid} ({result['domain']}, rank={result['rank']}): perplexity={result['perplexity']:.3f}")


if __name__ == "__main__":
    main()
