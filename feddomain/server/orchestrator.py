"""In-process federated round loop.

This is deliberately Flower-free: clients run sequentially in one Python
process, which is reproducible and dependency-light (no Ray) and is what
the smoke tests / experiment sweeps actually execute. `feddomain.flower_app`
wraps the exact same `client_fit_round` / aggregation calls as a Flower
`NumPyClient` + `Strategy`, for anyone who wants real multi-process /
multi-machine execution -- the federated logic itself is not duplicated.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..client.resource_profile import simulated_comm_time_s
from ..client.trainer import local_fit
from ..common import set_all_seeds
from ..config import ExperimentConfig, save_resolved_config
from ..data.domain_partition import Sample, build_federated_dataset
from ..evaluation.model_metrics import corpus_perplexity
from ..evaluation.system_metrics import MetricsLogger, RoundClientMetrics, RoundSummary, peak_gpu_mem_mb, reset_gpu_mem_stats
from ..lora_core import (
    apply_lora,
    get_lora_arrays,
    load_base_model,
    load_tokenizer,
    lora_bytes,
    materialize_for_rank,
    set_lora_arrays,
    uses_conv1d,
)
from ..privacy.audit import run_privacy_audit
from ..privacy.canaries import generate_canaries, generate_reference_candidates, inject_canaries
from .aggregator import ClientUpdate, aggregate
from .scheduler import select_clients


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _init_global_arrays(cfg: ExperimentConfig, target_modules: list[str], fan_in_fan_out: bool):
    """Round-0 global adapter: one fresh PEFT init (random A, zero B) shared
    by every client, built on CPU so it never touches GPU memory. Treated as
    "raw SVD factors" under resource_aware_svd (B=0 makes the factor
    interpretation exact-ish and, more importantly, valid for training --
    see lora_core.materialize_for_rank), or as concrete rank-`global_rank`
    weights otherwise."""
    torch.manual_seed(cfg.seed)
    base = load_base_model(cfg.model.name, device="cpu", dtype=cfg.model.dtype)
    model = apply_lora(base, cfg.lora.global_rank, cfg.lora.alpha, cfg.lora.dropout, target_modules, fan_in_fan_out)
    arrays = get_lora_arrays(model)
    del base, model
    return arrays


def _build_eval_model(cfg: ExperimentConfig, target_modules, fan_in_fan_out, arrays_at_global_rank, device):
    base = load_base_model(cfg.model.name, device, dtype=cfg.model.dtype)
    model = apply_lora(base, cfg.lora.global_rank, cfg.lora.alpha, cfg.lora.dropout, target_modules, fan_in_fan_out)
    set_lora_arrays(model, arrays_at_global_rank)
    model.eval()
    return model


def run_experiment(cfg: ExperimentConfig, max_privacy_samples: int = 100) -> dict:
    set_all_seeds(cfg.seed)
    device = _device()
    out_dir = Path(cfg.output_dir) / cfg.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, out_dir / "config.resolved.yaml")

    is_raw = cfg.federation.strategy == "resource_aware_svd"
    target_modules = cfg.resolved_target_modules()
    fan_in_fan_out = uses_conv1d(cfg.model.name)

    # --- data ---------------------------------------------------------
    fed_data = build_federated_dataset(
        num_clients=cfg.num_clients,
        partition=cfg.data.partition,
        alpha=cfg.data.dirichlet_alpha,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.seed,
        max_samples=cfg.data.max_samples,
    )
    client_ids = [c.id for c in cfg.clients]
    profiles_by_id = {c.id: c for c in cfg.clients}
    train_data: dict[str, list[Sample]] = {}
    val_data: dict[str, list[Sample]] = {}
    domains: dict[str, str] = {}
    for i, cid in enumerate(client_ids):
        shard = fed_data[f"client_{i}"]
        train_data[cid] = shard["train"]
        val_data[cid] = shard["val"]
        domains[cid] = shard["domain"]

    # --- privacy: canaries injected before any training happens -------
    canaries, reference_texts = [], []
    if cfg.privacy.enabled:
        target_ids = cfg.privacy.canary_client_ids or client_ids
        canaries = generate_canaries(cfg.privacy.num_canaries, target_ids, cfg.seed)
        train_data = inject_canaries(train_data, canaries, repeats=cfg.privacy.canary_repeats, seed=cfg.seed)
        reference_texts = generate_reference_candidates(
            cfg.privacy.num_reference_candidates, {c.secret for c in canaries}, cfg.seed
        )

    # --- model / tokenizer ---------------------------------------------
    tokenizer = load_tokenizer(cfg.model.name)
    global_arrays = _init_global_arrays(cfg, target_modules, fan_in_fan_out)

    client_models: dict[str, object] = {}
    participation_counts = {cid: 0 for cid in client_ids}
    client_logger = MetricsLogger(out_dir / "round_client_metrics.csv")
    summary_logger = MetricsLogger(out_dir / "round_summary.csv")
    privacy_history: list[dict] = []

    for round_num in range(1, cfg.federation.num_rounds + 1):
        data_sizes = {cid: len(train_data[cid]) for cid in client_ids}
        selection = select_clients(
            profiles=cfg.clients,
            data_sizes=data_sizes,
            participation_counts=participation_counts,
            fraction_fit=cfg.federation.fraction_fit,
            requested_rank=cfg.lora.global_rank,
            requested_epochs=cfg.federation.local_epochs,
            strategy=cfg.federation.client_selection,
            seed=cfg.seed,
            round_num=round_num,
        )

        updates: list[ClientUpdate] = []
        total_up = total_down = 0
        round_start_wall = time.perf_counter()

        for cid in selection.selected_ids:
            rank_i = selection.assigned_rank[cid]
            epochs_i = selection.assigned_epochs[cid]
            profile = profiles_by_id[cid]

            send_arrays = materialize_for_rank(global_arrays, is_raw, rank_i, cfg.lora.alpha)
            download_bytes = lora_bytes(send_arrays)

            # Cached client models live on CPU between rounds and only visit
            # the GPU while it's their turn -- caching every client's full
            # base model on GPU simultaneously is what actually OOMs once the
            # base model is bigger than a few hundred MB (Qwen2.5-0.5B x 5
            # cached clients is ~10GB on a 6GB card even though each *single*
            # client's training comfortably fits).
            base_model = client_models.get(cid)
            if base_model is None:
                base_model = load_base_model(cfg.model.name, "cpu", dtype=cfg.model.dtype)

            reset_gpu_mem_stats()
            fit_result, updated_model = local_fit(
                base_model=base_model,
                tokenizer=tokenizer,
                train_samples=train_data[cid],
                val_samples=val_data[cid],
                incoming_arrays=send_arrays,
                rank=rank_i,
                alpha=cfg.lora.alpha,
                dropout=cfg.lora.dropout,
                target_modules=target_modules,
                fan_in_fan_out=fan_in_fan_out,
                local_epochs=epochs_i,
                batch_size=cfg.federation.local_batch_size,
                learning_rate=cfg.federation.learning_rate,
                max_seq_length=cfg.model.max_seq_length,
                device=device,
                fedprox_mu=cfg.federation.fedprox_mu if cfg.federation.strategy == "fedprox_lora" else 0.0,
            )
            client_models[cid] = updated_model.to("cpu")
            if device == "cuda":
                torch.cuda.empty_cache()
            participation_counts[cid] += 1

            upload_bytes = lora_bytes(fit_result.arrays)
            comm_time = simulated_comm_time_s(download_bytes + upload_bytes, profile.bandwidth_mbps)
            round_time = fit_result.train_time_s + comm_time
            total_up += upload_bytes
            total_down += download_bytes

            client_logger.log(
                RoundClientMetrics(
                    round=round_num,
                    client_id=cid,
                    domain=domains[cid],
                    rank=rank_i,
                    local_epochs=epochs_i,
                    num_examples=fit_result.num_examples,
                    train_loss=fit_result.train_loss,
                    val_loss=fit_result.val_loss,
                    train_time_s=fit_result.train_time_s,
                    comm_time_s=comm_time,
                    round_time_s=round_time,
                    upload_bytes=upload_bytes,
                    download_bytes=download_bytes,
                    peak_gpu_mem_mb=peak_gpu_mem_mb(),
                )
            )
            updates.append(
                ClientUpdate(
                    client_id=cid,
                    rank=rank_i,
                    num_examples=fit_result.num_examples,
                    round_time_s=round_time,
                    arrays=fit_result.arrays,
                    val_loss=fit_result.val_loss,
                )
            )

        global_arrays, weights_used, is_raw = aggregate(
            cfg.federation.strategy,
            updates,
            cfg.lora.global_rank,
            cfg.lora.alpha,
            data_alpha=cfg.federation.data_alpha,
            quality_beta=cfg.federation.quality_beta,
            time_lambda=cfg.federation.time_lambda,
        )

        # --- global evaluation on the pooled validation set -------------
        eval_arrays = materialize_for_rank(global_arrays, is_raw, cfg.lora.global_rank, cfg.lora.alpha)
        eval_model = _build_eval_model(cfg, target_modules, fan_in_fan_out, eval_arrays, device)
        pooled_val = [s for cid in client_ids for s in val_data[cid]]
        eval_metrics = corpus_perplexity(eval_model, tokenizer, pooled_val, device, cfg.model.max_seq_length)

        privacy_result = None
        if cfg.privacy.enabled and canaries and round_num % cfg.privacy.eval_every_n_rounds == 0:
            member_pool = [s for cid in client_ids for s in train_data[cid] if s.category != "canary"]
            nonmember_pool = list(pooled_val)
            random.Random(cfg.seed + round_num).shuffle(member_pool)
            random.Random(cfg.seed + round_num + 1).shuffle(nonmember_pool)
            privacy_result = run_privacy_audit(
                eval_model,
                tokenizer,
                device,
                cfg.model.max_seq_length,
                canaries,
                reference_texts,
                member_pool[:max_privacy_samples],
                nonmember_pool[:max_privacy_samples],
                seed=cfg.seed,
            )
            privacy_result["round"] = round_num
            privacy_history.append(privacy_result)

        del eval_model
        if device == "cuda":
            torch.cuda.empty_cache()

        round_wall = time.perf_counter() - round_start_wall
        summary_logger.log(
            RoundSummary(
                round=round_num,
                strategy=cfg.federation.strategy,
                selected_clients=",".join(selection.selected_ids),
                num_selected=len(selection.selected_ids),
                total_upload_bytes=total_up,
                total_download_bytes=total_down,
                wall_clock_s=round_wall,
                global_val_perplexity=eval_metrics["perplexity"],
                global_val_mean_nll=eval_metrics["mean_nll"],
            )
        )

    client_logger.flush_csv()
    summary_logger.flush_csv()
    if privacy_history:
        (out_dir / "privacy_metrics.json").write_text(json.dumps(privacy_history, indent=2), encoding="utf-8")

    np.savez(
        out_dir / "final_global_adapter.npz",
        **{f"{name}__A": a for name, (a, b) in eval_arrays.items()},
        **{f"{name}__B": b for name, (a, b) in eval_arrays.items()},
    )

    return {
        "output_dir": str(out_dir),
        "final_perplexity": eval_metrics["perplexity"],
        "privacy_history": privacy_history,
    }
