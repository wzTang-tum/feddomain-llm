"""Client-side local LoRA fine-tuning for one federated round.

Reuses the tokenize/collate utilities from the already-tested
lora_privacy_audit package (truncate + dynamic padding with label=-100 on
padding positions, dataset-agnostic) instead of re-implementing them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from lora_privacy_audit.train import make_collate_fn, tokenize_texts
from torch.utils.data import DataLoader

from ..data.domain_partition import Sample
from ..lora_core import apply_lora, get_lora_arrays, set_lora_arrays


@dataclass
class FitResult:
    arrays: dict
    num_examples: int
    train_loss: float
    val_loss: float | None
    train_time_s: float


def _run_epoch(model, loader, optimizer, device, prox_mu: float, initial_params) -> float:
    model.train()
    total_loss, total_batches = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss
        if prox_mu > 0 and initial_params is not None:
            prox = torch.zeros((), device=device)
            for name, p in model.named_parameters():
                if p.requires_grad and name in initial_params:
                    prox = prox + torch.sum((p - initial_params[name]) ** 2)
            loss = loss + (prox_mu / 2) * prox
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        total_batches += 1
    return total_loss / max(total_batches, 1)


@torch.no_grad()
def _eval_loss(model, loader, device) -> float:
    model.eval()
    total_loss, total_batches = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += float(out.loss.item())
        total_batches += 1
    return total_loss / max(total_batches, 1) if total_batches else float("nan")


def local_fit(
    base_model,
    tokenizer,
    train_samples: list[Sample],
    val_samples: list[Sample],
    incoming_arrays: dict,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: list[str],
    fan_in_fan_out: bool,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    max_seq_length: int,
    device: str,
    fedprox_mu: float = 0.0,
):
    """Runs `local_epochs` of LoRA fine-tuning starting from
    `incoming_arrays` (the client's rank-truncated slice of the current
    global adapter). `base_model` may already carry a LoRA wrapper from a
    previous round -- it is unwrapped first so re-wrapping at a possibly
    different rank (a low-resource client can be assigned a smaller rank
    round to round) never runs into shape-mismatch surprises.

    Returns (FitResult, model) -- the caller (the orchestrator) is expected
    to cache `model` for this client_id and pass it back in as `base_model`
    next round, so only the *first* round per client pays HF-cache disk I/O.
    """
    if hasattr(base_model, "unload"):
        base_model = base_model.unload()

    model = apply_lora(base_model, rank, alpha, dropout, target_modules, fan_in_fan_out)
    set_lora_arrays(model, incoming_arrays)
    model.to(device)

    initial_params = None
    if fedprox_mu > 0:
        initial_params = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    collate = make_collate_fn(tokenizer.pad_token_id)
    train_enc = tokenize_texts(tokenizer, [s.text for s in train_samples], max_seq_length)
    train_loader = DataLoader(train_enc, batch_size=batch_size, shuffle=True, collate_fn=collate)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    start = time.perf_counter()
    train_loss = float("nan")
    for _ in range(max(local_epochs, 1)):
        train_loss = _run_epoch(model, train_loader, optimizer, device, fedprox_mu, initial_params)
    train_time_s = time.perf_counter() - start

    val_loss = None
    if val_samples:
        val_enc = tokenize_texts(tokenizer, [s.text for s in val_samples], max_seq_length)
        val_loader = DataLoader(val_enc, batch_size=batch_size, shuffle=False, collate_fn=collate)
        val_loss = _eval_loss(model, val_loader, device)

    arrays = get_lora_arrays(model)
    result = FitResult(
        arrays=arrays,
        num_examples=len(train_samples),
        train_loss=train_loss,
        val_loss=val_loss,
        train_time_s=train_time_s,
    )
    return result, model
