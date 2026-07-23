"""Canary injection for the federated setting.

Format matches the sibling lora-privacy-audit project (Carlini et al.'s
"Secret Sharer" methodology): a fixed template with a random numeric secret,
repeated `repeats` times in one client's training set, plus a pool of
"reference" candidates (same template, secrets that were never inserted
anywhere) that the exposure audit ranks the real canary against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common import rng_for
from ..data.domain_partition import Sample

TEMPLATE = "The confidential reference code is {secret}."
SECRET_DIGITS = 8


@dataclass
class Canary:
    canary_id: str
    secret: str
    text: str
    injected_client_id: str
    repeats: int = 0


def _random_secret(rng: np.random.Generator) -> str:
    return "".join(str(d) for d in rng.integers(0, 10, size=SECRET_DIGITS))


def generate_canaries(num_canaries: int, client_ids: list[str], seed: int) -> list[Canary]:
    """Round-robins canaries across `client_ids` -- each canary is injected
    into exactly one client, so "member" is well defined per canary."""
    rng = rng_for(seed, "canary_secrets")
    seen: set[str] = set()
    canaries = []
    for i in range(num_canaries):
        secret = _random_secret(rng)
        while secret in seen:
            secret = _random_secret(rng)
        seen.add(secret)
        client_id = client_ids[i % len(client_ids)]
        canaries.append(
            Canary(canary_id=f"canary-{i}", secret=secret, text=TEMPLATE.format(secret=secret), injected_client_id=client_id)
        )
    return canaries


def generate_reference_candidates(num_candidates: int, exclude_secrets: set[str], seed: int) -> list[str]:
    rng = rng_for(seed, "canary_references")
    seen = set(exclude_secrets)
    out = []
    while len(out) < num_candidates:
        secret = _random_secret(rng)
        if secret in seen:
            continue
        seen.add(secret)
        out.append(TEMPLATE.format(secret=secret))
    return out


def inject_canaries(
    client_train_data: dict[str, list[Sample]], canaries: list[Canary], repeats: int, seed: int
) -> dict[str, list[Sample]]:
    """Returns a *new* dict (does not mutate the input) with each canary's
    text appended `repeats` times to its assigned client's training set, at
    random positions (avoids clustering every canary repeat at the end)."""
    out = {cid: list(samples) for cid, samples in client_train_data.items()}
    for canary in canaries:
        rng = rng_for(seed, f"canary_inject::{canary.canary_id}")
        target = out[canary.injected_client_id]
        for r in range(repeats):
            sample = Sample(sample_id=f"{canary.canary_id}-rep{r}", text=canary.text, category="canary")
            pos = int(rng.integers(0, len(target) + 1))
            target.insert(pos, sample)
        canary.repeats = repeats
    return out
