# FedDomain-LLM

**A resource-aware, privacy-evaluated federated LoRA platform for heterogeneous domain adaptation.**

Several institutions want to adapt the same base LLM to their own domain
without sharing raw data, but they don't have the same GPU, bandwidth, or
data budget. This platform lets each client train at a LoRA rank and local
epoch count its own hardware can actually afford, aggregates those
heterogeneous-rank updates without the padding artifacts that naive FedAvg
introduces, and audits every run for membership-inference and
memorization risk -- not just accuracy -- so "the model got better" and
"the model leaked more" can be read off the same experiment.

This is the Week-1 MVP of a longer platform (see [Roadmap](#roadmap)
below): a config, a dataset, and one command produce a full run --
heterogeneous-rank federated training, per-round system-cost accounting,
and a privacy audit -- with results written to `results/<experiment_name>/`.

## Why this exists / what it builds on

Rather than a from-scratch demo, this platform deliberately reuses two
things that already exist and are already tested:

- **[Flower](https://github.com/flwrlabs/flower)-style federated learning**
  patterns (the core loop here is framework-agnostic by design -- see
  [Architecture](#architecture) -- so it can be driven by a thin Flower
  `NumPyClient`/`Strategy` adapter, planned for Week 2).
- **[`lora-privacy-audit`](../../TUM/Trustworthy%20Distributed%20Learning/project/Lora)**,
  an already-built, unit-tested (51 tests) sibling project implementing
  canary exposure (Carlini et al., *The Secret Sharer*, 2019) and
  loss-based membership inference (Yeom et al., 2018) for LoRA-fine-tuned
  causal LMs. `feddomain.privacy` is a thin adapter around its generic,
  model-agnostic scoring and metrics code (`scoring.score_texts`,
  `metrics.membership_metrics`, `audit_exposure.audit_exposure`) --
  applied here to the federated *global* adapter every round instead of a
  single centrally-trained one.

## Research questions this platform is built to answer

| # | Question | Where it's answered |
|---|---|---|
| RQ1 | Given a client's resource profile, what LoRA rank / local-epoch count should it use? | `client/resource_profile.py` (`feasible_rank`/`feasible_epochs`), driven by `server/scheduler.py` |
| RQ2 | How should heterogeneous-rank updates be aggregated? | `server/aggregator.py`: `fedavg_lora`/`zero_pad` baselines vs. the proposed `resource_aware_svd` (dense-space averaging + truncated-SVD re-compression, see its module docstring for why naive padding is mathematically shaky) |
| RQ3 | Does resource-aware client selection improve efficiency/fairness over random selection? | `server/scheduler.py`: `random` vs `resource_aware` (data volume x compute speed x inverse participation count) |
| RQ4 | Does federated LoRA leak more than local-only or centralized training? | `privacy/audit.py` run every round, compared against `baselines/local_only.py` and `baselines/centralized.py` |

## Quick start

Needs Python 3.10+, and works with or without a GPU (auto-detects CUDA).

```powershell
# 1. Environment (reuses your already-installed CUDA torch build instead of
#    redownloading it -- same trick the sibling privacy-audit project uses)
python -m venv .venv --system-site-packages
.venv\Scripts\pip install --upgrade pip setuptools wheel
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e "..\..\TUM\Trustworthy Distributed Learning\project\Lora" --no-deps
.venv\Scripts\pip install -e . --no-deps

# 2. Smoke test (~30s on a laptop GPU): distilgpt2, 3 clients, heterogeneous
#    ranks [2,2,4], 2 rounds -- verifies the whole pipeline end to end.
.venv\Scripts\python -m feddomain.cli run-experiment --config configs/experiments/smoke.yaml

# 3. The "headline" run: Qwen2.5-0.5B-Instruct, 5 domain-silo clients,
#    heterogeneous ranks, resource-aware selection + aggregation.
.venv\Scripts\python -m feddomain.cli run-experiment --config configs/experiments/baseline_qwen_resource_aware.yaml
.venv\Scripts\python -m feddomain.cli run-experiment --config configs/experiments/baseline_qwen_fedavg.yaml

# 4. Non-federated comparison points on the same config
.venv\Scripts\python -m baselines.local_only --config configs/experiments/baseline_qwen_resource_aware.yaml
.venv\Scripts\python -m baselines.centralized --config configs/experiments/baseline_qwen_resource_aware.yaml

# Unit tests (pure numpy/data-plumbing, no GPU or network needed)
.venv\Scripts\python -m pytest
```

Hugging Face downloads slow? Set a mirror first:
`$env:HF_ENDPOINT = "https://hf-mirror.com"`. To keep the model/dataset
cache off a full system drive, set `$env:HF_HOME` before running.

## Architecture

```text
configs/experiments/*.yaml   One YAML per experiment: model, LoRA, data
                              partition, federation strategy, privacy audit
                              settings, and per-client resource profiles
                              (feddomain/config.py -- validated, unknown
                              keys rejected, resolved config saved per run).

feddomain/
├── lora_core.py              Model/tokenizer loading, PEFT LoRA wrap/unwrap,
│                              get/set adapter weights as numpy, and the
│                              heterogeneous-rank SVD math (reconstruct a
│                              dense update from (A,B), re-decompose via
│                              truncated SVD, hand a lower rank back out) --
│                              pure numpy where possible, unit-tested without
│                              needing a GPU (tests/test_lora_core.py).
├── data/domain_partition.py  Dolly-15k -> per-client shards: one-category
│                              domain silos, Dirichlet non-IID, or IID.
├── client/
│   ├── trainer.py             One client's local LoRA fit for a round.
│   └── resource_profile.py    Resource-emulation: real measured train time
│                               + simulated communication time from a
│                               per-client bandwidth budget and the actual
│                               adapter payload size.
├── server/
│   ├── scheduler.py            Client selection (random vs resource-aware)
│   │                            + per-client rank/epoch assignment (RQ1/RQ3).
│   ├── aggregator.py            fedavg_lora / zero_pad / resource_aware_svd
│   │                            (RQ2) -- see its module docstring.
│   └── orchestrator.py          Ties it together: the in-process federated
│                                round loop that configs/experiments/*.yaml
│                                actually runs.
├── evaluation/                 Token-weighted perplexity (reuses
│                                lora_privacy_audit.scoring) + a per-round
│                                CSV of communication bytes / wall-clock /
│                                peak GPU memory.
├── privacy/                    Canary injection + the audit adapter around
│                                lora_privacy_audit's exposure/MI code.
└── cli.py                      `feddomain run-experiment --config ...`

baselines/
├── local_only.py               One client, no federation at all.
└── centralized.py              All clients' raw data pooled centrally.
```

`server/orchestrator.py` is deliberately Flower-free: clients run
sequentially in one process, which is what every result in this repo was
actually produced by. It calls exactly the same `client.trainer.local_fit`
/ `server.aggregator.aggregate` functions a Flower `NumPyClient` /
`Strategy` adapter would call, so a Week-2 Flower integration wraps this
logic rather than duplicating it (see Roadmap).

## Results so far

From `configs/experiments/smoke.yaml` (distilgpt2, 3 clients, domain
partition, heterogeneous ranks 2/2/4, 2 rounds, ~30s total):

| Run | Strategy | Global val. perplexity (round 1 -> 2) | MI ROC-AUC | Mean canary exposure |
|---|---|---|---|---|
| Federated | `resource_aware_svd` | 41.3 -> 39.3 | 0.539 | 1.11 |
| Federated | `fedavg_lora` (uniform rank) | -- -> 38.8 | 0.541 | 1.11 |
| Federated | `zero_pad` (uniform rank) | -- -> 38.8 | 0.541 | 1.11 |
| Centralized (all raw data pooled) | -- | -- -> 33.6 | **0.654** | 1.05 |
| Local-only, best client | -- | -- -> 34.4 | -- | -- |

Two things worth flagging from even this tiny run: (1) the low-resource
client trained at rank 2 uploaded exactly half the bytes of the rank-4
clients (147,456 vs 294,912 bytes per round) while still contributing to a
global model that improved round over round -- the heterogeneous-rank path
works, not just the homogeneous fallback; (2) centralized training's
membership-inference AUC (0.654) is visibly higher than any federated run
(~0.54), a first (small-scale, distilgpt2-sized, not yet significance-tested)
signal that pooling raw data is a measurably worse privacy trade than
federating it -- exactly the RQ4 question this platform exists to ask
properly at a larger scale.

### Qwen2.5-0.5B-Instruct headline run (5 domain-silo clients, 5 rounds, 4000 Dolly-15k examples)

Single-seed, single GPU (RTX 3060 Laptop, 6GB, fp32) -- not yet the
multi-seed sweep planned for Week 2, but the first real-model comparison
between the proposed heterogeneous-rank strategy and uniform-rank FedAvg
on identical data/client/round budgets:

| Run | Strategy | Final global perplexity | MI ROC-AUC (round 5) | Mean canary exposure | Wall-clock time | Upload+download bytes |
|---|---|---|---|---|---|---|
| Federated | `resource_aware_svd` (heterogeneous rank, resource-aware selection) | **9.415** | 0.416 | 3.243 | **~86.8 min** | **43.25 MB** |
| Federated | `fedavg_lora` (uniform rank 8) | 9.504 | 0.416 | 3.021 | ~95.5 min | 54.07 MB |

The proposed strategy matches or slightly beats uniform-rank FedAvg on
utility (perplexity 9.415 vs 9.504) while cutting communication by ~20%
and wall-clock time by ~9 minutes, because low-resource clients train and
upload at rank 2-4 instead of being forced to rank 8. Membership-inference
risk is statistically indistinguishable between the two (both ROC-AUC
0.416, i.e. no detectable membership signal above chance at this scale) --
heterogeneous-rank aggregation does not appear to cost privacy relative to
homogeneous FedAvg. This is exactly the RQ2/RQ3 tradeoff the platform is
built to quantify; still single-seed, so treat the gap as suggestive, not
conclusive, until the Week 2 multi-seed sweep. `results/*/round_client_metrics.csv`,
`round_summary.csv`, and `privacy_metrics.json` from these two runs are
the source of these numbers.

## Roadmap

**Done (Week 1):** data partitioning (domain/Dirichlet/IID), the
heterogeneous-rank LoRA math and its three aggregation strategies, the
resource-aware scheduler, the in-process federated orchestrator, system-cost
logging, the privacy-audit adapter around `lora_privacy_audit`, local-only
and centralized baselines, 27 unit tests, and a verified end-to-end run on
a real GPU for all three aggregation strategies.

**Week 2:**
- Flower `NumPyClient` + custom `Strategy` adapter wrapping the existing
  `client.trainer` / `server.aggregator` calls, so runs are reproducible
  under real multi-process Flower simulation (`flwr run`), not just the
  in-process orchestrator.
- `zero_pad`'s *distribution* side currently requires uniform client rank
  (see `lora_core.materialize_for_rank`) even though its *aggregation* side
  accepts heterogeneous uploads -- add the naive (intentionally
  suboptimal) truncated-distribution variant so `zero_pad` can be compared
  against `resource_aware_svd` on the *identical* heterogeneous-rank
  client config, not just a uniform-rank one.
- Full benchmark sweep (client count x partition x rank x bandwidth x
  aggregation strategy x selection strategy) via a `scripts/run_sweep.py`
  in the same spirit as the sibling privacy-audit project's, + a
  `reports/results.csv` aggregator and summary plots.
- Multi-seed runs with mean +/- std for every headline number (single-seed
  numbers above are illustrative, not yet statistically supported --
  same caveat the sibling project is explicit about for its own results).

**Week 3:**
- Larger client counts (10) with fractional participation to actually
  exercise `fraction_fit < 1` and the fairness term in `resource_aware`
  selection.
- DP-noise variant of the aggregator as an additional privacy baseline.
- Constraint-aware scheduling (per-round communication-byte budget /
  deadline enforcement, not just rank/epoch capping) -- the RQ3 answer
  right now only covers *which* clients are picked and *what they're
  capped at*, not a hard per-round budget.
- Write-up: methodology, results tables with seed variance, and an honest
  limitations section (small models, short training, single dataset) in
  the same style as the sibling project's `final_report.md`.
