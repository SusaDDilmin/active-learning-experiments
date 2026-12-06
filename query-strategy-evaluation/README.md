# Query Strategy Evaluation

Compare 8 active learning query strategies with GNN classifiers:
Random, Entropy, Margin, Core-Set, BALD, BADGE, Uncertainty Herding and AutoAL.

## Datasets (in priority order)

1. **Kafka PR**: our binary PR bug-risk dataset, with the team's GNN (Config S9) in `PR_Risk_Main`.
2. **ReVeal**: function-level C vulnerability dataset, binary.
3. **Draper VDISC**: function-level C/C++ dataset, multi-label (5 CWE flags).
4. **MegaVul**: optional, only if time allows.

## Layout

| Folder | Content |
|---|---|
| `scripts/` | Scripts that are run directly, for example `env_check.py` |
| `common/` | Shared code: splits, metrics, the model wrapper interface, the AL loop |
| `datasets/` | One small module per dataset: download, inspect, prepare |
| `configs/` | One fixed config file per dataset |
| `results/` | Result tables. Only small `.csv` and `.md` files go into git. |

## Phase 1: datasets and baseline GNNs

| Step | What |
|---|---|
| P1-0 | `scripts/env_check.py`: check the machine (libraries, GPU, Java, Joern, disk, network) |
| 1.1 | Kafka: check the existing S9 graphs and runs, and read the baseline result |
| 1.2 | ReVeal: download, inspect, prepare, build graphs, train once |
| 1.3 | Draper VDISC: download, inspect, prepare, build graphs, add the multi-label head, train once |

The plan and the notes are kept outside this repository, in the FYP folder
(`Active Learning/plans/plan-query-strategy-evaluation/`).
