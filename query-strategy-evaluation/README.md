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

## Run an Active Learning experiment

All settings are in a config file with comments, for example `configs/reveal.toml`. Change a value there; no code change is needed.

```
cd query-strategy-evaluation
source .venv/bin/activate
python tests/test_core.py                                   # fast tests, no GPU needed
python scripts/run_al.py --config configs/reveal.toml       # full run (start it inside tmux)
python scripts/run_al.py --config configs/reveal.toml --strategies entropy --seeds 0 --rounds 2   # quick test
```

- The config chooses the dataset, the model and the strategies by name (`[run]`). To add a dataset or a model, write a class with the same methods as in `common/interfaces.py` and add its name to `common/registry.py`.
- Results: one csv per strategy and seed in `results_dir` (scores per round) and one `*_queries.csv` (which functions were chosen). The config used is copied there as `config_used.toml`.
- A finished run is skipped, so after a crash you can start the same command again.
- Layout: `common/` (loop, splits, metrics, strategies), `datasets/` (data preparation and dataset adapters), `models/` (model wrappers), `configs/`, `scripts/`, `tests/`.

