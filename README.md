# active-learning-experiments

Experiments for the final year project on active learning for pull request risk prediction.

Each experiment has its own folder. The experiments are separate from the team repository `PR_Risk_Main`, which this repository never modifies.

| Folder | Experiment |
|---|---|
| [query-strategy-evaluation/](query-strategy-evaluation/) | Compare 8 active learning query strategies with GNN classifiers on 3 datasets |

## Rules

- No data, graphs, model files or large run outputs in git (see `.gitignore`).
- Small result tables (`.csv`, `.md`) in `results/` can be committed.
- Code from `PR_Risk_Main` (for example `HeteroGNN`) is imported from a checkout of that repository. It is not copied here. Set the path with the environment variable `PR_RISK_MAIN`.

## Running on the department server

Get the code (once, then `git pull` each time). Edit code only on the laptop, then push and pull. Do not edit code on the server.

```
git clone https://github.com/SusaDDilmin/active-learning-experiments.git
cd active-learning-experiments && git pull
export PR_RISK_MAIN=<path to the PR_Risk_Main checkout on the server>
```

### Two separate environments

| Work | Environment | Rule |
|---|---|---|
| Kafka (uses the team's `HeteroGNN`) | The existing `PR_Risk_Main/.venv` | Only activate it. Never install anything into it. |
| C/C++ datasets (ReVeal, Draper VDISC; Joern and Vul-LMGNN) | Our own `query-strategy-evaluation/.venv` | Create it with `python -m venv`. Install from `query-strategy-evaluation/requirements.txt`. |

```
# Kafka work
source $PR_RISK_MAIN/.venv/bin/activate

# C/C++ work (own environment)
source query-strategy-evaluation/.venv/bin/activate
```

The own environment is not created yet. `torch` and `torch_geometric` are installed by hand, to match the server's CUDA version (see `requirements.txt`).

### Third-party code

- **Vul-LMGNN** is copied into `query-strategy-evaluation/third_party/vul-lmgnn/`, so that we edit it on the laptop like our own code. It is Apache-2.0 code from other authors. Read `UPSTREAM.md` in that folder: it lists the source, the copied commit and every file we changed.
- **Joern** (1.7 GB) is not in git. It is installed in a `third_party/` folder on the server, outside this repository.

### Server rules

- Start long runs inside `tmux`.
- The server's GPU and disk are shared with other groups. Check `df -h ~` before any download or install.
