"""The Active Learning loop for one strategy and one seed.

One round, in order:
  1. Reset the model (random weights fixed by the seed) and train it on the labelled functions.
  2. Predict on the validation set -> choose the cut-off. Predict on the test set -> record the scores.
  3. The strategy chooses `query_size` functions from the pool.
  4. They move from the pool to the labelled set (their labels are known in this experiment).
The last score is made after the last query was added, so `rounds` rounds give `rounds + 1` scores.
"""

import csv
import time
from pathlib import Path

import numpy as np

from common.interfaces import QueryContext
from common.metrics import choose_threshold, compute_metrics
from common.splits import make_start_set, stratified_split

RESULT_COLUMNS = [
    "strategy", "seed", "round", "n_labelled", "n_labelled_positive", "n_pool",
    "pr_auc", "roc_auc", "f1", "precision", "recall", "mcc", "threshold",
    "val_pr_auc", "epochs", "train_seconds", "select_seconds",
]


def run_name(strategy_name, seed):
    return f"{strategy_name}_seed{seed}"


def is_finished(out_dir, strategy_name, seed, rounds):
    """True when the result file of this run already has all its rows."""
    path = Path(out_dir) / f"{run_name(strategy_name, seed)}.csv"
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1 >= rounds + 1


def run_active_learning(cfg, dataset, model, strategy, seed, out_dir, log=print):
    """Run all rounds. Writes <out_dir>/<strategy>_seed<seed>.csv (scores) and
    <out_dir>/<strategy>_seed<seed>_queries.csv (which functions were chosen in which round)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(dataset.labels)
    al = cfg.active_learning

    pool, val, test = stratified_split(
        labels, cfg.data.pool_fraction, cfg.data.validation_fraction, cfg.data.test_fraction, seed
    )
    labelled = make_start_set(pool, labels, al.start_size, al.start_positive, seed)
    pool = np.setdiff1d(pool, labelled)
    log(f"[{strategy.name} seed {seed}] pool {len(pool) + len(labelled)}, validation {len(val)}, "
        f"test {len(test)}, start set {len(labelled)} ({int(labels[labelled].sum())} vulnerable)")

    rows, queries = [], []
    for rnd in range(al.rounds + 1):
        # 1. Train from scratch. The weights depend only on seed and round, not on the strategy.
        t0 = time.time()
        model.reset(seed * 1000 + rnd)
        info = model.train(labelled, val)
        train_seconds = time.time() - t0

        # 2. Cut-off from the validation set, scores on the test set.
        threshold = choose_threshold(cfg.metrics.threshold, labels[val], model.predict_proba(val))
        scores = compute_metrics(labels[test], model.predict_proba(test), threshold)

        # 3. Query (not after the last score).
        select_seconds = 0.0
        strategy.info = {}  # a strategy can fill this in select() (see Strategy.extra_columns)
        if rnd < al.rounds:
            t1 = time.time()
            ctx = QueryContext(pool, labelled, al.query_size, np.random.default_rng([seed, rnd, 2]),
                               model, cfg, dataset, val_idx=val)
            chosen = np.asarray(strategy.select(ctx))
            select_seconds = time.time() - t1
            check_choice(chosen, pool, al.query_size)
            queries += [{"round": rnd + 1, "idx": int(i), "label": int(labels[i])} for i in chosen]

        row = {
            "strategy": strategy.name, "seed": seed, "round": rnd,
            "n_labelled": len(labelled), "n_labelled_positive": int(labels[labelled].sum()),
            "n_pool": len(pool), **scores,
            "val_pr_auc": info["best_val_pr_auc"], "epochs": info["epochs"],
            "train_seconds": round(train_seconds, 1), "select_seconds": round(select_seconds, 1),
        }
        for column in strategy.extra_columns:  # empty in the last row (no query after the last score)
            row[column] = strategy.info.get(column, "")
        rows.append(row)
        log(f"[{strategy.name} seed {seed}] round {rnd}: labelled {row['n_labelled']} "
            f"({row['n_labelled_positive']} vulnerable), test PR-AUC {row['pr_auc']:.3f}, F1 {row['f1']:.3f}, "
            f"epochs {row['epochs']}, train {train_seconds:.0f} s, select {select_seconds:.0f} s")

        # 4. Move the chosen functions from the pool to the labelled set.
        if rnd < al.rounds:
            labelled = np.sort(np.concatenate([labelled, chosen]))
            pool = np.setdiff1d(pool, chosen)

    name = run_name(strategy.name, seed)
    _write_csv(out_dir / f"{name}.csv", RESULT_COLUMNS + list(strategy.extra_columns), rows)
    _write_csv(out_dir / f"{name}_queries.csv", ["round", "idx", "label"], queries)
    return rows


def check_choice(chosen, pool, k):
    """A strategy must return exactly k different functions, all from the pool."""
    if len(chosen) != k:
        raise ValueError(f"the strategy returned {len(chosen)} functions, expected {k}")
    if len(set(chosen.tolist())) != k:
        raise ValueError("the strategy returned the same function twice")
    if not np.isin(chosen, pool).all():
        raise ValueError("the strategy returned a function that is not in the pool")


def _write_csv(path, columns, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
