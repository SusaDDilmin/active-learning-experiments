"""Tests for the parts that do not need the real data or a GPU.

A fake dataset (random numbers) and a fake model (logistic regression) stand in for ReVeal
and the GNN. Run from the folder query-strategy-evaluation/:

    python tests/test_core.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from common.config import load_config  # noqa: E402
from common.interfaces import Dataset, ModelWrapper  # noqa: E402
from common.loop import RESULT_COLUMNS, is_finished, run_active_learning  # noqa: E402
from common.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from common.registry import get_strategy  # noqa: E402
from common.splits import make_start_set, stratified_split  # noqa: E402


class FakeData(Dataset):
    def __init__(self, n=2000, positive_rate=0.075, seed=123):
        rng = np.random.default_rng(seed)
        self.labels = (rng.random(n) < positive_rate).astype(np.int64)
        self.x = rng.normal(size=(n, 5)) + self.labels[:, None] * 0.8  # positives are a little different

    def function_features(self):
        return self.x.astype(np.float32)


class FakeModel(ModelWrapper):
    def __init__(self, dataset, cfg):
        self.ds = dataset
        self.clf = None
        self.seed = 0

    def reset(self, seed):
        self.seed = seed
        self.clf = LogisticRegression(max_iter=200, random_state=seed)

    def train(self, train_idx, val_idx):
        self.clf.fit(self.ds.x[train_idx], self.ds.labels[train_idx])
        return {"epochs": 1, "best_val_pr_auc": 0.0}

    def predict_proba(self, idx):
        return self.clf.predict_proba(self.ds.x[idx])[:, 1]

    def predict_logits(self, idx):
        return self.clf.decision_function(self.ds.x[idx])

    def embed(self, idx):
        return self.ds.x[idx]

    def predict_proba_mc(self, idx, n_samples):
        return np.stack([self.predict_proba(idx)] * n_samples)


def test_config():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    assert cfg.active_learning.rounds == 20 and cfg.active_learning.query_size == 200
    assert cfg.run.seeds == [0, 1, 2]
    print("ok  config loads and checks")


def test_split():
    data = FakeData()
    pool, val, test = stratified_split(data.labels, 0.7, 0.1, 0.2, seed=3)
    assert len(set(pool) | set(val) | set(test)) == len(data.labels)
    assert not (set(pool) & set(val)) and not (set(pool) & set(test)) and not (set(val) & set(test))
    rates = [data.labels[p].mean() for p in (pool, val, test)]
    assert max(rates) - min(rates) < 0.01, rates
    pool2, _, _ = stratified_split(data.labels, 0.7, 0.1, 0.2, seed=3)
    assert (pool == pool2).all()  # same seed, same split
    pool3, _, _ = stratified_split(data.labels, 0.7, 0.1, 0.2, seed=4)
    assert not (pool == pool3).all()  # other seed, other split
    start = make_start_set(pool, data.labels, 200, 50, seed=3)
    assert len(start) == 200 and len(set(start)) == 200 and set(start) <= set(pool)
    assert data.labels[start].sum() >= 50
    print("ok  split and start set")


def test_strategies():
    data = FakeData()
    model = FakeModel(data, None)
    model.reset(0)
    pool, _, _ = stratified_split(data.labels, 0.7, 0.1, 0.2, seed=0)
    labelled = make_start_set(pool, data.labels, 200, 50, seed=0)
    pool = np.setdiff1d(pool, labelled)
    model.train(labelled, None)
    from common.interfaces import QueryContext

    picks = {}
    for name in ("random", "entropy", "margin"):
        ctx = QueryContext(pool, labelled, 100, np.random.default_rng(1), model, None, data)
        chosen = get_strategy(name).select(ctx)
        assert len(set(chosen.tolist())) == 100 and np.isin(chosen, pool).all(), name
        picks[name] = set(chosen.tolist())
    assert picks["entropy"] == picks["margin"], "entropy and margin must agree for a binary label"
    p = model.predict_proba(pool)
    chosen_p = p[np.isin(pool, list(picks["entropy"]))]
    assert np.abs(chosen_p - 0.5).max() <= np.sort(np.abs(p - 0.5))[100] + 1e-9  # the closest to 0.5
    print("ok  strategies choose 100 different pool functions; entropy == margin")


def test_metrics():
    y = np.array([0] * 90 + [1] * 10)
    prob = np.concatenate([np.full(90, 0.1), np.full(10, 0.3)])  # perfect ranking, low probabilities
    assert compute_metrics(y, prob, 0.5)["recall"] == 0.0
    thr = best_f1_threshold(y, prob)
    m = compute_metrics(y, prob, thr)
    assert m["f1"] == 1.0 and m["pr_auc"] == 1.0 and m["roc_auc"] == 1.0
    print("ok  metrics and cut-off")


def test_loop():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    cfg.active_learning._values["rounds"] = 3
    q_size = cfg.active_learning.query_size
    data = FakeData()
    model = FakeModel(data, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        runs = {}
        for name in ("random", "entropy"):
            rows = run_active_learning(cfg, data, model, get_strategy(name), seed=0, out_dir=tmp, log=lambda *_: None)
            runs[name] = rows
            assert len(rows) == 4 and [r["n_labelled"] for r in rows] == [200 + i * q_size for i in range(4)]
            assert set(rows[0]) == set(RESULT_COLUMNS)
            assert is_finished(tmp, name, 0, 3)
        # Round 0 is the same for all strategies of one seed (same split, start set and weights).
        assert runs["random"][0]["pr_auc"] == runs["entropy"][0]["pr_auc"]
        # The queries never contain a function twice, and the files exist.
        import csv

        q = list(csv.DictReader(open(Path(tmp) / "entropy_seed0_queries.csv")))
        assert len(q) == 3 * q_size and len({r["idx"] for r in q}) == 3 * q_size
        # The same seed gives the same result again.
        again = run_active_learning(cfg, data, model, get_strategy("random"), seed=0, out_dir=tmp, log=lambda *_: None)
        assert [r["pr_auc"] for r in again] == [r["pr_auc"] for r in runs["random"]]
    print("ok  loop: 4 scores for 3 rounds, same start for all strategies, repeatable")


def test_loop_uherding():
    # A strategy can add its own columns (tau, ece, sigma, mean similarity) to the result file.
    import csv

    cfg = load_config(ROOT / "configs" / "reveal.toml")
    cfg.active_learning._values["rounds"] = 3
    data = FakeData()
    model = FakeModel(data, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        strategy = get_strategy("uherding")
        rows = run_active_learning(cfg, data, model, strategy, seed=0, out_dir=tmp, log=lambda *_: None)
        assert len(rows) == 4 and is_finished(tmp, "uherding", 0, 3)
        assert set(rows[0]) == set(RESULT_COLUMNS) | set(strategy.extra_columns)
        file_rows = list(csv.DictReader(open(Path(tmp) / "uherding_seed0.csv")))
        assert all(float(r["uh_sigma"]) > 0 and float(r["uh_tau"]) > 0 for r in file_rows[:3])
        assert file_rows[3]["uh_tau"] == ""  # no query after the last score
        q = list(csv.DictReader(open(Path(tmp) / "uherding_seed0_queries.csv")))
        q_size = cfg.active_learning.query_size
        assert len(q) == 3 * q_size and len({r["idx"] for r in q}) == 3 * q_size
    print("ok  loop with Uncertainty Herding: extra columns in the file, empty in the last row")


if __name__ == "__main__":
    test_config()
    test_split()
    test_strategies()
    test_metrics()
    test_loop()
    test_loop_uherding()
    print("ALL TESTS PASSED")
