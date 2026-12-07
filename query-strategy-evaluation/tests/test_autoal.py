"""Tests for the AutoAL strategy that need only numpy and scikit-learn (no GPU).

A fake dataset, a fake model (logistic regression) and a fake SearchNet stand in for ReVeal and the GNN.
The SearchNet loss and the real SearchNet need torch: see tests/test_searchnet.py (run it on the server).

Run from the folder query-strategy-evaluation/:    python tests/test_autoal.py
"""

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.config import load_config  # noqa: E402
from common.interfaces import QueryContext  # noqa: E402
from common.loop import RESULT_COLUMNS, is_finished, run_active_learning  # noqa: E402
from common.registry import get_strategy  # noqa: E402
from common.strategies.autoal import CANDIDATES, bce_losses, candidate_votes, stratified_halves  # noqa: E402
from test_core import FakeData, FakeModel  # noqa: E402


class FakeWeightNet:
    """Stands in for SearchNet: weights between 0 and 1 that depend on the first feature."""

    def __init__(self, data):
        self.data = data
        self.fitted_on = None

    def fit(self, idx, votes, losses, epochs, learning_rate, batch_size, penalty_weight):
        self.fitted_on = (np.asarray(idx).copy(), np.asarray(votes).copy(), np.asarray(losses).copy(), epochs, penalty_weight)
        return {"loss_start": 1.0, "loss_end": 0.5}

    def predict_weights(self, idx):
        w = 0.5 + 0.4 * np.tanh(self.data.x[np.asarray(idx), :1])  # shape (n, 1), in (0.1, 0.9)
        return np.repeat(w, len(CANDIDATES), axis=1).astype(np.float32)


class FakeAutoModel(FakeModel):
    def new_instance(self):
        return FakeAutoModel(self.ds, None)

    def make_weight_net(self, n_outputs, seed):
        self.last_net = FakeWeightNet(self.ds)
        return self.last_net


def make_ctx(cfg, data, k=40, seed=7, n_lab=200, n_pool=600, n_val=200):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(data.labels))
    labelled, pool, val = np.sort(perm[:n_lab]), np.sort(perm[n_lab:n_lab + n_pool]), perm[n_lab + n_pool:n_lab + n_pool + n_val]
    model = FakeAutoModel(data, cfg)
    model.reset(0)
    model.train(labelled, val)
    return QueryContext(pool, labelled, k, np.random.default_rng(seed + 1), model, cfg, data, val_idx=val), model


def test_halves():
    rng = np.random.default_rng(0)
    labels = (rng.random(500) < 0.3).astype(int)
    idx = np.sort(rng.choice(500, 200, replace=False))
    h1, h2 = stratified_halves(idx, labels, rng)
    assert len(h1) + len(h2) == 200 and not set(h1) & set(h2) and set(h1) | set(h2) == set(idx)
    assert abs(len(h1) - len(h2)) <= 2
    assert (np.diff(h1) > 0).all() and (np.diff(h2) > 0).all()
    pos = labels[idx].sum()
    assert abs(labels[h1].sum() - pos / 2) <= 1 and abs(labels[h2].sum() - pos / 2) <= 1  # each class split in half
    print("ok  halves: disjoint, sorted, each class split in half")


def test_bce():
    z = np.array([-3.0, 0.0, 2.0, 40.0, -40.0])
    y = np.array([0, 1, 1, 1, 0])
    p = 1 / (1 + np.exp(-z[:3]))
    expected = -(y[:3] * np.log(p) + (1 - y[:3]) * np.log(1 - p))
    assert np.allclose(bce_losses(z[:3], y[:3]), expected)
    assert np.allclose(bce_losses(z[3:], y[3:]), [0.0, 0.0], atol=1e-12)  # no overflow
    print("ok  loss of FitNet: binary cross-entropy of each function, no overflow")


def test_votes():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    data = FakeData(n=1500)
    ctx, _ = make_ctx(cfg, data)
    votes = candidate_votes(ctx, ctx.pool_idx)
    assert votes.shape == (len(ctx.pool_idx), len(CANDIDATES)) and set(np.unique(votes)) <= {0.0, 1.0}
    assert (votes.sum(0) == ctx.k).all()  # every candidate picks exactly k functions
    assert (votes.sum(1) >= 1).sum() >= ctx.k  # the picks of the candidates cover at least k different functions
    print("ok  votes: 0/1, every candidate votes for exactly k functions")


def test_strategy():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    data = FakeData(n=1500)
    results = {}
    for name in ("autoal", "autoal_equal"):
        ctx, model = make_ctx(cfg, data)
        strategy = get_strategy(name)
        chosen = strategy.select(ctx)
        assert len(set(chosen.tolist())) == ctx.k and np.isin(chosen, ctx.pool_idx).all()
        assert set(strategy.info) == set(strategy.extra_columns)
        votes_per_function = sum(strategy.info[f"autoal_v_{c}"] for c in CANDIDATES)
        assert 1.0 <= votes_per_function <= len(CANDIDATES)  # every chosen function has at least one vote
        ctx2, _ = make_ctx(cfg, data)
        assert (get_strategy(name).select(ctx2) == chosen).all()  # repeatable
        results[name] = (strategy.info, model)
    info, model = results["autoal"]
    net = model.last_net
    idx, votes, losses, epochs, lam = net.fitted_on
    assert epochs == cfg.autoal.searchnet_epochs and lam == cfg.autoal.penalty_weight
    assert len(idx) == len(votes) == len(losses) and (losses >= 0).all()
    k_pre = int(round(cfg.autoal.pretend_vote_fraction * len(idx)))
    assert (votes.sum(0) == k_pre).all()  # each candidate picked the top 10% of the pretend pool
    assert info["autoal_sn_loss_start"] == 1.0 and info["autoal_sn_loss_end"] == 0.5
    assert all(0.1 <= info[f"autoal_w_{c}"] <= 0.9 for c in CANDIDATES)
    assert 0.0 <= info["autoal_overlap"] <= 1.0
    eq = results["autoal_equal"][0]
    assert all(eq[f"autoal_w_{c}"] == 0.5 for c in CANDIDATES)  # the control: every weight is 0.5
    assert eq["autoal_sn_loss_start"] == "" and not hasattr(results["autoal_equal"][1], "last_net")  # no SearchNet made
    print("ok  strategy: k different pool functions, columns filled, repeatable, 10% votes on the pretend pool, control = weights 0.5")


def test_score_follows_weights():
    # With weights that depend on the function, the chosen functions must be the ones with the highest sum of weight x vote.
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    data = FakeData(n=1500)
    ctx, model = make_ctx(cfg, data)
    strategy = get_strategy("autoal")
    chosen = strategy.select(ctx)
    w = FakeWeightNet(data).predict_weights(ctx.pool_idx)
    pos = {int(f): i for i, f in enumerate(ctx.pool_idx)}
    chosen_w = np.mean([w[pos[int(c)], 0] for c in chosen])
    assert chosen_w > w[:, 0].mean()  # the weights are higher for the functions that were chosen
    print("ok  score: chosen functions have above-average weights")


def test_loop_autoal():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    cfg.active_learning._values["rounds"] = 2
    data = FakeData()
    model = FakeAutoModel(data, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("autoal", "autoal_equal"):
            strategy = get_strategy(name)
            rows = run_active_learning(cfg, data, model, strategy, seed=0, out_dir=tmp, log=lambda *_: None)
            assert len(rows) == 3 and is_finished(tmp, name, 0, 2)
            assert set(rows[0]) == set(RESULT_COLUMNS) | set(strategy.extra_columns)
            file_rows = list(csv.DictReader(open(Path(tmp) / f"{name}_seed0.csv")))
            assert file_rows[0]["autoal_overlap"] != "" and file_rows[2]["autoal_overlap"] == ""  # no query after the last score
            q = list(csv.DictReader(open(Path(tmp) / f"{name}_seed0_queries.csv")))
            assert len(q) == 2 * cfg.active_learning.query_size
    print("ok  loop with AutoAL and with the control: extra columns in the file, empty in the last row")


if __name__ == "__main__":
    test_halves()
    test_bce()
    test_votes()
    test_strategy()
    test_score_follows_weights()
    test_loop_autoal()
    print("ALL AUTOAL TESTS PASSED")
