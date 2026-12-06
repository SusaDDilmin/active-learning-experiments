"""Tests for the Uncertainty Herding strategy. Needs only numpy (no GPU, no scikit-learn).

Run from the folder query-strategy-evaluation/:    python tests/test_uherding.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import load_config  # noqa: E402
from common.interfaces import QueryContext  # noqa: E402
from common.registry import get_strategy  # noqa: E402
from common.strategies.uherding import (  # noqa: E402
    all_gains, choose_tau, covered_by_labelled, expected_calibration_error, prepare_vectors, sigmoid,
    sigma_from_percentile, similarity_matrix, smallest_nonzero_distance, uherding_select, uncertainty,
)


def test_ece():
    # 100 functions with confidence 0.92 (bin 0.90 to 0.95): 92 right -> ECE 0; 70 right -> ECE 0.22.
    conf = np.full(100, 0.92)
    assert abs(expected_calibration_error(conf, np.r_[np.ones(92), np.zeros(8)])) < 1e-12
    assert abs(expected_calibration_error(conf, np.r_[np.ones(70), np.zeros(30)]) - 0.22) < 1e-12
    # Two bins, as in the worked example of the note: weights 4/10 and 6/10.
    conf = np.r_[np.full(4, 0.72), np.full(6, 0.87)]
    right = np.r_[1, 1, 1, 0, 1, 0, 0, 1, 1, 1]  # bin 1: 3 of 4 = 0.75; bin 2: 4 of 6
    expected = 0.4 * abs(0.75 - 0.72) + 0.6 * abs(4 / 6 - 0.87)
    assert abs(expected_calibration_error(conf, right) - expected) < 1e-12
    # Confidence exactly 0.5 and exactly 1.0 fall into the first and the last bin (no crash).
    expected_calibration_error(np.array([0.5, 1.0]), np.array([1, 0]))
    print("ok  ECE: 0 for a calibrated bin, 0.22 for 92% confidence with 70% right, weights n_bin / N")


def test_choose_tau():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 40000)
    y = (rng.random(40000) < sigmoid(z)).astype(int)  # the true chance is sigmoid(z): calibrated at tau = 1
    cands = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    assert choose_tau(z, y, cands)[0] == 1.0
    assert choose_tau(3 * z, y, cands)[0] == 3.0  # the model reports 3 z: overconfident, tau = 3 repairs it
    assert choose_tau(z / 2, y, cands)[0] == 0.5  # underconfident: a tau below 1 repairs it
    # The accuracy does not depend on tau, so the best tau only changes the confidence.
    tau, ece = choose_tau(3 * z, y, cands)
    assert 0 <= ece < 0.02, ece
    print("ok  tau: 1 for a calibrated model, 3 for an overconfident one (3 z), 0.5 for an underconfident one")


def test_uncertainty():
    assert uncertainty(np.array([0.0]), 1.0)[0] == 1.0  # p = 0.5: very unsure
    u = uncertainty(np.array([-3.0, 3.0]), 1.0)
    assert abs(u[0] - u[1]) < 1e-12 and u[0] < 0.1  # same for both signs, small when sure
    # Example of the note: logits 6, 3, 0.5 with tau = 1 and tau = 3.
    assert np.allclose(uncertainty(np.array([6.0, 3.0, 0.5]), 1.0), [0.005, 0.094, 0.755], atol=0.005)
    assert np.allclose(uncertainty(np.array([6.0, 3.0, 0.5]), 3.0), [0.238, 0.538, 0.917], atol=0.005)
    assert (uncertainty(np.array([100.0, -100.0]), 1.0) == 0).all()  # no overflow
    print("ok  U = 1 - |2p - 1|: the numbers of the note (tau = 1 and tau = 3), no overflow")


def test_sigma():
    g = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 4.0], [0.0, 1.0]])  # (3,4) twice; closest different pair: 1.0
    assert abs(smallest_nonzero_distance(g) - 1.0) < 1e-12
    assert smallest_nonzero_distance(np.array([[1.0, 2.0], [1.0, 2.0]])) is None  # only copies
    # Very close but different vectors are measured exactly.
    g = np.array([[1000.0, 0.0], [1000.0, 1e-4], [0.0, 5.0]])
    assert abs(smallest_nonzero_distance(g) - 1e-4) < 1e-9
    print("ok  sigma = the smallest NON-ZERO distance (copies ignored, exact for very close vectors)")


def test_sigma_percentile():
    # Points on a line at 0, 1, 3, 6, 10 (plus an exact copy of 0): nearest-neighbour distances 1, 1, 2, 3, 4.
    g = np.array([[0.0], [0.0], [1.0], [3.0], [6.0], [10.0]])
    assert abs(sigma_from_percentile(g, 0) - 1.0) < 1e-12  # q = 0: the paper's rule
    assert abs(sigma_from_percentile(g, 50) - 2.0) < 1e-12  # the median of 1, 1, 2, 3, 4
    assert abs(sigma_from_percentile(g, 100) - 4.0) < 1e-12
    assert abs(sigma_from_percentile(g, 25) - 1.0) < 1e-12
    assert sigma_from_percentile(np.array([[1.0, 2.0], [1.0, 2.0]]), 10) is None
    # One near-copy pair controls the minimum but not the 10th percentile.
    rng = np.random.default_rng(4)
    g = rng.normal(size=(200, 6))
    g[1] = g[0] + 1e-4
    assert sigma_from_percentile(g, 0) < 1e-3
    assert sigma_from_percentile(g, 10) > 0.3
    print("ok  sigma percentile: q = 0 is the minimum, q = 50 the median, one near-copy pair does not control q = 10")


def test_vectors_and_similarity():
    rng = np.random.default_rng(1)
    g = rng.normal(size=(40, 6))
    lab = rng.normal(size=(10, 6))
    gp, gl = prepare_vectors(g, lab, normalise=False)
    d = lambda a, b: np.linalg.norm(a[:, None] - b[None, :], axis=2)
    assert np.allclose(d(gp, gl), d(g, lab))  # the shift does not change distances
    gp, gl = prepare_vectors(g, lab, normalise=True)
    n_g = g / np.linalg.norm(g, axis=1, keepdims=True)
    n_l = lab / np.linalg.norm(lab, axis=1, keepdims=True)
    assert np.allclose(d(gp, gl), d(n_g, n_l))  # normalise = scale to length 1 first
    gp, gl = prepare_vectors(g, lab)
    sigma = 1.7
    k = similarity_matrix(gp, sigma)
    assert np.allclose(np.diag(k), 1.0) and np.allclose(k, k.T, atol=1e-5)
    assert np.allclose(k, np.exp(-d(gp, gp) ** 2 / sigma ** 2), atol=1e-4)
    k_n = covered_by_labelled(gp, gl, sigma)
    assert np.allclose(k_n, np.exp(-d(gp, gl).min(1) ** 2 / sigma ** 2), atol=1e-4)
    print("ok  similarity k = exp(-distance^2 / sigma^2): 1 for itself, symmetric; k_n = the nearest labelled function")


def brute_force(k, u, k_n, count):
    """Plain greedy: recompute every gain after every pick."""
    n = len(u)
    k = k.astype(np.float64)
    kn = np.array(k_n, dtype=np.float64)
    chosen = []
    for _ in range(count):
        gains = np.maximum(k - kn[None, :], 0.0) @ u / n
        gains[chosen] = -np.inf
        x = int(np.argmax(gains))
        chosen.append(x)
        kn = np.maximum(kn, k[x])
    return chosen


def test_selection():
    rng = np.random.default_rng(2)
    # 1. Lazy greedy gives the same choice as plain greedy.
    for trial in range(5):
        g = rng.normal(size=(120, 5))
        lab = rng.normal(size=(15, 5))
        gp, gl = prepare_vectors(g, lab)
        sigma = smallest_nonzero_distance(gl) * (1 + trial)  # also test wider kernels
        k = similarity_matrix(gp, sigma)
        k_n = covered_by_labelled(gp, gl, sigma)
        u = rng.random(120)
        lazy = uherding_select(k, u, k_n, 25, np.random.default_rng(0)).tolist()
        assert lazy == brute_force(k, u, k_n, 25), trial
        assert len(set(lazy)) == 25
    # 2. All gains: the first pick has the highest gain.
    assert int(np.argmax(all_gains(k, u, k_n))) == lazy[0]
    # 3. Two groups. A is already covered by the labelled functions, B is not: the first pick is in B.
    k2 = np.zeros((60, 60), dtype=np.float32)
    k2[:40, :40] = 0.9
    k2[40:, 40:] = 0.9
    np.fill_diagonal(k2, 1.0)
    k_n2 = np.r_[np.full(40, 0.9), np.zeros(20)].astype(np.float32)
    assert uherding_select(k2, np.ones(60), k_n2, 1, rng)[0] >= 40
    # 4. A very small sigma (k = the identity matrix): the strategy chooses the most uncertain functions.
    u = rng.random(50)
    picks = uherding_select(np.eye(50, dtype=np.float32), u, np.zeros(50, dtype=np.float32), 10, rng)
    assert picks.tolist() == np.argsort(-u)[:10].tolist()
    # 5. Nothing left to gain (U = 0 everywhere): still k different functions, no crash.
    picks = uherding_select(np.eye(30, dtype=np.float32), np.zeros(30), np.zeros(30, dtype=np.float32), 8, rng)
    assert len(set(picks.tolist())) == 8
    print("ok  selection: lazy greedy = plain greedy; uncovered group first; tiny sigma = most uncertain; U = 0 safe")


class FakeData:
    def __init__(self, labels, features):
        self.labels, self._f = labels, features

    def function_features(self):
        return self._f


class FakeModel:
    def __init__(self, logits):
        self.logits = logits

    def predict_logits(self, idx):
        return self.logits[idx]


def test_strategy():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    rng = np.random.default_rng(3)
    n = 700
    logits = rng.normal(0, 3, n)  # overconfident on purpose
    labels = (rng.random(n) < sigmoid(logits / 2)).astype(np.int64)
    data = FakeData(labels, rng.normal(size=(n, 8)).astype(np.float32))
    model = FakeModel(logits)
    labelled, pool, val = np.arange(0, 100), np.arange(100, 500), np.arange(500, 700)
    results = {}
    for normalise in (False, True):
        cfg.uherding._values["normalise"] = normalise
        strategy = get_strategy("uherding")
        ctx = QueryContext(pool, labelled, 40, np.random.default_rng(5), model, cfg, data, val_idx=val)
        chosen = strategy.select(ctx)
        assert len(set(chosen.tolist())) == 40 and np.isin(chosen, pool).all()
        assert set(strategy.info) == set(strategy.extra_columns)
        assert strategy.info["uh_tau"] in cfg.uherding.tau_candidates and strategy.info["uh_tau"] > 1  # overconfident
        assert strategy.info["uh_sigma"] > 0 and 0 < strategy.info["uh_mean_similarity"] <= 1
        results[normalise] = chosen
    cfg.uherding._values["normalise"] = False
    ctx = QueryContext(pool, labelled, 40, np.random.default_rng(5), model, cfg, data, val_idx=val)
    assert (get_strategy("uherding").select(ctx) == results[False]).all()  # repeatable
    print("ok  strategy: 40 different pool functions, tau above 1 for an overconfident model, columns filled, repeatable")


if __name__ == "__main__":
    test_ece()
    test_choose_tau()
    test_uncertainty()
    test_sigma()
    test_sigma_percentile()
    test_vectors_and_similarity()
    test_selection()
    test_strategy()
    print("ALL UNCERTAINTY HERDING TESTS PASSED")
