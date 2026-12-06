"""Tests for the BADGE strategy. Needs only numpy (no GPU, no scikit-learn).

Run from the folder query-strategy-evaluation/:    python tests/test_badge.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import load_config  # noqa: E402
from common.interfaces import QueryContext  # noqa: E402
from common.registry import get_strategy  # noqa: E402
from common.strategies.badge import badge_select, gradient_embeddings  # noqa: E402


def test_gradient_embeddings():
    # The table of the note: A, B, C, D.
    h = np.array([[2, 0], [2, 0], [0, 2], [0, 2]], dtype=np.float32)
    p = np.array([0.50, 0.95, 0.50, 0.05])
    g = gradient_embeddings(h, p)
    expected = np.array([[-1.0, 0], [-0.1, 0], [0, -1.0], [0, 0.1]])
    assert np.allclose(g, expected, atol=1e-6), g
    print("ok  gradient embeddings: the table of the note")


def test_example_of_the_note():
    # Gradient vectors A = -1.0, B = -0.9, C = 0.8, D = 0.1 (one number each), budget 3.
    g = np.array([[-1.0], [-0.9], [0.8], [0.1]], dtype=np.float32)
    second = {1: 0, 2: 0, 3: 0}
    third_after_c = {1: 0, 3: 0}
    trials = 4000
    for seed in range(trials):
        picks = badge_select(g, 3, np.random.default_rng(seed)).tolist()
        assert picks[0] == 0  # A has the longest vector
        second[picks[1]] += 1
        if picks[1] == 2:
            third_after_c[picks[2]] += 1
    assert abs(second[2] / trials - 0.726) < 0.03, second  # C 72.6%
    assert abs(second[3] / trials - 0.271) < 0.03, second  # D 27.1%
    assert second[1] / trials < 0.02  # B 0.2%
    n_c = sum(third_after_c.values())
    assert abs(third_after_c[3] / n_c - 0.98) < 0.02, third_after_c  # D 98% in step 3
    print("ok  the example of the note: A first, then C 73% / D 27% / B 0.2%, then D 98%")


class FakeModel:
    def __init__(self, vectors, probs):
        self.vectors, self.probs = vectors, probs

    def embed(self, idx):
        return self.vectors[idx]

    def predict_proba(self, idx):
        return self.probs[idx]


def test_strategy():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    rng = np.random.default_rng(0)
    n = 600
    vectors = rng.normal(size=(n, 20)).astype(np.float32)
    probs = rng.beta(0.5, 4, size=n)  # most functions are sure, a few are unsure
    model = FakeModel(vectors, probs)
    labelled, pool = np.arange(0, 100), np.arange(100, n)
    results = {}
    for include in (False, True):
        cfg.badge._values["include_labelled"] = include
        ctx = QueryContext(pool, labelled, 50, np.random.default_rng(3), model, cfg, None)
        chosen = get_strategy("badge").select(ctx)
        assert len(set(chosen.tolist())) == 50 and np.isin(chosen, pool).all()
        results[include] = chosen
        # The first pick is the function with the longest gradient vector.
        g = gradient_embeddings(vectors[pool], probs[pool])
        assert chosen[0] == pool[np.argmax((g ** 2).sum(1))]
    # The same seed gives the same picks.
    cfg.badge._values["include_labelled"] = False
    ctx = QueryContext(pool, labelled, 50, np.random.default_rng(3), model, cfg, None)
    assert (get_strategy("badge").select(ctx) == results[False]).all()
    # The picks are more unsure than the average pool function.
    unsure = lambda idx: np.minimum(probs[idx], 1 - probs[idx]).mean()
    assert unsure(results[False]) > unsure(pool), (unsure(results[False]), unsure(pool))
    print("ok  strategy: 50 different pool functions, first pick = longest g, repeatable, picks are more unsure than average")


if __name__ == "__main__":
    test_gradient_embeddings()
    test_example_of_the_note()
    test_strategy()
    print("ALL BADGE TESTS PASSED")
