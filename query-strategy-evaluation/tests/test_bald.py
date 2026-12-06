"""Tests for the BALD strategy. Needs only numpy (no GPU, no scikit-learn).

Run from the folder query-strategy-evaluation/:    python tests/test_bald.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import load_config  # noqa: E402
from common.interfaces import QueryContext  # noqa: E402
from common.registry import get_strategy  # noqa: E402
from common.strategies.bald import bald_scores  # noqa: E402


def three_functions():
    x = np.full(10, 0.50)  # always unsure
    y = np.array([0.10] * 5 + [0.90] * 5)  # changes its mind
    z = np.full(10, 0.05)  # always sure
    return np.stack([x, y, z], axis=1)  # shape (10, 3)


def test_example_of_the_note():
    score = bald_scores(three_functions())
    assert abs(score[0]) < 1e-9 and abs(score[2]) < 1e-9
    assert abs(score[1] - 0.368) < 0.001, score[1]
    print("ok  the example of the note: X 0.000, Y 0.368, Z 0.000")


class FakeModel:
    def __init__(self, probs):
        self.probs = probs  # (T, n)

    def predict_proba_mc(self, idx, n_samples):
        assert n_samples == 10
        return self.probs[:, idx]


def test_strategy_prefers_disagreement():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    rng = np.random.default_rng(0)
    n = 300
    probs = np.stack([np.full(n, 0.5) + 0 * rng.random(n)] * 10)  # everyone always unsure (BALD 0) ...
    disagree = rng.choice(n, size=20, replace=False)
    probs[:5, disagree] = 0.05  # ... except 20 functions where the 10 answers split
    probs[5:, disagree] = 0.95
    pool = np.arange(n)
    ctx = QueryContext(pool, np.array([], dtype=int), 20, np.random.default_rng(1), FakeModel(probs), cfg, None)
    chosen = get_strategy("bald").select(ctx)
    assert set(chosen.tolist()) == set(disagree.tolist())
    print("ok  strategy chooses exactly the 20 functions where the answers disagree")


if __name__ == "__main__":
    test_example_of_the_note()
    test_strategy_prefers_disagreement()
    print("ALL BALD TESTS PASSED")
