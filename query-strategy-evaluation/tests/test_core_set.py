"""Tests for the Core-Set strategy. Needs only numpy (no GPU, no scikit-learn).

Run from the folder query-strategy-evaluation/:    python tests/test_core_set.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import load_config  # noqa: E402
from common.interfaces import QueryContext  # noqa: E402
from common.registry import get_strategy  # noqa: E402
from common.strategies.core_set import k_center_greedy  # noqa: E402


def test_line_example():
    # The example of the note: labelled at 0, pool at 1, 2, 9, 10, 20, 21, choose 3 -> F (21), D (10), B (2).
    pool = np.array([[1], [2], [9], [10], [20], [21]], dtype=np.float32)
    labelled = np.array([[0]], dtype=np.float32)
    assert k_center_greedy(pool, labelled, 3).tolist() == [5, 3, 1]
    print("ok  the example of the note: F, D, B")


def brute_force(pool, labelled, k):
    centres = [row for row in labelled]
    chosen = []
    for _ in range(k):
        best, best_d = -1, -1.0
        for i, p in enumerate(pool):
            if i in chosen:
                continue
            d = min(float(((p - c) ** 2).sum()) for c in centres)
            if d > best_d:
                best, best_d = i, d
        chosen.append(best)
        centres.append(pool[best])
    return chosen


def test_against_brute_force():
    rng = np.random.default_rng(0)
    pool = rng.normal(size=(300, 8)).astype(np.float32)
    labelled = rng.normal(size=(40, 8)).astype(np.float32)
    assert k_center_greedy(pool, labelled, 25).tolist() == brute_force(pool, labelled, 25)
    print("ok  same picks as a slow, simple version")


class FakeModel:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, idx):
        return self.vectors[idx]


def test_strategy():
    cfg = load_config(ROOT / "configs" / "reveal.toml")
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(500, 12)).astype(np.float32) * rng.uniform(0.1, 5, size=12).astype(np.float32)
    labelled = np.arange(0, 50)
    pool = np.arange(50, 500)
    results = {}
    for normalise in (False, True):
        cfg.core_set._values["normalise"] = normalise
        ctx = QueryContext(pool, labelled, 40, np.random.default_rng(0), FakeModel(vectors), cfg, None)
        chosen = get_strategy("core_set").select(ctx)
        assert len(set(chosen.tolist())) == 40 and np.isin(chosen, pool).all()
        results[normalise] = set(chosen.tolist())
    assert results[False] != results[True]  # normalising changes the picks when the scales differ
    print("ok  strategy: 40 different pool functions; the normalise setting changes the picks")


if __name__ == "__main__":
    test_line_example()
    test_against_brute_force()
    test_strategy()
    print("ALL CORE-SET TESTS PASSED")
