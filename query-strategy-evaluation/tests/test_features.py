"""Test of the fixed function vector g (the mean of the node vectors). Needs torch (run it on the server).

Run from the folder query-strategy-evaluation/:    python tests/test_features.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets.reveal.adapter import ReVealGraphs  # noqa: E402


def test_function_features():
    ds = ReVealGraphs.__new__(ReVealGraphs)  # build by hand, without files
    ds.labels = np.array([0, 1, 0])
    ds.node_ptr = torch.tensor([0, 2, 3, 6])  # function 0 has 2 nodes, function 1 has 1, function 2 has 3
    ds.x = torch.tensor([[1, 0, 2], [3, 4, 2], [5, 5, 5], [0, 0, 0], [3, 3, 3], [6, 0, 3]], dtype=torch.float16)
    ds.device = "cpu"
    ds._features = None
    for chunk in (1000, 2):  # also when the functions are cut into several chunks
        ds._features = None
        g = ds.function_features(chunk=chunk)
        expected = np.array([[2, 2, 2], [5, 5, 5], [3, 1, 2]], dtype=np.float32)
        assert g.dtype == np.float32 and g.shape == (3, 3) and np.allclose(g, expected), (chunk, g)
    assert ds.function_features() is ds._features  # computed once, then kept
    print("ok  g = the mean of the node vectors of each function (also in chunks)")


if __name__ == "__main__":
    test_function_features()
    print("ALL FEATURE TESTS PASSED")
