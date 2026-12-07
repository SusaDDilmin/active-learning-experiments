"""Tests of the SearchNet loss and of the real SearchNet (graph network). Needs torch and the ReVeal vectors: run on the server.

Run from the folder query-strategy-evaluation/:    python tests/test_searchnet.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import load_config  # noqa: E402
from models.vul_gnn.searchnet import searchnet_loss  # noqa: E402


def test_loss_formula():
    votes = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    losses = torch.tensor([2.0, 1.0, 5.0])
    zero = torch.zeros(3, 4)  # every weight = sigmoid(0) = 0.5
    total, main, pen = searchnet_loss(zero, votes, losses, penalty_weight=3.0)
    # score = 0.5 x number of votes = [1.0, 0.5, 0.0]; mean score = 0.5 = the target (half of the mean votes 1.0)
    assert abs(float(main) - (-(2.0 * 1.0 + 1.0 * 0.5 + 5.0 * 0.0) / 3)) < 1e-6
    assert abs(float(pen)) < 1e-9  # the equal mix is exactly on target: no penalty
    assert abs(float(total) - float(main)) < 1e-9
    # All weights up: the mean score doubles, so the penalty is (2 - 1)^2 = 1.
    _, _, pen = searchnet_loss(torch.full((3, 4), 40.0), votes, losses, 3.0)
    assert abs(float(pen) - 1.0) < 1e-4
    # Nobody voted: no NaN, no penalty.
    total, _, pen = searchnet_loss(zero, torch.zeros(3, 4), losses, 3.0)
    assert float(pen) == 0.0 and not torch.isnan(total)
    print("ok  loss: equal mix is on target, doubling the weights costs (2-1)^2, no votes is safe")


def test_penalty_is_needed():
    # Free logits for 300 functions. Without the penalty every weight that has a vote goes up (the mean score doubles).
    # A larger lambda holds the mean score closer to the target. The score follows the loss when lambda > 0.
    g = torch.Generator().manual_seed(0)
    n = 300
    votes = (torch.rand(n, 4, generator=g) < 0.3).float()
    losses = torch.rand(n, generator=g) * 2
    ratios = {}
    for lam in (0.0, 1.0, 10.0):
        logits = torch.zeros(n, 4, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.05)
        for _ in range(400):
            loss, _, _ = searchnet_loss(logits, votes, losses, lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
        w = torch.sigmoid(logits).detach()
        score = (w * votes).sum(1)
        ratios[lam] = float(score.mean() / (0.5 * votes.sum(1).mean()))
        has_vote = votes.sum(1) > 0
        corr = float(np.corrcoef(score[has_vote].numpy(), losses[has_vote].numpy())[0, 1])
        print(f"    lambda {lam:>4}: mean score / target = {ratios[lam]:.2f}, correlation of score and loss = {corr:.2f}")
        if lam > 0:
            assert corr > 0.5, corr  # the score follows the loss
    assert ratios[0.0] > 1.8  # no penalty: all weights go to 1
    assert ratios[0.0] > ratios[1.0] > ratios[10.0]  # a larger lambda holds the mass closer to the target
    assert ratios[10.0] < 1.1
    print("ok  penalty: without it every weight goes up (mean score x2); a larger lambda keeps the mean near the target; the score follows the loss")


def test_real_searchnet():
    from datasets.reveal.adapter import ReVealGraphs
    from models.vul_gnn.wrapper import VulGNN

    cfg = load_config(ROOT / "configs" / "reveal.toml")
    ds = ReVealGraphs(cfg, ROOT)
    model = VulGNN(ds, cfg)
    labels = ds.labels
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.where(labels == 1)[0], 50, replace=False),
                                  rng.choice(np.where(labels == 0)[0], 50, replace=False)]))
    net = model.make_weight_net(4, seed=1)
    w0 = net.predict_weights(idx)
    assert w0.shape == (100, 4) and np.allclose(w0, 0.5)  # untrained: an equal mix
    # Task: all four candidates voted for every function; the loss is high for vulnerable and low for clean functions.
    # SearchNet should learn higher weights for the vulnerable ones (it can read the graph).
    votes = np.ones((100, 4), dtype=np.float32)
    losses = np.where(labels[idx] == 1, 2.0, 0.2)
    t0 = time.time()
    # lambda 1 is too small here (all weights go to 1). The learning rate is 1e-3, not the 1e-4 of the config, so that 100 functions are enough to see learning.
    info = net.fit(idx, votes, losses, epochs=60, learning_rate=1e-3, batch_size=32, penalty_weight=10.0)
    seconds = time.time() - t0
    w = net.predict_weights(idx)
    assert ((w > 0) & (w < 1)).all()
    pos, neg = w[labels[idx] == 1].mean(), w[labels[idx] == 0].mean()
    print(f"    SearchNet: loss {info['loss_start']:.3f} -> {info['loss_end']:.3f}; mean weight vulnerable {pos:.3f}, clean {neg:.3f}; {seconds:.0f} s for 60 epochs on 100 functions")
    assert info["loss_end"] < info["loss_start"]
    print(f"    mean score / target at the end: {(w * votes).sum(1).mean() / (0.5 * votes.sum(1).mean()):.2f}")
    assert pos > neg + 0.05, (pos, neg)
    print("ok  real SearchNet: starts at weight 0.5, the loss falls, vulnerable functions get higher weights")


if __name__ == "__main__":
    test_loss_formula()
    test_penalty_is_needed()
    test_real_searchnet()
    print("ALL SEARCHNET TESTS PASSED")
