"""Short test for AutoAL: which penalty weight (lambda) and how many SearchNet epochs? (plan.md, item 7, T2 and T3)

    python scripts/autoal_check.py --config configs/reveal.toml --seed 0

It builds two states of one seed: the start set (200 labelled functions) and a middle state
(start set + 5 batches of 200 random functions = 1,200 labelled). For each state it does the pretend part of an AutoAL round:
the halves, FitNet, its losses, the votes of the four candidates. Then it splits the pretend pool into a training part (80%)
and a held-out part (20%). For every setting it trains SearchNet on the training part and measures, on the HELD-OUT part:
  ratio    mean score / target      (1.0 = the same mass as the equal mix; much above 1 = the weights are saturating)
  mean_w   mean weight              (0.5 = equal mix; near 0 or 1 = saturated)
  spearman rank correlation between the score and FitNet's loss
  overlap  share of the top 10% by loss that are also in the top 10% by score (the equal mix is the baseline)
Only these numbers are used to choose the settings. The labels of the real pool and the scores of the test set are not used.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import load_config  # noqa: E402
from common.interfaces import QueryContext  # noqa: E402
from common.registry import get_dataset_class, get_model_class  # noqa: E402
from common.splits import make_start_set, stratified_split  # noqa: E402
from common.strategies.autoal import CANDIDATES, bce_losses, candidate_votes, stratified_halves  # noqa: E402
from common.strategies.simple import top_k  # noqa: E402


def ranks(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64)


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pretend_part(cfg, dataset, model, labelled, val, seed, tag):
    """FitNet on the first half, losses and votes on the second half."""
    labels = np.asarray(dataset.labels)
    rng = np.random.default_rng([seed, 99, tag])
    h1, h2 = stratified_halves(labelled, labels, rng)
    fit = model.new_instance()
    fit.reset(seed * 1000 + tag)
    info = fit.train(h1, val)
    losses = bce_losses(fit.predict_logits(h2), labels[h2])
    k_pre = max(1, int(round(cfg.autoal.pretend_vote_fraction * len(h2))))
    ctx = QueryContext(h2, h1, k_pre, np.random.default_rng([seed, 98, tag]), fit, cfg, dataset, val_idx=val)
    votes = candidate_votes(ctx, h2)
    return h2, losses, votes, info


def evaluate(model, idx_train, idx_held, votes, losses, pos_train, pos_held, lam, epochs, lr, cfg, seed):
    a = cfg.autoal
    net = model.make_weight_net(len(CANDIDATES), seed)
    t0 = time.time()
    info = net.fit(idx_train, votes[pos_train], losses[pos_train], epochs, lr,
                   a.searchnet_batch_size, lam)
    seconds = time.time() - t0
    w = net.predict_weights(idx_held)
    return info, seconds, w


def report_row(label, w, votes_h, losses_h, info=None, seconds=None):  # label up to 26 characters
    score = (w * votes_h).sum(1)
    target = 0.5 * votes_h.sum(1).mean()
    ratio = score.mean() / target if target > 0 else float("nan")
    k = max(1, int(round(0.10 * len(losses_h))))
    by_loss = set(np.argsort(-losses_h, kind="stable")[:k].tolist())
    by_score = set(np.argsort(-score, kind="stable")[:k].tolist())
    overlap = len(by_loss & by_score) / k
    loss_txt = f"{info['loss_start']:.3f} -> {info['loss_end']:.3f}" if info else "-"
    sec_txt = f"{seconds:.0f}" if seconds is not None else "-"
    print(f"{label:<26}{ratio:>7.2f}{w.mean():>8.3f}{spearman(score, losses_h):>10.3f}{overlap:>9.2f}  {loss_txt:<18}{sec_txt:>5}")
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--learning-rates", nargs="+", type=float, default=[1e-4, 1e-3])
    ap.add_argument("--epochs", nargs="+", type=int, default=[50, 100])
    ap.add_argument("--lambdas", nargs="+", type=float, default=[3.0, 10.0])
    args = ap.parse_args()
    cfg = load_config(args.config)
    dataset = get_dataset_class(cfg.run.dataset)(cfg, ROOT)
    model = get_model_class(cfg.run.model)(dataset, cfg)
    labels = np.asarray(dataset.labels)
    al = cfg.active_learning
    pool, val, test = stratified_split(labels, cfg.data.pool_fraction, cfg.data.validation_fraction, cfg.data.test_fraction, args.seed)
    start = make_start_set(pool, labels, al.start_size, al.start_positive, args.seed)
    rng = np.random.default_rng([args.seed, 5])
    rest = np.setdiff1d(pool, start)
    middle = np.sort(np.concatenate([start, rng.choice(rest, 5 * al.query_size, replace=False)]))

    for tag, (name, labelled) in enumerate([("start set", start), ("middle state", middle)]):
        t0 = time.time()
        h2, losses, votes, fit_info = pretend_part(cfg, dataset, model, labelled, val, args.seed, tag)
        print(f"\n=== {name}: {len(labelled)} labelled, pretend pool {len(h2)} ({int(labels[h2].sum())} vulnerable), "
              f"FitNet val PR-AUC {fit_info['best_val_pr_auc']:.3f}, epochs {fit_info['epochs']}, "
              f"votes per candidate {votes.sum(0).astype(int).tolist()} ({time.time() - t0:.0f} s)")
        order = np.random.default_rng([args.seed, 7, tag]).permutation(len(h2))
        n_held = max(10, len(h2) // 5)
        pos_held, pos_train = np.sort(order[:n_held]), np.sort(order[n_held:])
        idx_train, idx_held = h2[pos_train], h2[pos_held]
        print(f"train part {len(pos_train)}, held-out part {len(pos_held)}")
        print(f"{'setting':<26}{'ratio':>7}{'mean_w':>8}{'spearman':>10}{'overlap':>9}  {'SearchNet loss':<18}{'sec':>5}")
        report_row("equal mix (baseline)", np.full((len(pos_held), len(CANDIDATES)), 0.5), votes[pos_held], losses[pos_held])
        for lr in args.learning_rates:
            for epochs in args.epochs:
                for lam in args.lambdas:
                    info, seconds, w = evaluate(model, idx_train, idx_held, votes, losses, pos_train, pos_held, lam, epochs, lr, cfg, args.seed)
                    report_row(f"lr {lr:g} lam {lam:g} ep {epochs}", w, votes[pos_held], losses[pos_held], info, seconds)


if __name__ == "__main__":
    main()
