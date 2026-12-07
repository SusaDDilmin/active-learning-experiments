"""AutoAL (Wang, Zhan, Huang; ICML 2025): learn how to mix other query strategies, a different mix for each function.

Our version (plans/.../notes/Query_Strategies_Explained.md, part AutoAL; all points decided 2026-12-07):
  Candidates (D1): Entropy, BALD, Core-Set, BADGE (our own strategies).
  Networks (D2): the task model T, FitNet and SearchNet are three full graph networks.
  One round:
    1. Split the labelled set into two halves H1 and H2 (each keeps the share of vulnerable functions).
    2. FitNet = a new model, trained on H1 only (the same recipe as T: early stopping on the validation set).
       Its loss on every function of H2 says how hard the function is for a model that has not seen it.
       H2 is the "pretend pool".
    3. Pretend votes (D5, T4): the candidates work on the pretend pool with FitNet as the model and H1 as the
       labelled set. Each candidate picks the top `pretend_vote_fraction` (10%) of H2. Vote = 1 if picked, else 0.
    4. SearchNet (T2, T3) learns to give weights so that  score = sum of (weight x vote)  is high where
       FitNet's loss is high (see models/vul_gnn/searchnet.py for the loss).
    5. Real votes: the candidates work on the real pool with T (the main model) as the model. Each picks its
       top `query_size` (200) functions.
    6. SearchNet gives the weights of the pool functions. The `query_size` functions with the highest score are chosen.
  The strategy "autoal_equal" is the control: it skips step 4, so every weight is 0.5 (an equal mix of the candidates).

Columns written to the result file in every round (Strategy.extra_columns):
  autoal_w_<candidate>  mean weight of the candidate over the chosen functions
  autoal_v_<candidate>  share of the chosen functions that the candidate voted for
  autoal_sn_loss_start / autoal_sn_loss_end  mean SearchNet loss in the first and in the last epoch
  autoal_overlap        share of the highest-loss functions of the pretend pool that are also among the highest-score functions
  autoal_fit_val_pr_auc validation PR-AUC of FitNet (how good the helper model is)
"""

import numpy as np

from common.interfaces import QueryContext, Strategy
from common.registry import STRATEGIES, register_strategy
from common.strategies.simple import top_k

CANDIDATES = ("entropy", "bald", "core_set", "badge")


def stratified_halves(idx, labels, rng):
    """Split idx into two halves; each class (vulnerable, clean) is split in half. Both halves sorted."""
    idx = np.asarray(idx)
    first, second = [], []
    for value in (0, 1):
        part = rng.permutation(idx[np.asarray(labels)[idx] == value])
        a, b = np.array_split(part, 2)
        first.append(a)
        second.append(b)
    return np.sort(np.concatenate(first)), np.sort(np.concatenate(second))


def bce_losses(logits, labels):
    """Binary cross-entropy of every function (stable): log(1 + e^z) - y z."""
    z = np.asarray(logits, dtype=np.float64)
    return np.logaddexp(0.0, z) - np.asarray(labels, dtype=np.float64) * z


def candidate_votes(context, pool_idx):
    """0/1 votes of the candidates for the functions of pool_idx: shape (len(pool_idx), number of candidates).
    Every candidate picks context.k functions with the model and the labelled set of `context`."""
    votes = np.zeros((len(pool_idx), len(CANDIDATES)), dtype=np.float32)
    for j, name in enumerate(CANDIDATES):
        picked = np.asarray(STRATEGIES[name]().select(context))
        votes[:, j] = np.isin(pool_idx, picked)
    return votes


@register_strategy
class AutoAL(Strategy):
    name = "autoal"
    train_searchnet = True
    extra_columns = (
        [f"autoal_w_{c}" for c in CANDIDATES] + [f"autoal_v_{c}" for c in CANDIDATES]
        + ["autoal_sn_loss_start", "autoal_sn_loss_end", "autoal_overlap", "autoal_fit_val_pr_auc"]
    )

    def select(self, ctx):
        cfg = ctx.cfg.autoal
        rng = ctx.rng
        labels = np.asarray(ctx.dataset.labels)

        def child_rng():
            return np.random.default_rng(int(rng.integers(2 ** 32)))

        # 1-2. Halves, FitNet on the first half, its losses on the second half (the pretend pool).
        h1, h2 = stratified_halves(ctx.labelled_idx, labels, rng)
        fit = ctx.model.new_instance()
        fit.reset(int(rng.integers(2 ** 31 - 1)))
        fit_info = fit.train(h1, ctx.val_idx)
        losses = bce_losses(fit.predict_logits(h2), labels[h2])

        # 3. Pretend votes.
        k_pre = max(1, int(round(cfg.pretend_vote_fraction * len(h2))))
        pretend = QueryContext(h2, h1, k_pre, child_rng(), fit, ctx.cfg, ctx.dataset, val_idx=ctx.val_idx)
        votes_pre = candidate_votes(pretend, h2)

        # 4. SearchNet (or, for the control, nothing: every weight is 0.5).
        sn_info = {"loss_start": "", "loss_end": ""}
        if self.train_searchnet:
            net = ctx.model.make_weight_net(len(CANDIDATES), int(rng.integers(2 ** 31 - 1)))
            sn_info = net.fit(h2, votes_pre, losses, cfg.searchnet_epochs, cfg.searchnet_learning_rate,
                              cfg.searchnet_batch_size, cfg.penalty_weight)
            weights = lambda idx: net.predict_weights(idx)  # noqa: E731
        else:
            weights = lambda idx: np.full((len(idx), len(CANDIDATES)), 0.5, dtype=np.float32)  # noqa: E731

        # How well does the score follow FitNet's loss on the pretend pool?
        score_pre = (weights(h2) * votes_pre).sum(1)
        by_score = set(top_k(score_pre, k_pre, child_rng()).tolist())
        by_loss = set(top_k(losses, k_pre, child_rng()).tolist())
        overlap = len(by_score & by_loss) / k_pre

        # 5-6. Real votes with the main model, weights from SearchNet, choose the highest scores.
        real = QueryContext(ctx.pool_idx, ctx.labelled_idx, ctx.k, child_rng(), ctx.model, ctx.cfg, ctx.dataset,
                            val_idx=ctx.val_idx)
        votes = candidate_votes(real, ctx.pool_idx)
        w = weights(ctx.pool_idx)
        chosen = top_k((w * votes).sum(1), ctx.k, ctx.rng)

        self.info = {"autoal_sn_loss_start": sn_info["loss_start"], "autoal_sn_loss_end": sn_info["loss_end"],
                     "autoal_overlap": round(overlap, 4), "autoal_fit_val_pr_auc": round(fit_info["best_val_pr_auc"], 4)}
        for j, c in enumerate(CANDIDATES):
            self.info[f"autoal_w_{c}"] = float(w[chosen, j].mean())
            self.info[f"autoal_v_{c}"] = float(votes[chosen, j].mean())
        return ctx.pool_idx[chosen]


@register_strategy
class AutoALEqual(AutoAL):
    """Control: the same as AutoAL, but SearchNet is not trained (every weight is 0.5, an equal mix)."""

    name = "autoal_equal"
    train_searchnet = False
