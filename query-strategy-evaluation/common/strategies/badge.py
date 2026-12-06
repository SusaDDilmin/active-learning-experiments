"""BADGE (Batch Active learning by Diverse Gradient Embeddings), binary version.

How it works (see plans/.../notes/Query_Strategies_Explained.md):
  1. For each pool function: p = P(vulnerable), h = the function vector, guess = 1 if p >= 0.5 else 0
     (the model's own guess, not the true label).
     Gradient embedding  g = (p - guess) * h.   (gradient of the output-layer weights; no bias term, as in
     the original BADGE code). Its length is large when the model is unsure and small when it is sure.
  2. The first pick is the function with the longest g.
  3. Every later pick is random. The probability is proportional to the SQUARED distance between its g
     and the g of the nearest function chosen so far. The distances are updated after every pick.
The distances use g, not h.

Setting in the config: [badge] include_labelled
  false = only the functions chosen in this round are centres (original BADGE)
  true  = the labelled functions are also centres from the start
"""

import numpy as np

from common.registry import register_strategy
from common.interfaces import Strategy
from common.strategies.core_set import squared_distance_to_nearest


def gradient_embeddings(h, p):
    """g = (p - guess) * h for every function. h has shape (n, size), p has shape (n,)."""
    p = np.asarray(p, dtype=np.float32)
    guess = (p >= 0.5).astype(np.float32)
    return ((p - guess)[:, None] * np.asarray(h, dtype=np.float32)).astype(np.float32)


def badge_select(g, k, rng, labelled_g=None):
    """Positions (in g) of the k chosen functions."""
    g = np.asarray(g, dtype=np.float32)
    sq = (g ** 2).sum(1)

    def distance_to(i):
        return np.maximum(sq + sq[i] - 2.0 * g @ g[i], 0.0)

    first = int(np.argmax(sq))  # the longest gradient vector
    chosen = [first]
    d2 = distance_to(first).astype(np.float64)
    if labelled_g is not None and len(labelled_g):
        d2 = np.minimum(d2, squared_distance_to_nearest(g, labelled_g).astype(np.float64))
    for _ in range(k - 1):
        d2[chosen] = 0.0  # a chosen function cannot be chosen again
        total = d2.sum()
        if total <= 0:  # all distances are 0 (identical vectors): choose among the rest at random
            rest = np.setdiff1d(np.arange(len(g)), chosen)
            i = int(rng.choice(rest))
        else:
            i = int(rng.choice(len(g), p=d2 / total))
        chosen.append(i)
        d2 = np.minimum(d2, distance_to(i))
    return np.array(chosen)


@register_strategy
class Badge(Strategy):
    name = "badge"

    def select(self, ctx):
        g = gradient_embeddings(ctx.pool_embeddings(), ctx.pool_probs())
        labelled_g = None
        if ctx.cfg.badge.include_labelled:
            labelled_g = gradient_embeddings(ctx.labelled_embeddings(), ctx.labelled_probs())
        return ctx.pool_idx[badge_select(g, ctx.k, ctx.rng, labelled_g)]
