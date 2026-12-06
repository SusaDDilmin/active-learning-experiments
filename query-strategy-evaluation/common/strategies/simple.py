"""Strategies that need no model vectors: Random, Entropy, Margin.

Entropy and Margin for a BINARY label rank the functions in the same way
(both depend only on how close the probability is to 0.5). The plan keeps both
as a check; they should choose the same functions.
"""

import numpy as np

from common.registry import register_strategy
from common.interfaces import Strategy


def top_k(scores, k, rng):
    """Positions of the k highest scores. Ties are broken at random."""
    order = rng.permutation(len(scores))
    ranked = order[np.argsort(-scores[order], kind="stable")]
    return ranked[:k]


@register_strategy
class Random(Strategy):
    name = "random"

    def select(self, ctx):
        return ctx.rng.choice(ctx.pool_idx, size=ctx.k, replace=False)


@register_strategy
class Entropy(Strategy):
    """Choose the functions with the highest entropy of P(vulnerable)."""

    name = "entropy"

    def select(self, ctx):
        p = np.clip(ctx.pool_probs().astype(np.float64), 1e-12, 1 - 1e-12)
        entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        return ctx.pool_idx[top_k(entropy, ctx.k, ctx.rng)]


@register_strategy
class Margin(Strategy):
    """Choose the functions with the smallest margin |P(vulnerable) - P(clean)|."""

    name = "margin"

    def select(self, ctx):
        p = ctx.pool_probs().astype(np.float64)
        margin = np.abs(p - (1 - p))
        return ctx.pool_idx[top_k(-margin, ctx.k, ctx.rng)]
