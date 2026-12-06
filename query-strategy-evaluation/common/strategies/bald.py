"""BALD (Bayesian Active Learning by Disagreement) with MC Dropout.

How it works (see plans/.../notes/Query_Strategies_Explained.md):
  1. Ask the model [bald] mc_samples times (10) about every pool function, with dropout switched on.
     This gives T different probabilities for each function (ctx.pool_probs_mc).
  2. BALD score = entropy of the AVERAGE probability  minus  the AVERAGE of the entropies of the T probabilities.
  3. Choose the functions with the highest score.
A function where the T answers jump around gets a high score. A function where the model always says
about 0.5 (ambiguous data) gets a score near 0, and so does a function where the model is always sure.

In our network the dropout is only before the output layer (decided 2026-12-07).
"""

import numpy as np

from common.registry import register_strategy
from common.interfaces import Strategy
from common.strategies.simple import top_k


def binary_entropy(p):
    """Entropy (natural logarithm) of P(vulnerable) = p. Works on arrays."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def bald_scores(probs):
    """probs has shape (T, n): T answers for each of n functions. Returns n BALD scores."""
    return binary_entropy(probs.mean(axis=0)) - binary_entropy(probs).mean(axis=0)


@register_strategy
class Bald(Strategy):
    name = "bald"

    def select(self, ctx):
        probs = ctx.pool_probs_mc(ctx.cfg.bald.mc_samples)
        return ctx.pool_idx[top_k(bald_scores(probs), ctx.k, ctx.rng)]
