"""Core-Set (k-center greedy): choose pool functions that are far from everything already labelled.

How it works (see plans/.../notes/Query_Strategies_Explained.md):
  1. For each pool function, find the distance to its NEAREST labelled function.
  2. Pick the pool function with the LARGEST of these distances.
  3. Treat it as labelled: the distances of the other pool functions can become smaller.
  4. Repeat until k functions are chosen.
The distance is the Euclidean distance between the function vectors (ctx.pool_embeddings()).
Squared distances give the same order, so the code uses them and never takes a square root.

Setting in the config: [core_set] normalise
  false = use the vectors as they are (default)
  true  = first scale each number to mean 0 and spread 1 (mean and spread from the pool and labelled functions)
"""

import numpy as np

from common.registry import register_strategy
from common.interfaces import Strategy


def squared_distance_to_nearest(points, centres, chunk=1024):
    """For each point: the squared Euclidean distance to its nearest centre. Shape (len(points),)."""
    points = np.asarray(points, dtype=np.float32)
    centres = np.asarray(centres, dtype=np.float32)
    p_sq = (points ** 2).sum(1)
    nearest = np.full(len(points), np.inf, dtype=np.float32)
    for start in range(0, len(centres), chunk):
        c = centres[start : start + chunk]
        d = p_sq[:, None] + (c ** 2).sum(1)[None, :] - 2.0 * points @ c.T
        nearest = np.minimum(nearest, d.min(axis=1))
    return np.maximum(nearest, 0.0)  # rounding can give tiny negative numbers


def k_center_greedy(pool_vectors, labelled_vectors, k, rng=None):
    """Positions (in pool_vectors) of the k chosen functions."""
    pool_vectors = np.asarray(pool_vectors, dtype=np.float32)
    if len(labelled_vectors):
        nearest = squared_distance_to_nearest(pool_vectors, labelled_vectors)
    else:  # nothing labelled yet: all distances are equal, so the first pick is random
        nearest = np.ones(len(pool_vectors), dtype=np.float32)
    p_sq = (pool_vectors ** 2).sum(1)
    chosen = []
    for _ in range(k):
        i = int(np.argmax(nearest))
        chosen.append(i)
        d = p_sq + p_sq[i] - 2.0 * pool_vectors @ pool_vectors[i]  # distance of every pool function to the new one
        nearest = np.minimum(nearest, np.maximum(d, 0.0))
        nearest[i] = -1.0  # never choose it again
    return np.array(chosen)


@register_strategy
class CoreSet(Strategy):
    name = "core_set"

    def select(self, ctx):
        pool_vectors = ctx.pool_embeddings()
        labelled_vectors = ctx.labelled_embeddings()
        if ctx.cfg.core_set.normalise:
            both = np.concatenate([pool_vectors, labelled_vectors])
            mean, spread = both.mean(0), both.std(0) + 1e-8
            pool_vectors = (pool_vectors - mean) / spread
            labelled_vectors = (labelled_vectors - mean) / spread
        return ctx.pool_idx[k_center_greedy(pool_vectors, labelled_vectors, ctx.k, ctx.rng)]
