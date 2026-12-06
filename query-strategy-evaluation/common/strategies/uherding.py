"""Uncertainty Herding (Bae, Oliveira, Sutherland; ICLR 2025), binary version.

How it works (see plans/.../notes/Query_Strategies_Explained.md, part "Uncertainty Herding"):
  1. Temperature tau. Try each candidate tau. For every VALIDATION function:
        p = sigmoid(logit / tau),  confidence = max(p, 1 - p),  the guess is "vulnerable" if logit >= 0.
     Compute the ECE (10 equal-width bins from 0.5 to 1.0). Keep the tau with the lowest ECE.
  2. Uncertainty of every pool function n:  U(n) = 1 - |P(vulnerable) - P(clean)| = 1 - |2p - 1|,
     with p = sigmoid(logit / tau).
  3. Similarity  k(a, b) = exp(-distance(g(a), g(b))^2 / sigma^2), where g is the FIXED vector of a
     function (the mean of its CodeBERT node vectors) and
     sigma = the q-th percentile of the nearest-neighbour distances among the labelled functions
     (exact copies ignored). q = [uherding] sigma_percentile, default 10. q = 0 is the paper's rule
     (the smallest non-zero distance). Changed on 2026-12-07: with q = 0 one near-copy pair made sigma
     about 0.001 on ReVeal, the kernel was the identity matrix and the strategy became pure uncertainty sampling.
     k_n = the highest similarity between pool function n and any labelled function.
  4. gain(x) = (1 / N) * sum over all pool functions n (including x itself) of  U(n) * max(k(n, x) - k_n, 0).
  5. Choose the x with the highest gain. Update k_n = max(k_n, k(n, x)). Repeat until k functions are chosen.

Step 5 uses "lazy greedy". The gain of a candidate can only fall when more functions are chosen
(the gain is a facility-location function), so an old gain is an upper bound. The result is the same
as recomputing every gain after every pick, but much faster.

Settings in the config, section [uherding]: tau_candidates, ece_bins, normalise, sigma_percentile.
The strategy writes tau, ece, sigma and the mean similarity of every round into the result file.
"""

import heapq

import numpy as np

from common.interfaces import Strategy
from common.registry import register_strategy
from common.strategies.core_set import squared_distance_to_nearest


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


# --------------------------------------------------------------------------- step 1: tau

def expected_calibration_error(confidence, correct, n_bins=10):
    """ECE = sum over bins of (n_bin / N) * |accuracy of the bin - mean confidence of the bin|.
    The confidence of a binary guess is always in [0.5, 1], so the bins are equal-width over [0.5, 1]."""
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = which == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def choose_tau(logits, labels, candidates, n_bins=10):
    """The candidate tau with the lowest ECE on these functions (the first one if two are equal).
    Returns (tau, ece). The guess (and so the accuracy) does not depend on tau; only the confidence does."""
    logits = np.asarray(logits, dtype=np.float64)
    right = ((logits >= 0).astype(np.int64) == np.asarray(labels)).astype(np.float64)
    best = None
    for tau in candidates:
        p = sigmoid(logits / tau)
        ece = expected_calibration_error(np.maximum(p, 1.0 - p), right, n_bins)
        if best is None or ece < best[1]:
            best = (float(tau), ece)
    return best


# --------------------------------------------------------------------------- step 2: U

def uncertainty(logits, tau):
    """U = 1 - |P(vulnerable) - P(clean)| = 1 - |2p - 1|, with p = sigmoid(logit / tau). Between 0 and 1."""
    p = sigmoid(np.asarray(logits, dtype=np.float64) / tau)
    return 1.0 - np.abs(2.0 * p - 1.0)


# --------------------------------------------------------------------------- step 3: sigma and k

def prepare_vectors(g_pool, g_labelled, normalise=False):
    """Float64 copies of the vectors. normalise=True scales every vector to length 1.
    All vectors are shifted by the mean of the pool (distances stay the same; the shift only
    makes the float32 arithmetic later more exact)."""
    g_pool = np.asarray(g_pool, dtype=np.float64)
    g_labelled = np.asarray(g_labelled, dtype=np.float64)
    if normalise:
        g_pool = g_pool / np.maximum(np.linalg.norm(g_pool, axis=1, keepdims=True), 1e-12)
        g_labelled = g_labelled / np.maximum(np.linalg.norm(g_labelled, axis=1, keepdims=True), 1e-12)
    centre = g_pool.mean(0)
    return g_pool - centre, g_labelled - centre


def smallest_nonzero_distance(g):
    """The smallest distance between two different vectors of g (identical copies are ignored).
    None if there are fewer than 2 different vectors."""
    u = np.unique(np.asarray(g, dtype=np.float64), axis=0)  # removes exact copies
    if len(u) < 2:
        return None
    sq = (u ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (u @ u.T), 0.0)
    np.fill_diagonal(d2, np.inf)
    # The matrix formula is not exact for very close vectors, so the closest pairs are measured again directly.
    n_check = min(20, d2.size - 1)
    best = None
    for flat in np.argpartition(d2.ravel(), n_check)[: n_check + 1]:
        i, j = divmod(int(flat), len(u))
        if i != j:
            d = float(np.linalg.norm(u[i] - u[j]))
            if d > 0 and (best is None or d < best):
                best = d
    return best


def sigma_from_percentile(g, q):
    """sigma = the q-th percentile (0 to 100) of the nearest-neighbour distances among the vectors of g.
    Each vector has one nearest neighbour (another, different vector; exact copies are ignored).
    q = 0 gives the smallest non-zero distance (the paper's rule). None if there are fewer than 2 different vectors."""
    if q <= 0:
        return smallest_nonzero_distance(g)
    u = np.unique(np.asarray(g, dtype=np.float64), axis=0)  # removes exact copies
    if len(u) < 2:
        return None
    sq = (u ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (u @ u.T), 0.0)
    np.fill_diagonal(d2, np.inf)
    nearest = np.sqrt(d2.min(1))
    sigma = float(np.percentile(nearest, q))
    return sigma if sigma > 0 else smallest_nonzero_distance(u)


def similarity_matrix(g, sigma, block=1024):
    """K[i, j] = exp(-distance(g_i, g_j)^2 / sigma^2) for all pairs of g. float32, shape (n, n)."""
    g = np.asarray(g, dtype=np.float32)
    n = len(g)
    sq = (g ** 2).sum(1)
    inv = np.float32(1.0 / sigma ** 2)
    k = np.empty((n, n), dtype=np.float32)
    for start in range(0, n, block):
        stop = min(start + block, n)
        d2 = sq[:, None] + sq[None, start:stop] - 2.0 * (g @ g[start:stop].T)
        np.maximum(d2, 0.0, out=d2)
        k[:, start:stop] = np.exp(-d2 * inv)
    np.fill_diagonal(k, 1.0)  # a function is exactly as similar to itself as possible
    return k


def covered_by_labelled(g_pool, g_labelled, sigma):
    """k_n for every pool function: the highest similarity to a labelled function."""
    d2 = squared_distance_to_nearest(g_pool, g_labelled)
    return np.exp(-d2.astype(np.float64) / sigma ** 2).astype(np.float32)


# --------------------------------------------------------------------------- steps 4 and 5: gain and choice

def all_gains(k, u, k_n, block=1024):
    """gain(x) for every candidate x. k is the (n, n) similarity matrix (symmetric)."""
    n = len(u)
    u = np.asarray(u, dtype=np.float32)
    gains = np.empty(n, dtype=np.float64)
    for start in range(0, n, block):
        stop = min(start + block, n)
        gains[start:stop] = np.maximum(k[start:stop] - k_n[None, :], 0.0) @ u / n
    return gains


def uherding_select(k, u, k_n, count, rng):
    """Positions (in u) of the `count` chosen functions. Lazy greedy on the gain."""
    n = len(u)
    u32 = np.asarray(u, dtype=np.float32)
    k_n = np.array(k_n, dtype=np.float32)  # a copy: it is updated after every pick
    gains = all_gains(k, u32, k_n)
    heap = [(-float(gains[x]), x, 0) for x in range(n)]  # (minus the gain, candidate, number of picks when it was computed)
    heapq.heapify(heap)
    chosen = []
    while len(chosen) < count:
        minus_gain, x, picks_then = heapq.heappop(heap)
        if picks_then != len(chosen):  # an old gain: compute it again with the current k_n
            fresh = float(np.maximum(k[x] - k_n, 0.0) @ u32) / n
            heapq.heappush(heap, (-fresh, x, len(chosen)))
            continue
        if -minus_gain <= 0.0:  # no candidate can add anything: take the rest at random
            rest = np.setdiff1d(np.arange(n), chosen)
            chosen += [int(i) for i in rng.choice(rest, count - len(chosen), replace=False)]
            break
        chosen.append(x)
        k_n = np.maximum(k_n, k[x])
    return np.array(chosen)


@register_strategy
class UncertaintyHerding(Strategy):
    name = "uherding"
    extra_columns = ["uh_tau", "uh_ece", "uh_sigma", "uh_mean_similarity"]

    def select(self, ctx):
        c = ctx.cfg.uherding
        tau, ece = choose_tau(ctx.val_logits(), ctx.val_labels(), c.tau_candidates, c.ece_bins)
        u = uncertainty(ctx.pool_logits(), tau)

        g_pool, g_labelled = prepare_vectors(ctx.pool_features(), ctx.labelled_features(), c.normalise)
        sigma = sigma_from_percentile(g_labelled, c.sigma_percentile)
        if sigma is None:
            raise ValueError("Uncertainty Herding needs at least 2 different labelled vectors to set sigma")
        k = similarity_matrix(g_pool, sigma)
        k_n = covered_by_labelled(g_pool, g_labelled, sigma)

        chosen = uherding_select(k, u, k_n, ctx.k, ctx.rng)
        self.info = {
            "uh_tau": tau,
            "uh_ece": round(ece, 4),
            "uh_sigma": sigma,
            "uh_mean_similarity": float(k.mean(dtype=np.float64)),
        }
        return ctx.pool_idx[chosen]
