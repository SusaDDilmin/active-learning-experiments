"""Split the functions into pool, validation and test, and make the start set.

Both depend only on the seed. So all strategies of one seed get the same split and the
same start set.
"""

import numpy as np


def stratified_split(labels, pool_fraction, validation_fraction, test_fraction, seed):
    """Split the numbers 0 ... n-1 into pool, validation and test.
    Each part keeps the same share of vulnerable functions (stratified).
    Returns three sorted numpy arrays."""
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("stratified_split needs one binary label per function (shape (n,))")
    if abs(pool_fraction + validation_fraction + test_fraction - 1.0) > 1e-9:
        raise ValueError("the three fractions must add up to 1")
    rng = np.random.default_rng([seed, 0])
    pool, val, test = [], [], []
    for value in np.unique(labels):
        idx = np.flatnonzero(labels == value)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_fraction))
        n_val = int(round(len(idx) * validation_fraction))
        test.append(idx[:n_test])
        val.append(idx[n_test : n_test + n_val])
        pool.append(idx[n_test + n_val :])  # the pool gets the rest
    return tuple(np.sort(np.concatenate(part)) for part in (pool, val, test))


def make_start_set(pool_idx, labels, size, n_positive, seed):
    """Choose the start set from the pool: n_positive vulnerable functions, the rest random.
    Returns a sorted numpy array of `size` function numbers."""
    labels = np.asarray(labels)
    pool_idx = np.asarray(pool_idx)
    rng = np.random.default_rng([seed, 1])
    positives = pool_idx[labels[pool_idx] == 1]
    if len(positives) < n_positive:
        raise ValueError(f"the pool has only {len(positives)} vulnerable functions, start_positive is {n_positive}")
    chosen_pos = rng.choice(positives, size=n_positive, replace=False)
    rest = np.setdiff1d(pool_idx, chosen_pos)
    chosen_rest = rng.choice(rest, size=size - n_positive, replace=False)
    return np.sort(np.concatenate([chosen_pos, chosen_rest]))
