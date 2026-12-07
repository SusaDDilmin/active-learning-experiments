"""Read and check the TOML config file.

The config is a nested dictionary. `Config` lets us write `cfg.training.patience`
instead of `cfg["training"]["patience"]`.
"""

import tomllib
from pathlib import Path


class Section:
    """One section of the config. Gives attribute access to its values."""

    def __init__(self, name, values):
        self._name = name
        self._values = dict(values)

    def __getattr__(self, key):
        try:
            return self._values[key]
        except KeyError:
            raise KeyError(f"The config has no setting [{self._name}] {key}") from None

    def as_dict(self):
        return dict(self._values)


class Config:
    def __init__(self, raw, path=None):
        self.path = path
        self.raw = raw
        for name, values in raw.items():
            setattr(self, name, Section(name, values))


def load_config(path):
    path = Path(path)
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = Config(raw, path)
    check_config(cfg)
    return cfg


def check_config(cfg):
    """Stop early, with a clear message, when a value does not make sense."""
    fractions = cfg.data.pool_fraction + cfg.data.validation_fraction + cfg.data.test_fraction
    if abs(fractions - 1.0) > 1e-9:
        raise ValueError(f"[data] the three fractions must add up to 1, they add up to {fractions}")
    al = cfg.active_learning
    if not 0 <= al.start_positive <= al.start_size:
        raise ValueError("[active_learning] start_positive must be between 0 and start_size")
    for key in ("start_size", "query_size", "rounds"):
        if getattr(al, key) < 1:
            raise ValueError(f"[active_learning] {key} must be at least 1")
    if cfg.metrics.threshold not in ("validation_best_f1", "fixed_0.5"):
        raise ValueError('[metrics] threshold must be "validation_best_f1" or "fixed_0.5"')
    if not isinstance(cfg.run.deterministic, bool):
        raise ValueError("[run] deterministic must be true or false")
    if "uherding" in cfg.raw:
        uh = cfg.uherding
        if not uh.tau_candidates or any(t <= 0 for t in uh.tau_candidates):
            raise ValueError("[uherding] tau_candidates must be a list of numbers above 0")
        if uh.ece_bins < 1:
            raise ValueError("[uherding] ece_bins must be at least 1")
        if not isinstance(uh.normalise, bool):
            raise ValueError("[uherding] normalise must be true or false")
        if not 0 <= uh.sigma_percentile <= 100:
            raise ValueError("[uherding] sigma_percentile must be between 0 and 100")
    if "autoal" in cfg.raw:
        au = cfg.autoal
        if not 0 < au.pretend_vote_fraction <= 1:
            raise ValueError("[autoal] pretend_vote_fraction must be above 0 and at most 1")
        if au.searchnet_epochs < 1 or au.searchnet_batch_size < 1:
            raise ValueError("[autoal] searchnet_epochs and searchnet_batch_size must be at least 1")
        if au.searchnet_learning_rate <= 0 or au.penalty_weight < 0:
            raise ValueError("[autoal] searchnet_learning_rate must be above 0 and penalty_weight at least 0")
    if not cfg.run.seeds:
        raise ValueError("[run] seeds must not be empty")
    if not cfg.run.strategies:
        raise ValueError("[run] strategies must not be empty")
