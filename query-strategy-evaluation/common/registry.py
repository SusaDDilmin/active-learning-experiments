"""Names used in the config file -> the code behind them.

Datasets and models are loaded only when asked (so that, for example, a test of the
strategies does not need torch). Strategies register themselves with @register_strategy.
"""

import importlib

# name in the config -> "python.module:ClassName"
DATASETS = {
    "reveal": "datasets.reveal.adapter:ReVealGraphs",
}
MODELS = {
    "vul_gnn": "models.vul_gnn.wrapper:VulGNN",
}

STRATEGIES = {}


def register_strategy(cls):
    STRATEGIES[cls.name] = cls
    return cls


def _load(spec):
    module_name, class_name = spec.split(":")
    return getattr(importlib.import_module(module_name), class_name)


def get_dataset_class(name):
    if name not in DATASETS:
        raise KeyError(f'Unknown dataset "{name}". Known: {sorted(DATASETS)}')
    return _load(DATASETS[name])


def get_model_class(name):
    if name not in MODELS:
        raise KeyError(f'Unknown model "{name}". Known: {sorted(MODELS)}')
    return _load(MODELS[name])


def get_strategy(name):
    import common.strategies  # noqa: F401  (this import fills STRATEGIES)

    if name not in STRATEGIES:
        raise KeyError(f'Unknown strategy "{name}". Known: {sorted(STRATEGIES)}')
    return STRATEGIES[name]()
