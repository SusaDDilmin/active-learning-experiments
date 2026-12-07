"""The contracts between the parts of the pipeline.

The Active Learning loop (loop.py) and the query strategies only use these three
parts. They do not know how a dataset is stored or how a model works inside.
To add a dataset or a model, write a new class with the same methods and add its
name to registry.py. Then the config file can select it by name.

All functions of a dataset are numbered 0 ... n-1. Every "idx" in this code is an
array of these numbers.
"""

import numpy as np


class Dataset:
    """A dataset adapter. It must give the labels. How the data is stored is its own business."""

    # Binary label of every function: 1 = vulnerable (positive), 0 = clean.
    # A numpy int array with shape (n,).
    labels: np.ndarray

    def __len__(self):
        return len(self.labels)

    def function_features(self):
        """The FIXED vector g of every function (not trained, the same in every round).
        numpy float32 array, shape (n, size). Only Uncertainty Herding uses it."""
        raise NotImplementedError


class ModelWrapper:
    """A model wrapper. It trains a model and answers three questions about functions."""

    def __init__(self, dataset, cfg):
        raise NotImplementedError

    def reset(self, seed):
        """Throw away the old weights. Start again from random weights fixed by the seed."""
        raise NotImplementedError

    def train(self, train_idx, val_idx):
        """Train on train_idx. Use val_idx to stop early. Returns a dict with facts about the training
        (at least: "epochs", "best_val_pr_auc")."""
        raise NotImplementedError

    def predict_proba(self, idx):
        """Probability that each function is vulnerable. numpy array, shape (len(idx),)."""
        raise NotImplementedError

    def predict_logits(self, idx):
        """The logit (the number before the sigmoid) of each function. numpy array, shape (len(idx),).
        probability = sigmoid(logit). Uncertainty Herding divides the logit by a temperature."""
        raise NotImplementedError

    def embed(self, idx):
        """The function vector of each function. numpy array, shape (len(idx), size)."""
        raise NotImplementedError

    def new_instance(self):
        """A second, untrained model of the same kind on the same dataset (AutoAL uses it as FitNet)."""
        raise NotImplementedError

    def make_weight_net(self, n_outputs, seed):
        """SearchNet of AutoAL. Returns an object with
        fit(idx, votes, losses, epochs, learning_rate, batch_size, penalty_weight) -> {"loss_start", "loss_end"}
        and predict_weights(idx) -> numpy (len(idx), n_outputs) with numbers between 0 and 1."""
        raise NotImplementedError

    def predict_proba_mc(self, idx, n_samples):
        """Probabilities with dropout switched on (MC Dropout), for BALD.
        numpy array, shape (n_samples, len(idx))."""
        raise NotImplementedError


class QueryContext:
    """What a query strategy gets. The model results are computed only when a strategy asks."""

    def __init__(self, pool_idx, labelled_idx, k, rng, model, cfg, dataset, val_idx=None):
        self.pool_idx = pool_idx  # functions that can still be chosen
        self.labelled_idx = labelled_idx  # functions that are already labelled
        self.k = k  # how many functions to choose
        self.rng = rng  # numpy random generator (fixed by the seed)
        self.model = model
        self.cfg = cfg
        self.dataset = dataset
        self.val_idx = val_idx  # the fixed validation set (Uncertainty Herding finds its temperature on it)
        self._cache = {}

    def val_logits(self):
        """Logits of the validation functions, in the same order as val_idx."""
        if "val_logits" not in self._cache:
            self._cache["val_logits"] = self.model.predict_logits(self.val_idx)
        return self._cache["val_logits"]

    def val_labels(self):
        """True labels of the validation functions, in the same order as val_idx."""
        return np.asarray(self.dataset.labels)[self.val_idx]

    def pool_logits(self):
        """Logits of the pool functions, in the same order as pool_idx."""
        if "pool_logits" not in self._cache:
            self._cache["pool_logits"] = self.model.predict_logits(self.pool_idx)
        return self._cache["pool_logits"]

    def pool_features(self):
        """The fixed vectors g of the pool functions, in the same order as pool_idx."""
        return self.dataset.function_features()[self.pool_idx]

    def labelled_features(self):
        """The fixed vectors g of the labelled functions, in the same order as labelled_idx."""
        return self.dataset.function_features()[self.labelled_idx]

    def pool_probs(self):
        """P(vulnerable) of every pool function, in the same order as pool_idx."""
        if "probs" not in self._cache:
            self._cache["probs"] = self.model.predict_proba(self.pool_idx)
        return self._cache["probs"]

    def pool_embeddings(self):
        """Function vectors of the pool functions, in the same order as pool_idx."""
        if "emb" not in self._cache:
            self._cache["emb"] = self.model.embed(self.pool_idx)
        return self._cache["emb"]

    def labelled_embeddings(self):
        if "lab_emb" not in self._cache:
            self._cache["lab_emb"] = self.model.embed(self.labelled_idx)
        return self._cache["lab_emb"]

    def labelled_probs(self):
        """P(vulnerable) of the labelled functions, in the same order as labelled_idx."""
        if "lab_probs" not in self._cache:
            self._cache["lab_probs"] = self.model.predict_proba(self.labelled_idx)
        return self._cache["lab_probs"]

    def pool_probs_mc(self, n_samples):
        """MC Dropout probabilities of the pool functions, shape (n_samples, len(pool_idx))."""
        key = ("mc", n_samples)
        if key not in self._cache:
            self._cache[key] = self.model.predict_proba_mc(self.pool_idx, n_samples)
        return self._cache[key]


class Strategy:
    """A query strategy. select() returns the numbers of the k functions to label next."""

    name = "base"
    # A strategy can add its own columns to the result file (for example the temperature it used).
    # It lists their names here and fills the dict self.info in every select() call.
    extra_columns = []
    info = {}

    def select(self, ctx):
        raise NotImplementedError
