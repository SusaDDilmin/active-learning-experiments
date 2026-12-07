"""Model wrapper for the graph network: train, predict_proba, embed, predict_proba_mc."""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from common.interfaces import ModelWrapper
from common.metrics import pr_auc
from models.vul_gnn.net import VulGNNNet
from models.vul_gnn.searchnet import VulGNNSearchNet


class VulGNN(ModelWrapper):
    def __init__(self, dataset, cfg):
        self.ds = dataset
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dataset.to_device(self.device)
        self.net = None
        self.generator = None

    def reset(self, seed):
        torch.manual_seed(seed)
        self.generator = torch.Generator().manual_seed(seed)  # for the order of the training batches
        m = self.cfg.model
        self.net = VulGNNNet(m.hidden, m.layers, m.type_embedding, m.dropout).to(self.device)

    def new_instance(self):
        """A second, untrained model of the same kind (AutoAL uses it as FitNet)."""
        return VulGNN(self.ds, self.cfg)

    def make_weight_net(self, n_outputs, seed):
        """SearchNet of AutoAL: a graph network with one weight per candidate strategy for each function."""
        return VulGNNSearchNet(self, n_outputs, seed)

    def train(self, train_idx, val_idx):
        t = self.cfg.training
        train_idx = np.asarray(train_idx)
        labels = torch.as_tensor(self.ds.labels, dtype=torch.float32)
        pos_weight = None
        if t.positive_class_weight != 1.0:
            pos_weight = torch.tensor(float(t.positive_class_weight), device=self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)

        best_score, best_state, best_epoch, bad, epoch = -1.0, None, 0, 0, 0
        for epoch in range(1, t.max_epochs + 1):
            self.net.train()
            order = torch.randperm(len(train_idx), generator=self.generator).numpy()
            for start in range(0, len(order), t.batch_size):
                ids = train_idx[order[start : start + t.batch_size]]
                batch = self.ds.collate(ids)
                target = labels[ids].to(self.device)
                logits = self.net.head(self.net.pooled(batch))
                loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            score = pr_auc(self.ds.labels[val_idx], self.predict_proba(val_idx))
            if score > best_score:
                best_score, best_epoch, bad = score, epoch, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= t.patience:
                    break
        self.net.load_state_dict(best_state)
        return {"epochs": epoch, "best_epoch": best_epoch, "best_val_pr_auc": best_score}

    def _pooled_all(self, idx):
        """Function vectors of all graphs in idx (eval mode), as one tensor on the GPU."""
        idx = np.asarray(idx)
        size = self.cfg.training.predict_batch_size
        self.net.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(idx), size):
                out.append(self.net.pooled(self.ds.collate(idx[start : start + size])))
        return torch.cat(out)

    def predict_proba(self, idx):
        pooled = self._pooled_all(idx)
        with torch.no_grad():
            return torch.sigmoid(self.net.head(pooled)).cpu().numpy()

    def predict_logits(self, idx):
        pooled = self._pooled_all(idx)
        with torch.no_grad():
            return self.net.head(pooled).cpu().numpy()

    def embed(self, idx):
        return self._pooled_all(idx).cpu().numpy()

    def predict_proba_mc(self, idx, n_samples):
        """Dropout is only in the head, after the pooling. So the pooled vectors are computed once
        and the head is run n_samples times with dropout on. This is the same as running the whole
        network n_samples times with dropout on."""
        pooled = self._pooled_all(idx)
        p = self.cfg.model.dropout
        with torch.no_grad():
            runs = [torch.sigmoid(self.net.out(F.dropout(pooled, p, training=True)).squeeze(-1))
                    for _ in range(n_samples)]
        return torch.stack(runs).cpu().numpy()
