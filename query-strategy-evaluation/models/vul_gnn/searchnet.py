"""SearchNet for AutoAL (plans/.../notes/Query_Strategies_Explained.md, part AutoAL).

SearchNet is a graph network of the same kind as the task model. It reads a function and gives one weight
between 0 and 1 for each candidate strategy. Its output layer starts at zero, so every weight starts at
sigmoid(0) = 0.5: an equal mix of the candidates. Training only moves the weights away from 0.5.

The score of a function is   score = sum over candidates of (weight x vote)   (Eq. 6 of the AutoAL paper).
The votes are 0 or 1.

Loss of SearchNet (decided 2026-12-07, T3 a):
    loss = - mean(FitNet loss x score)  +  lambda x (mean score / target - 1)^2
The first term asks for a high score where FitNet's loss is high (a hard function). Alone it would push every
weight up to 1, so the second term keeps the mean score near the target. The target is the mean score of the
equal mix (all weights 0.5), that is half of the mean number of votes. So SearchNet can only move weight from
some functions to others. (The released code of the authors has a penalty without gradient and a step function.)
"""

import numpy as np
import torch
from torch import nn

from models.vul_gnn.net import VulGNNNet


def searchnet_loss(weight_logits, votes, losses, penalty_weight):
    """The loss on one batch. weight_logits and votes have shape (b, n_candidates), losses (b,).
    Returns (total loss, main term, penalty term) as torch scalars."""
    weights = torch.sigmoid(weight_logits)
    score = (weights * votes).sum(1)
    main = -(losses * score).mean()
    target = 0.5 * votes.sum(1).mean()  # the mean score of the equal mix
    if float(target) > 0:
        penalty = (score.mean() / target - 1.0) ** 2
    else:  # nobody voted for any function in this batch: nothing to keep
        penalty = score.sum() * 0.0
    return main + penalty_weight * penalty, main, penalty


class VulGNNSearchNet:
    def __init__(self, wrapper, n_outputs, seed):
        self.wrapper = wrapper
        self.ds = wrapper.ds
        self.cfg = wrapper.cfg
        self.device = wrapper.device
        m = self.cfg.model
        torch.manual_seed(seed)
        self.generator = torch.Generator().manual_seed(seed)  # order of the training batches
        self.net = VulGNNNet(m.hidden, m.layers, m.type_embedding, m.dropout).to(self.device)
        self.net.out = nn.Linear(2 * m.hidden, n_outputs).to(self.device)
        nn.init.zeros_(self.net.out.weight)  # every weight starts at 0.5
        nn.init.zeros_(self.net.out.bias)

    def _logits(self, batch):
        return self.net.out(self.net.drop(self.net.pooled(batch)))

    def fit(self, idx, votes, losses, epochs, learning_rate, batch_size, penalty_weight):
        """Train on the functions idx. votes: (len(idx), n_candidates) of 0/1. losses: (len(idx),) FitNet losses.
        Returns the mean loss of the first and of the last epoch."""
        idx = np.asarray(idx)
        votes_t = torch.as_tensor(votes, dtype=torch.float32, device=self.device)
        losses_t = torch.as_tensor(losses, dtype=torch.float32, device=self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=learning_rate, weight_decay=self.cfg.training.weight_decay)
        epoch_loss = []
        for _ in range(epochs):
            self.net.train()
            order = torch.randperm(len(idx), generator=self.generator).numpy()
            total, count = 0.0, 0
            for start in range(0, len(order), batch_size):
                pos = order[start : start + batch_size]
                batch = self.ds.collate(idx[pos])
                loss, _, _ = searchnet_loss(self._logits(batch), votes_t[pos], losses_t[pos], penalty_weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss) * len(pos)
                count += len(pos)
            epoch_loss.append(total / count)
        return {"loss_start": epoch_loss[0], "loss_end": epoch_loss[-1]}

    def predict_weights(self, idx):
        """The weight of every candidate for every function in idx: (len(idx), n_candidates), between 0 and 1."""
        idx = np.asarray(idx)
        size = self.cfg.training.predict_batch_size
        self.net.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(idx), size):
                out.append(torch.sigmoid(self._logits(self.ds.collate(idx[start : start + size]))))
        return torch.cat(out).cpu().numpy()
