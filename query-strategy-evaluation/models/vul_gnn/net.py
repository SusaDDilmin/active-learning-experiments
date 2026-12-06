"""The graph network (plan.md: GNN item).

  node  : 768 CodeBERT numbers + learned type vector (32) -> linear layer -> hidden (200)
  graph : 6 gated graph layers (GatedGraphConv, aggregation add)
  pool  : mean over the nodes and max over the nodes, joined -> function vector (2 x hidden = 400)
  head  : dropout -> one linear layer -> one number (the logit of "vulnerable")
"""

import warnings

import torch
from torch import nn
from torch_geometric.nn import GatedGraphConv, global_max_pool, global_mean_pool

# PyG warns that the optional package torch-scatter would make the max pooling faster. It is only a speed hint.
warnings.filterwarnings("ignore", message="The usage of `scatter")

N_NODE_TYPES = 67  # Vul-LMGNN's table has 65 types (0..64); 66 is used for an unknown type


class VulGNNNet(nn.Module):
    def __init__(self, hidden, layers, type_embedding, dropout, node_vector_size=768):
        super().__init__()
        self.type_emb = nn.Embedding(N_NODE_TYPES, type_embedding)
        self.inp = nn.Linear(node_vector_size + type_embedding, hidden)
        self.ggnn = GatedGraphConv(hidden, layers, aggr="add")
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def pooled(self, b):
        """The function vector of every graph in the batch, shape (num_graphs, 2 x hidden)."""
        x = torch.cat([b["x"].float(), self.type_emb(b["node_type"])], dim=1)
        h = self.ggnn(self.inp(x), b["edge_index"])
        n = b["num_graphs"]
        return torch.cat([global_mean_pool(h, b["batch"], n), global_max_pool(h, b["batch"], n)], dim=1)

    def head(self, pooled):
        """The logit of "vulnerable" for every graph, shape (num_graphs,)."""
        return self.out(self.drop(pooled)).squeeze(-1)
