"""Dataset adapter for ReVeal: the Joern graphs with frozen CodeBERT node vectors.

Reads the batch_XXX.pt files made by embed_nodes.py and joins them into one big set of
graphs. Function number i is the i-th graph over all files (in file order).

The model wrapper calls to_device() once. After that all graphs sit on the GPU
(about 3 GB for ReVeal) and collate() cuts a batch out of them without copying from the CPU.
"""

from pathlib import Path

import numpy as np
import torch

from common.interfaces import Dataset


def _ranges(starts, counts):
    """For each i: the numbers starts[i] ... starts[i]+counts[i]-1, joined into one tensor."""
    total = int(counts.sum())
    offsets = torch.cumsum(counts, 0) - counts
    return (
        torch.arange(total, device=starts.device)
        - torch.repeat_interleave(offsets, counts)
        + torch.repeat_interleave(starts, counts)
    )


class ReVealGraphs(Dataset):
    def __init__(self, cfg, root):
        folder = Path(root) / cfg.data.vectors_dir
        files = sorted(folder.glob("batch_*.pt"))
        if not files:
            raise FileNotFoundError(f"no batch_*.pt files in {folder}")
        parts = [torch.load(f) for f in files]

        self.function_ids = torch.cat([p["idx"] for p in parts]).numpy()  # number in index.csv
        self.labels = torch.cat([p["label"] for p in parts]).numpy().astype(np.int64)

        # Pointers over all files: graph g owns nodes node_ptr[g]:node_ptr[g+1], edges edge_ptr[g]:edge_ptr[g+1].
        node_counts = torch.cat([p["node_ptr"].diff() for p in parts])
        edge_counts = torch.cat([p["edge_ptr"].diff() for p in parts])
        self.node_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(node_counts, 0)])
        self.edge_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(edge_counts, 0)])
        self.x = torch.cat([p["x"] for p in parts])  # float16, (all nodes, 768)
        self.node_type = torch.cat([p["node_type"] for p in parts]).long()
        self.edge_index = torch.cat([p["edge_index"] for p in parts], dim=1)  # int32, local to each graph
        del parts
        self.device = "cpu"
        self._features = None

    def to_device(self, device):
        self.device = device
        self.node_ptr = self.node_ptr.to(device)
        self.edge_ptr = self.edge_ptr.to(device)
        self.x = self.x.to(device)
        self.node_type = self.node_type.to(device)
        self.edge_index = self.edge_index.to(device)

    def function_features(self, chunk=1000):
        """The fixed vector g of every function: the MEAN of the 768-number CodeBERT vectors of all
        its nodes (decided 2026-12-07 for Uncertainty Herding). The node type is not used.
        float32 numpy array (n_functions, 768). Computed once, then kept."""
        if self._features is None:
            n, size = len(self.labels), self.x.shape[1]
            out = torch.empty((n, size), dtype=torch.float32)
            for start in range(0, n, chunk):
                stop = min(start + chunk, n)
                ids = torch.arange(start, stop, device=self.device)
                n_start = self.node_ptr[ids]
                n_count = self.node_ptr[ids + 1] - n_start
                graph = torch.repeat_interleave(torch.arange(stop - start, device=self.device), n_count)
                sums = torch.zeros((stop - start, size), dtype=torch.float32, device=self.device)
                sums.index_add_(0, graph, self.x[_ranges(n_start, n_count)].float())
                out[start:stop] = (sums / n_count.clamp(min=1).unsqueeze(1).float()).cpu()
            self._features = out.numpy()
        return self._features

    def collate(self, graph_ids):
        """Make one batch of the graphs with these numbers.
        Returns a dict: x (float16), node_type, edge_index (both directions, one edge type),
        batch (graph number of each node) and num_graphs."""
        ids = torch.as_tensor(np.asarray(graph_ids), dtype=torch.long, device=self.device)
        n_start = self.node_ptr[ids]
        n_count = self.node_ptr[ids + 1] - n_start
        node_pos = _ranges(n_start, n_count)
        local_graph = torch.arange(len(ids), device=self.device)
        batch = torch.repeat_interleave(local_graph, n_count)
        new_offset = torch.cumsum(n_count, 0) - n_count  # where each graph starts inside this batch

        e_start = self.edge_ptr[ids]
        e_count = self.edge_ptr[ids + 1] - e_start
        edge_pos = _ranges(e_start, e_count)
        e_graph = torch.repeat_interleave(local_graph, e_count)
        edges = self.edge_index[:, edge_pos].long() + new_offset[e_graph]
        edges = torch.cat([edges, edges.flip(0)], dim=1)  # add the reverse direction

        return {
            "x": self.x[node_pos],
            "node_type": self.node_type[node_pos],
            "edge_index": edges,
            "batch": batch,
            "num_graphs": len(ids),
        }
