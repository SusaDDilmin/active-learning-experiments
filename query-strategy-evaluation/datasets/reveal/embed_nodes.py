"""Compute the frozen CodeBERT node vectors for the ReVeal graphs. One output file per batch.

Input : <graphs-dir>/batch_XXX/graphs.json   (made by graph_test.py; the Joern graphs)
        <sample-dir>/index.csv               (idx, label, project, hash, chars)
Output: <out-dir>/batch_XXX.pt               one file per batch of functions (not in git)
        <results-dir>/manifest.csv           one row per usable function (small, can go to git)
        <results-dir>/summary.md

Decisions this script follows (plan.md, 2026-12-06):
  * A function is used only if its graph has at least 1 and at most --max-nodes nodes
    (nodes that have code and a line number). Same rule as graph_test.py.
  * The biggest method of the file is used (same as graph_test.py).
  * Node vector = CodeBERT (microsoft/codebert-base, frozen) reads the WHOLE node text as one
    sequence, at most --max-length tokens, then the mean over the tokens (768 numbers).
    This differs from Vul-LMGNN, which embeds every token alone. The node text is NOT cleaned.
  * The node type is saved as a separate whole number. The model joins it to the 768 numbers
    later (768 + 1 = 769).
  * Edges: AST and CFG edges between the kept nodes. Each edge is saved once, as it is in Joern
    (from the "out" node to the "in" node). The model can add the reverse direction.

Node order inside a graph: sorted by line number, then column number (as in Vul-LMGNN).

File content (torch.save of a dict). G = functions, N = all nodes, E = all edges of the file:
  idx        int64 [G]      function number (from index.csv)
  label      int64 [G]      1 = vulnerable, 0 = clean
  node_ptr   int64 [G+1]    graph g owns the nodes node_ptr[g] : node_ptr[g+1]
  edge_ptr   int64 [G+1]    graph g owns the edges edge_ptr[g] : edge_ptr[g+1]
  x          float16 [N,768]  CodeBERT node vectors
  node_type  int16 [N]      node type number (Vul-LMGNN's table)
  edge_index int32 [2,E]    node numbers LOCAL to the graph (0 .. nodes-1 of that graph)
  edge_type  int8 [E]       0 = AST, 1 = CFG

--resume skips a batch whose .pt file already exists. The same text is embedded only once per batch.
Needs torch and transformers (the query-strategy-evaluation/.venv environment).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_test import file_index, load_vul_parser  # noqa: E402

EDGE_TYPES = {"AST": 0, "CFG": 1}


def build_graph(fn, parser, max_nodes):
    """Return (texts, types, src, dst, etype) for one function, or None if it is not usable."""
    nodes = parser.Function(fn).get_nodes()
    kept = parser.filter_nodes(nodes)
    if not kept or len(kept) > max_nodes:
        return None

    def sort_key(item):
        node = item[1]
        return (node.get_line_number(), node.get_column_number() or 0)

    ordered = sorted(kept.items(), key=sort_key)
    local = {nid: i for i, (nid, _) in enumerate(ordered)}

    texts = [node.get_code() for _, node in ordered]
    types = [node.type for _, node in ordered]

    seen = set()
    src, dst, etype = [], [], []
    for _, node in ordered:
        for edge in node.edges.values():
            if edge.id in seen:
                continue
            label = edge.id.split("@", 1)[1].split("_")[0] if "@" in edge.id else ""
            if label not in EDGE_TYPES:
                continue
            a, b = local.get(edge.node_out), local.get(edge.node_in)
            if a is None or b is None or a == b:
                continue
            seen.add(edge.id)
            src.append(a)
            dst.append(b)
            etype.append(EDGE_TYPES[label])
    return texts, types, src, dst, etype


@torch.no_grad()
def embed_texts(texts, tokenizer, model, max_length, text_batch, device):
    """Embed a list of different texts. Returns a float16 tensor [len(texts), 768] on the CPU."""
    out = torch.empty((len(texts), 768), dtype=torch.float16)
    # Sort by length so that each group has little padding.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), text_batch):
        ids = order[start : start + text_batch]
        enc = tokenizer(
            [texts[i] for i in ids],
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        hidden = model(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        mean = (hidden * mask).sum(1) / mask.sum(1)
        out[torch.tensor(ids)] = mean.half().cpu()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--graphs-dir", type=Path, required=True, help="folder with batch_XXX/graphs.json")
    ap.add_argument("--sample-dir", type=Path, required=True, help="folder with index.csv")
    ap.add_argument("--out-dir", type=Path, required=True, help="where batch_XXX.pt files go (not in git)")
    ap.add_argument("--results-dir", type=Path, required=True, help="for manifest.csv and summary.md")
    ap.add_argument("--vul-dir", type=Path, required=True, help="the copy of Vul-LMGNN in this repository")
    ap.add_argument("--batch-size", type=int, default=500, help="must be the same as in graph_test.py")
    ap.add_argument("--max-nodes", type=int, default=500)
    ap.add_argument("--max-length", type=int, default=128, help="CodeBERT tokens per node text")
    ap.add_argument("--text-batch", type=int, default=256, help="node texts per GPU call")
    ap.add_argument("--model", default="microsoft/codebert-base")
    ap.add_argument("--limit-batches", type=int, default=0, help="only the first N batches (a test); 0 = all")
    ap.add_argument("--resume", action="store_true", help="skip a batch whose .pt file already exists")
    args = ap.parse_args()

    for name in ("graphs_dir", "sample_dir", "out_dir", "results_dir", "vul_dir"):
        setattr(args, name, getattr(args, name).resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    index = list(csv.DictReader(open(args.sample_dir / "index.csv", encoding="utf-8")))
    batches = [index[i : i + args.batch_size] for i in range(0, len(index), args.batch_size)]
    if args.limit_batches:
        batches = batches[: args.limit_batches]

    parser = load_vul_parser(args.vul_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).half().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"model {args.model} on {device}", flush=True)

    manifest = []
    totals = dict(functions=0, nodes=0, edges=0, unique_texts=0, unknown_type=0, skipped=0, seconds=0.0)
    t_start = time.time()

    for k, batch in enumerate(batches):
        out_file = args.out_dir / f"batch_{k:03d}.pt"
        t0 = time.time()

        # Read the Joern graphs of this batch and build the small graphs.
        graphs = []  # (rec, texts, types, src, dst, etype)
        json_file = args.graphs_dir / f"batch_{k:03d}" / "graphs.json"
        by_idx = {}
        if json_file.exists():
            for fn in json.loads(json_file.read_text(encoding="utf-8"))["functions"]:
                i = file_index(fn.get("file"))
                if i is not None:
                    by_idx.setdefault(i, []).append(fn)
        for rec in batch:
            fns = by_idx.get(int(rec["idx"]), [])
            built = build_graph(max(fns, key=lambda f: len(f["AST"])), parser, args.max_nodes) if fns else None
            if built is None:
                totals["skipped"] += 1
                continue
            graphs.append((rec, *built))

        # Resume: the manifest rows are rebuilt from the graphs, so only the GPU part is skipped.
        n_nodes = sum(len(g[1]) for g in graphs)
        n_edges = sum(len(g[3]) for g in graphs)
        unique = {}
        for g in graphs:
            for t in g[1]:
                unique.setdefault(t, len(unique))

        node_ptr, edge_ptr = [0], [0]
        for g in graphs:
            node_ptr.append(node_ptr[-1] + len(g[1]))
            edge_ptr.append(edge_ptr[-1] + len(g[3]))

        if args.resume and out_file.exists():
            status = "resumed"
        else:
            vectors = embed_texts(list(unique), tokenizer, model, args.max_length, args.text_batch, device)
            rows = torch.tensor([unique[t] for g in graphs for t in g[1]], dtype=torch.long)
            x = vectors[rows]
            assert torch.isfinite(x.float()).all(), "non-finite value in node vectors"
            node_type = torch.tensor([t for g in graphs for t in g[2]], dtype=torch.int16)
            edge_index = torch.tensor(
                [[a for g in graphs for a in g[3]], [b for g in graphs for b in g[4]]], dtype=torch.int32
            )
            edge_type = torch.tensor([e for g in graphs for e in g[5]], dtype=torch.int8)
            for gi, g in enumerate(graphs):  # check that every edge points to a node of its own graph
                lo, hi = edge_ptr[gi], edge_ptr[gi + 1]
                if hi > lo:
                    assert int(edge_index[:, lo:hi].max()) < len(g[1]) and int(edge_index[:, lo:hi].min()) >= 0
            data = dict(
                idx=torch.tensor([int(g[0]["idx"]) for g in graphs], dtype=torch.long),
                label=torch.tensor([int(g[0]["label"]) for g in graphs], dtype=torch.long),
                node_ptr=torch.tensor(node_ptr, dtype=torch.long),
                edge_ptr=torch.tensor(edge_ptr, dtype=torch.long),
                x=x,
                node_type=node_type,
                edge_index=edge_index,
                edge_type=edge_type,
            )
            tmp = out_file.with_suffix(".tmp")
            torch.save(data, tmp)
            tmp.rename(out_file)
            status = "done"

        for gi, g in enumerate(graphs):
            manifest.append(
                dict(
                    idx=g[0]["idx"],
                    label=g[0]["label"],
                    project=g[0]["project"],
                    batch=k,
                    position=gi,
                    nodes=len(g[1]),
                    edges=len(g[3]),
                )
            )
        totals["functions"] += len(graphs)
        totals["nodes"] += n_nodes
        totals["edges"] += n_edges
        totals["unique_texts"] += len(unique)
        totals["unknown_type"] += sum(1 for g in graphs for t in g[2] if t > 100)
        dt = time.time() - t0
        totals["seconds"] += dt
        size = out_file.stat().st_size / 1e6 if out_file.exists() else 0
        print(
            f"batch {k + 1}/{len(batches)} {status}: {len(graphs)} graphs, {n_nodes} nodes, {n_edges} edges, "
            f"{len(unique)} different texts, {size:.0f} MB, {dt:.0f} s, elapsed {(time.time() - t_start) / 60:.1f} min",
            flush=True,
        )

    with open(args.results_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    n_vul = sum(1 for m in manifest if m["label"] == "1")
    total_mb = sum(p.stat().st_size for p in args.out_dir.glob("batch_*.pt")) / 1e6
    lines = [
        "# ReVeal node vectors: summary\n",
        "Made by `datasets/reveal/embed_nodes.py`. Frozen CodeBERT (`" + args.model + "`), whole node text,",
        f"at most {args.max_length} tokens, mean over the tokens, 768 numbers per node (float16).\n",
        "## Result\n",
        f"- Batches: {len(batches)} (of up to {args.batch_size} functions)",
        f"- Functions with vectors: **{totals['functions']}** (vulnerable {n_vul}, clean {totals['functions'] - n_vul})",
        f"- Functions not used (no graph, or more than {args.max_nodes} nodes): {totals['skipped']}",
        f"- Nodes: **{totals['nodes']}**, edges (AST and CFG, each once): **{totals['edges']}**",
        f"- Different node texts (summed over batches): {totals['unique_texts']} "
        f"({100 * totals['unique_texts'] / max(totals['nodes'], 1):.1f}% of the nodes)",
        f"- Nodes with an unknown type number: {totals['unknown_type']}",
        f"- Size of the .pt files: {total_mb / 1000:.2f} GB",
        f"- Time of this run (batches only): {totals['seconds'] / 60:.1f} min",
        "",
    ]
    (args.results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
