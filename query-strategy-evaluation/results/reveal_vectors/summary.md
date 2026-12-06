# ReVeal node vectors: summary

Made by `datasets/reveal/embed_nodes.py`. Frozen CodeBERT (`microsoft/codebert-base`), whole node text,
at most 128 tokens, mean over the tokens, 768 numbers per node (float16).

## Result

- Batches: 45 (of up to 500 functions)
- Functions with vectors: **20361** (vulnerable 1528, clean 18833)
- Functions not used (no graph, or more than 500 nodes): 1671
- Nodes: **1845081**, edges (AST and CFG, each once): **3252519**
- Different node texts (summed over batches): 810648 (43.9% of the nodes)
- Nodes with an unknown type number: 0
- Size of the .pt files: 2.87 GB
- Time of this run (batches only): 2.0 min

