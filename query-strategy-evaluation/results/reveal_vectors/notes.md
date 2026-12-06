# ReVeal node vectors: notes

Run on 2026-12-06 on the department server. Script: `datasets/reveal/embed_nodes.py`.
Input: the 45 graph batches of `results/reveal_full/`. Numbers are in `summary.md`; one row per
function is in `manifest.csv`.

## Result in one line

20,361 functions (1,528 vulnerable, 18,833 clean) with 1,845,081 node vectors and 3,252,519 edges.
The counts are exactly the same as in the graph build. The 45 `.pt` files are 2.87 GB in total and
stay on the server (`data/reveal/vectors_full/`), not in git. The run took 2 minutes on the GPU.

## Why it is fast

Only 43.9% of the node texts are different (for example `i` or `0` appear very often). Each
different text in a batch is embedded once.

## Finding: some nodes have no edge

115,784 nodes (6.3%) have no edge at all. Almost all of them are `MethodParameterIn` and
`MethodParameterOut` nodes (57,502 of 57,763 each). 463 graphs (2.3%) have no edge at all.

Cause: these nodes are connected only to the Method node (the root of the function), and the Method
node is not in the graph. Vul-LMGNN does the same: its original Joern script uses `astMinusRoot`,
which also leaves the Method node out. So our graphs match the paper here.

Effect: an isolated node cannot receive information from other nodes. It still counts in the
pooling. Option (not decided): add the Method node to the graph. This needs a new graph build
(about 8 min) and new vectors (about 2 min).
