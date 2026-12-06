# Vul-LMGNN: copied third-party code

This folder holds a copy of the Vul-LMGNN code. It is **not our code**. The original authors wrote it.

| Item | Value |
|---|---|
| Original repository | https://github.com/Vul-LMGNN/vul-LMGGNN |
| Copied commit | `7006eb64ed9a96193c7c01f07e11d1f11ea3a802` (2024-04-21, "Update README.md") |
| Date copied | 2026-12-06 |
| Licence | Apache License 2.0 (the original `LICENSE` file is in this folder) |
| Paper | "Source Code Vulnerability Detection: Combining Code Language Models and Code Property Graph" |

The original repository has no `NOTICE` file, and its source files have no copyright headers.

## What was copied

All code and config files of the original: `run.py`, `test.py`, `fine-tune.py`, `configs.py`, `configs.json`, `joern/graph-for-funcs.sc`, `models/`, `utils/`, `README.md` and `LICENSE`.

## What was not copied

- `data/` (about 176 MB: sample `.pkl` files and a Devign model file) and `input/` (about 82 MB). We do not need them, and large files do not belong in git.
- `baselines.zip` (Jupyter notebooks of the paper's baselines).
- `__pycache__` folders.

## Changes we made

The first commit of this folder is an **unchanged** copy. To see our changes, compare any later commit with that first commit (`git diff <first commit> -- query-strategy-evaluation/third_party/vul-lmgnn`).

Every changed file is listed here, with the date and the reason:

| File | Date | What changed and why |
|---|---|---|
| `joern/graph-for-funcs.sc` | 2026-12-06 | **Rewritten** for Joern v2.0.329. The original does not compile there (`cpg.runScript`, `CfgNode` and other calls from a much older Joern). New script is run with `joern --script ... --param cpgFile=... --param outFile=...`. It writes the same JSON shape. It skips the data-flow (PDG) part, because the Python code never reads the `CFG` and `PDG` lists. It writes all AST and CFG edges with the type `Cpg` (the value of `edge_type` in `configs.json`). It skips external methods and `<global>`. Tested on a 5-line C function: the project's parser keeps all nodes and builds the edges. Not yet tested on real data. Also (2026-12-06): the property `TYPE_FULL_NAME` is written as `ANY` when Joern gives `<empty>` or `<unknown>`, so the text `<empty>` is no longer put in front of node code. |
| `utils/functions/cpg/properties.py` | 2026-12-06 | `line_number()` and `column_number()` now return integers (`int(...)`), so nodes are sorted as numbers, not as text. Tested on a 16-line function: lines come out in numeric order. |

## Problems found in the original, not fixed yet

| Where | Problem |
|---|---|
| `run.py` and `utils/functions/` | `run.py` calls `cpg.parse_to_nodes(...)`, but `utils/functions/cpg/` (a folder) hides `utils/functions/cpg.py` (a file) of the same name, so the function is not found. |
| `run.py` and `utils/process/embeddings.py` | `nodes_to_input` is called with 4 arguments, but it is defined with 5. (Found by reading on 2026-12-03.) |
| `models/LMGNN.py` | It imports `layers` from outside the package. (Found by reading on 2026-12-03.) |
| `utils/functions/cpg/properties.py` | **Fixed 2026-12-06.** Line and column numbers were strings, so the node order was sorted as text ("10" came before "2"). This only changed the node order and which nodes survive the 500-node cut. |
| `utils/functions/cpg/properties.py` | **Fixed 2026-12-06, in the Joern script.** With the current Joern, call nodes have the type `<empty>`, so the text `<empty>` was put in front of their code before it went to CodeBERT. The original expected `ANY`. |
| `configs.json` | `edge_type` is `"Cpg"`. With the old script it probably never matched any edge, so the graph may have had no edges. This cannot be checked now. |
| Prediction | The output is 0.1 × GNN + 0.9 × CodeBERT text classifier, so it is mostly a text model. |
| `models/layers.py` (`Conv.forward`) | **The GNN output is always 1.0.** `fc1` and `fc2` each give one number per graph, so `res` has shape `[batch, 1]`, and `F.softmax(res, dim=1)` over a single column is always 1. Found by reading, not yet confirmed by running. If it is right, the GNN branch carries no information, and the released model is in practice the CodeBERT text classifier alone. |
| `models/LMGNN.py` (`forward`) | `pred = (x + 1e-10) * 0.1 + cls_logit * 0.9` mixes a probability with a raw logit (no softmax on `cls_logit`), then takes `log(...)`. A negative sum gives NaN. |
| `models/LMGNN.py` (`update_nodes`) | Called during training, but it cannot run: it calls `.items()` on a tensor, uses `self.tokenizer(node_code, True)` and an undefined `self.tokenizer_bert`, and sets `data.x` inside a loop. |
| `models/LMGNN.py` and `models/layers.py` | They use `torch.save`, `torch.manual_seed` and `torch.cat` without `import torch` (only `import torch as th`). |

## Not in this folder

Joern (the tool that builds the code graphs) is not copied. It is a separate 1.7 GB program. It is installed on the server, outside git.
