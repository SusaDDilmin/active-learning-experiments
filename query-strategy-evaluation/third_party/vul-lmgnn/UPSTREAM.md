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
| *(none yet)* | | |

## Not in this folder

Joern (the tool that builds the code graphs) is not copied. It is a separate 1.7 GB program. It is installed on the server, outside git.
