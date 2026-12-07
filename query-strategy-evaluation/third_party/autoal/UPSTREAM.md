# AutoAL: copied third-party code (for reading only)

This folder holds a copy of the AutoAL code. It is **not our code**. The original authors wrote it.
We do **not** run or import it. It is here as a reference for our own implementation of AutoAL
(decided 2026-12-07: we write our own code and use this code to check the details).

| Item | Value |
|---|---|
| Original repository | https://github.com/haizailache999/AutoAL |
| Copied commit | `5200ce7b2780467e292001c3583b59e50fcfe6bc` (2025-05-18, "Update README.md") |
| Date copied | 2026-12-07 |
| Licence | MIT License (the original `LICENCE` file is in this folder). Copyright (c) 2022 Xueying Zhan @CityU @ Baidu Research. The licence says the copyright notice must stay with copies. |
| Paper | "AutoAL: Automated Active Learning with Differentiable Query Strategy Search" (Wang, Zhan, Huang; ICML 2025) |

The source files have no copyright headers.

## What was copied

All Python files (`demo_final.py`, `AL_model.py`, `nets.py`, `get_idx.py`, `lossnet.py`, `arguments.py`, `parameters.py`, `data.py`, and others),
the folders `query_strategies/` and `query_strategy/` (the candidate strategies), `LICENCE`, `README.md` and `environment.yml`.
53 files, about 300 KB.

## What was not copied

- `assets/` (images of the README, about 330 KB).
- The folders `data/`, `basicmodel/`, `modelpara/` and `result/` (they only hold a short `readme.md` each).
- The `.git` folder.

## Changes we made

None. This is an **unchanged** copy. If we ever change a file, it must be listed here with the date and the reason.

## What we found by reading it (2026-12-07)

The full list is in the AutoAL part of `plans/plan-query-strategy-evaluation/v1/notes/Query_Strategies_Explained.md`. In short:

| Where | Finding |
|---|---|
| `AL_model.py` and `nets.py` (`forward_mid`) | The score goes through `sigmoid(1e11 x (score - cutoff))`, a step function. Its gradient is 0 almost everywhere (a simulation of the formula gave 0 non-zero gradients in 210,000 samples), so SearchNet gets almost no learning signal. Found by reading and by a simulation of the formula, not by running the code. |
| `AL_model.py` (`_backward_step`) | The loss prediction loss is computed but not added to the SearchNet loss. |
| `nets.py` (`predict2`, `forward`) | The output of the loss prediction module is not used in the score or in the choice. |
| `AL_model.py` (`_backward_step`) | The penalty on the number of selected functions (`add_loss`) is a Python number made with `math.exp` from a counted integer, so it has no gradient and does not change the training (found 2026-12-07, by reading). |
| `demo_final.py` | FitNet and SearchNet are created only in round 1 (`train_2_1`) and are not restarted in later rounds. The task model is trained again from scratch every round. |
| `get_idx.py` | The 7 candidates vote with the task model, which has already trained on the functions that act as the pretend pool. |
| `demo_final.py` and `nets.py` | The code is made for images: `range(0, 50000)` is hard-coded, the SearchNet output size 7 is marked `#config`, and the feature sizes of the loss module belong to ResNet-18 on images. |
| Paper and code | Eq. 6 of the paper puts the sigmoid on the 7 weights, but the code puts it on the final score. |

## Not in this folder

The image datasets (CIFAR, SVHN, TinyImageNet, MedMNIST) and the ImageNet-pretrained ResNet-18 weights are not copied. We do not use them.
