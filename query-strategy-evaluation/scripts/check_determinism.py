"""Check whether training is exactly repeatable on the GPU, and how much the deterministic mode costs.

For two training-set sizes the same training (same seed, same data) is run twice. The test
predictions of the two runs are compared. Run it once with and once without --deterministic:

    python scripts/check_determinism.py --config configs/reveal.toml
    python scripts/check_determinism.py --config configs/reveal.toml --deterministic

Run it from the folder query-strategy-evaluation/.
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Must be set before CUDA starts. It makes the matrix multiplications of cuBLAS repeatable.
if "--deterministic" in sys.argv:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.config import load_config  # noqa: E402
from common.metrics import pr_auc  # noqa: E402
from common.registry import get_dataset_class, get_model_class  # noqa: E402
from common.splits import stratified_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--sizes", nargs="+", type=int, default=[200, 2000])
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    print(f"deterministic mode: {args.deterministic}", flush=True)

    dataset = get_dataset_class(cfg.run.dataset)(cfg, ROOT)
    model = get_model_class(cfg.run.model)(dataset, cfg)
    labels = dataset.labels
    pool, val, test = stratified_split(
        labels, cfg.data.pool_fraction, cfg.data.validation_fraction, cfg.data.test_fraction, 0
    )
    rng = np.random.default_rng(0)

    for size in args.sizes:
        train_idx = np.sort(rng.choice(pool, size, replace=False))
        outputs = []
        for run in (1, 2):
            model.reset(0)  # the same seed both times
            t0 = time.time()
            info = model.train(train_idx, val)
            seconds = time.time() - t0
            p = model.predict_proba(test)
            outputs.append(p)
            print(f"  size {size} run {run}: {seconds:.0f} s, epochs {info['epochs']}, "
                  f"test PR-AUC {pr_auc(labels[test], p):.4f}", flush=True)
        diff = np.abs(outputs[0] - outputs[1])
        print(f"  size {size}: identical predictions: {np.array_equal(outputs[0], outputs[1])}, "
              f"largest difference in a probability {diff.max():.2e}, mean {diff.mean():.2e}", flush=True)


if __name__ == "__main__":
    main()
