"""Run the Active Learning experiment that a config file describes.

    python scripts/run_al.py --config configs/reveal.toml
    python scripts/run_al.py --config configs/reveal.toml --strategies entropy --seeds 0 --rounds 2

The options after --config only change the config for this run (for a quick test).
Results go to results_dir/<strategy>_seed<k>.csv. A run whose file is complete is skipped,
so after a crash you can start the same command again.
Run it from the folder query-strategy-evaluation/.
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import load_config  # noqa: E402
from common.loop import is_finished, run_active_learning  # noqa: E402
from common.registry import get_dataset_class, get_model_class, get_strategy  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--strategies", nargs="+", help="override [run] strategies")
    ap.add_argument("--seeds", nargs="+", type=int, help="override [run] seeds")
    ap.add_argument("--rounds", type=int, help="override [active_learning] rounds")
    ap.add_argument("--results-dir", help="override [run] results_dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    strategies = args.strategies or cfg.run.strategies
    seeds = args.seeds or cfg.run.seeds
    if args.rounds is not None:
        cfg.active_learning._values["rounds"] = args.rounds
    results_dir = ROOT / (args.results_dir or cfg.run.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    # The config of this run goes next to the results. The overrides are written in a note.
    shutil.copyfile(args.config, results_dir / "config_used.toml")
    (results_dir / "overrides.txt").write_text(
        f"strategies={strategies}\nseeds={seeds}\nrounds={cfg.active_learning.rounds}\n", encoding="utf-8"
    )

    dataset = get_dataset_class(cfg.run.dataset)(cfg, ROOT)
    model = get_model_class(cfg.run.model)(dataset, cfg)
    for seed in seeds:
        for name in strategies:
            if is_finished(results_dir, name, seed, cfg.active_learning.rounds):
                print(f"[{name} seed {seed}] already finished, skipped")
                continue
            run_active_learning(cfg, dataset, model, get_strategy(name), seed, results_dir)


if __name__ == "__main__":
    main()
