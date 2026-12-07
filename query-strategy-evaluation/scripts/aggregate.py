"""Collect the result files of a run and make the summary numbers and the figures.

Run from the folder query-strategy-evaluation/:
    python scripts/aggregate.py --results-dir results/reveal_al --out-dir <folder for summary.json and the figures>

It reads  <results-dir>/<strategy>_seed<k>.csv  (one file per strategy and seed, written by run_al.py),
and writes
    summary.json                  all numbers (the Word report is built from this file)
    fig_pr_auc_curves.png         PR-AUC against the number of labelled functions (mean, band = lowest to highest seed)
    fig_vulnerable_share.png      share of vulnerable functions among the functions the strategy chose
    fig_aulc_per_seed.png         AULC of every seed (dots) and the mean (bar)
    Every figure is also saved as a PDF (vector) with the same name, for the LaTeX report.

Summary numbers
    AULC               = mean of the PR-AUC values of all rounds (round 0 to the last round), one value per seed.
    spread (std)       = population standard deviation over the seeds (ddof = 0).
    vulnerable share   = (vulnerable labelled at the end - at the start) / (labelled at the end - at the start).
A strategy that is not in the results folder is skipped, so the same command works when new strategies are added.
"""

import argparse
import csv
import json
import textwrap
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42  # real fonts in the PDF figures

# Fixed order, name and colour of every strategy (the colour follows the strategy, never its rank).
# Colours: the validated categorical palette of the dataviz skill (checked for colour-blind separation);
# Random is a neutral grey because it is the baseline.
STRATEGIES = [
    ("random", "Random", "#707070", "o", (0, (4, 3))),
    ("entropy", "Entropy", "#257de0", "s", "-"),
    ("core_set", "Core-Set", "#f47230", "^", "-"),
    ("bald", "BALD", "#00b894", "D", "-"),
    ("badge", "BADGE", "#6a4ce2", "v", "-"),
    ("uherding", "Uncertainty Herding", "#ee7fac", "P", "-"),
    ("autoal", "AutoAL", "#008a17", "X", "-"),
    ("autoal_equal", "AutoAL control", "#008a17", "x", (0, (2, 2))),  # control: untrained SearchNet, every weight 0.5
]
INK = "#1f2328"
GRID = "#e3e6ea"


def read_run(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["round"]))
    keys = ("n_labelled", "n_labelled_positive", "pr_auc", "roc_auc", "f1", "select_seconds", "train_seconds")
    out = {}
    for k in keys:
        out[k] = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
    out["round"] = np.array([int(r["round"]) for r in rows])
    return out


def collect(results_dir, strategies):
    data = {}
    for key, *_ in STRATEGIES:
        if strategies and key not in strategies:
            continue
        files = sorted(Path(results_dir).glob(f"{key}_seed*.csv"))
        files = [f for f in files if not f.name.endswith("_queries.csv")]
        if not files:
            continue
        seeds = [int(f.stem.split("seed")[1]) for f in files]
        runs = [read_run(f) for f in files]
        n_rounds = {len(r["round"]) for r in runs}
        if len(n_rounds) != 1 or min(n_rounds) < 2:
            print(f"skipped {key}: the runs have different numbers of rounds {sorted(n_rounds)}")
            continue
        data[key] = (seeds, runs)
    return data


def summarise(data):
    summary = {}
    for key, (seeds, runs) in data.items():
        pr = np.stack([r["pr_auc"] for r in runs])  # seeds x rounds
        n_lab = runs[0]["n_labelled"]
        pos = np.stack([r["n_labelled_positive"] for r in runs])
        share = (pos[:, -1] - pos[:, 0]) / (n_lab[-1] - n_lab[0])
        aulc = pr.mean(1)

        def ms(x):
            return {"mean": float(np.mean(x)), "std": float(np.std(x))}

        summary[key] = {
            "seeds": seeds,
            "n_rounds": int(pr.shape[1]),
            "n_labelled": n_lab.tolist(),
            "pr_auc_mean": pr.mean(0).tolist(),
            "pr_auc_min": pr.min(0).tolist(),
            "pr_auc_max": pr.max(0).tolist(),
            "aulc_per_seed": aulc.tolist(),
            "aulc": ms(aulc),
            "final_pr_auc_per_seed": pr[:, -1].tolist(),
            "final_pr_auc": ms(pr[:, -1]),
            "final_f1": ms([r["f1"][-1] for r in runs]),
            "final_roc_auc": ms([r["roc_auc"][-1] for r in runs]),
            "start_vulnerable": float(pos[:, 0].mean()),
            "final_vulnerable": float(pos[:, -1].mean()),
            "vulnerable_share_of_picks": ms(share),
            "select_seconds_mean": float(np.nanmean(np.stack([r["select_seconds"] for r in runs])[:, :-1])),
            "train_seconds_mean": float(np.nanmean(np.stack([r["train_seconds"] for r in runs]))),
        }
    return summary


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9aa1a9")
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_curves(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=200)
    style(ax)
    ends = []
    for key, name, colour, marker, ls in STRATEGIES:
        if key not in summary:
            continue
        s = summary[key]
        x = np.array(s["n_labelled"])
        ax.fill_between(x, s["pr_auc_min"], s["pr_auc_max"], color=colour, alpha=0.10, linewidth=0)
        ax.plot(x, s["pr_auc_mean"], color=colour, linewidth=2, linestyle=ls, marker=marker, markersize=5,
                markevery=4, markeredgecolor="white", markeredgewidth=0.8, label=name, zorder=3)
        ends.append((s["pr_auc_mean"][-1], name, colour))
    ax.set_xlabel("Number of labelled functions", color=INK, fontsize=10)
    ax.set_ylabel("PR-AUC on the test set", color=INK, fontsize=10)
    ax.set_xlim(0, max(summary[k]["n_labelled"][-1] for k in summary) * 1.0 + 100)
    ax.set_ylim(0.10, None)
    # Direct labels at the right end, moved apart when two lines end close together.
    ends.sort()
    ymin, ymax = ax.get_ylim()
    gap = (ymax - ymin) * 0.045
    placed = []
    for y, name, colour in ends:
        yy = y if not placed else max(y, placed[-1] + gap)
        placed.append(yy)
        ax.annotate(name, (ax.get_xlim()[1], yy), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK, annotation_clip=False)
    leg = ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.subplots_adjust(right=0.79)
    fig.savefig(path, facecolor="white")
    fig.savefig(Path(path).with_suffix(".pdf"), facecolor="white")  # vector copy for the LaTeX report
    plt.close(fig)


def fig_share(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=200)
    style(ax)
    names, vals, errs, cols = [], [], [], []
    for key, name, colour, *_ in STRATEGIES:
        if key in summary:
            names.append(name)
            vals.append(100 * summary[key]["vulnerable_share_of_picks"]["mean"])
            errs.append(100 * summary[key]["vulnerable_share_of_picks"]["std"])
            cols.append(colour)
    x = np.arange(len(names))
    ax.bar(x, vals, width=0.55, color=cols, zorder=3)
    ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(n, 11) for n in names], fontsize=9, color=INK)
    ax.set_ylabel("Vulnerable functions among the picks (%)", color=INK, fontsize=10)
    ax.set_ylim(0, max(vals) * 1.25)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    fig.savefig(Path(path).with_suffix(".pdf"), facecolor="white")  # vector copy for the LaTeX report
    plt.close(fig)


def fig_aulc(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=200)
    style(ax)
    names = []
    for i, (key, name, colour, marker, _) in enumerate([s for s in STRATEGIES if s[0] in summary]):
        s = summary[key]
        names.append(name)
        ax.plot([i - 0.28, i + 0.28], [s["aulc"]["mean"]] * 2, color=colour, linewidth=3, zorder=2)
        jitter = np.linspace(-0.12, 0.12, len(s["aulc_per_seed"]))
        ax.scatter(i + jitter, s["aulc_per_seed"], s=38, color=colour, edgecolor="white", linewidth=0.8, zorder=3,
                   marker=marker)
        names[-1] = textwrap.fill(name, 11) + "\nmean " + format(s["aulc"]["mean"], ".3f")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9, color=INK)
    ax.set_ylabel("AULC (mean PR-AUC over the rounds)", color=INK, fontsize=10)
    lo = min(min(summary[k]["aulc_per_seed"]) for k in summary)
    hi = max(max(summary[k]["aulc_per_seed"]) for k in summary)
    ax.set_ylim(lo - 0.02, hi + 0.03)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    fig.savefig(Path(path).with_suffix(".pdf"), facecolor="white")  # vector copy for the LaTeX report
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--strategies", nargs="+", help="only these strategies (default: all found)")
    args = ap.parse_args()

    data = collect(args.results_dir, args.strategies)
    if not data:
        raise SystemExit(f"No result files found in {args.results_dir}")
    summary = summarise(data)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    fig_curves(summary, args.out_dir / "fig_pr_auc_curves.png")
    fig_share(summary, args.out_dir / "fig_vulnerable_share.png")
    fig_aulc(summary, args.out_dir / "fig_aulc_per_seed.png")
    print(f"{'strategy':<22}{'seeds':>6}{'AULC':>16}{'final PR-AUC':>18}{'F1':>8}{'ROC':>8}{'vuln end':>10}{'share':>8}")
    for key, name, *_ in STRATEGIES:
        if key in summary:
            s = summary[key]
            print(f"{name:<22}{len(s['seeds']):>6}"
                  f"{s['aulc']['mean']:>10.3f} ± {s['aulc']['std']:.3f}"
                  f"{s['final_pr_auc']['mean']:>12.3f} ± {s['final_pr_auc']['std']:.3f}"
                  f"{s['final_f1']['mean']:>8.3f}{s['final_roc_auc']['mean']:>8.3f}"
                  f"{s['final_vulnerable']:>10.0f}{100 * s['vulnerable_share_of_picks']['mean']:>7.1f}%")


if __name__ == "__main__":
    main()
