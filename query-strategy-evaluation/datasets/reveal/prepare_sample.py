"""Make a small, balanced test sample of ReVeal functions, one C file per function.

Input : vulnerables.json and non-vulnerables.json (the official ReVeal files).
Output: <out-dir>/<n>.c            one function per file (the number n is its index)
        <out-dir>/index.csv        idx, label, project, hash, chars
        <out-dir>/cleaning_report.json  how many rows were dropped and why

Cleaning applied before sampling (this is only for the graph test, not the final cleaning):
  1. A function text that appears with BOTH labels is dropped (all its rows).
  2. A function text that appears more than once with the same label is kept once.
Texts are compared after collapsing all white space.

When a file is written, the macros `_U_` and `TSRMLS_*` are removed from the text (decided
2026-12-06). Joern's C parser fails on them. The written text differs from the original only there.

--per-class 0 means: use all functions that are left after the cleaning (the full run).

Standard library only.
"""

import argparse
import csv
import json
import random
import re
from pathlib import Path

# Macros that Joern's C parser cannot handle. They are removed before parsing.
MACRO_RE = re.compile(r"\b(?:_U_|TSRMLS_[A-Z]+)\b")


def norm(text: str) -> str:
    return " ".join(text.split())


def remove_macros(text: str) -> str:
    return MACRO_RE.sub("", text)


def load_rows(raw_dir: Path):
    rows = []
    for name, label in (("vulnerables.json", 1), ("non-vulnerables.json", 0)):
        records = json.loads((raw_dir / name).read_text(encoding="utf-8"))
        for rec in records:
            rows.append(
                {
                    "code": rec["code"],
                    "hash": rec.get("hash"),
                    "project": rec.get("project"),
                    "label": label,
                }
            )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load_rows(args.raw_dir)

    labels_by_text = {}
    for r in rows:
        labels_by_text.setdefault(norm(r["code"]), set()).add(r["label"])

    seen = set()
    kept = []
    dropped_conflict = 0
    dropped_repeat = 0
    for r in rows:
        key = norm(r["code"])
        if len(labels_by_text[key]) > 1:
            dropped_conflict += 1
            continue
        if key in seen:
            dropped_repeat += 1
            continue
        seen.add(key)
        kept.append(r)

    n_pos = sum(r["label"] for r in kept)
    report = {
        "rows_raw": len(rows),
        "rows_raw_vulnerable": sum(r["label"] for r in rows),
        "rows_dropped_conflicting_labels": dropped_conflict,
        "rows_dropped_repeated_text": dropped_repeat,
        "rows_after_cleaning": len(kept),
        "vulnerable_after_cleaning": n_pos,
        "clean_after_cleaning": len(kept) - n_pos,
        "per_class_in_sample": args.per_class,
        "seed": args.seed,
    }

    rng = random.Random(args.seed)
    if args.per_class == 0:
        sample = list(kept)
    else:
        sample = []
        for label in (1, 0):
            pool = [r for r in kept if r["label"] == label]
            sample += rng.sample(pool, args.per_class)
    rng.shuffle(sample)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    changed = 0
    with open(args.out_dir / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label", "project", "hash", "chars"])
        for i, r in enumerate(sample):
            text = remove_macros(r["code"])
            changed += text != r["code"]
            with open(args.out_dir / f"{i}.c", "w", newline="\n", encoding="utf-8") as cf:
                cf.write(text)
            w.writerow([i, r["label"], r["project"], r["hash"], len(text)])

    report["functions_written"] = len(sample)
    report["functions_changed_by_macro_rule"] = changed
    (args.out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {len(sample)} functions to {args.out_dir}")


if __name__ == "__main__":
    main()
