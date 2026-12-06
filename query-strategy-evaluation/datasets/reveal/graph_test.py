"""Graph test: build graphs with Joern for a sample of C functions and measure what happens.

Steps
  1. joern-parse on the sample folder  -> one CPG file
  2. our Joern script (graph-for-funcs.sc) -> one JSON file with all functions
  3. read the JSON with the Vul-LMGNN Python parser and measure each function

Outputs (small files, can go to git):
  <results-dir>/per_function.csv
  <results-dir>/summary.md
Large files stay in <work-dir> (not in git).

Every Joern call has a time limit, because Joern does not always exit after an error.
Standard library only.
"""

import argparse
import csv
import importlib.util
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path


def run(cmd, timeout, log_path, cwd=None):
    """Run a command with a time limit. Returns (status, seconds)."""
    start = time.time()
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
                cwd=cwd,
            )
        status = "ok" if proc.returncode == 0 else f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        status = f"TIMEOUT after {timeout} s"
    return status, time.time() - start


def peak_child_mb():
    # Largest memory use of any finished child process so far (kilobytes on Linux).
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024


def load_vul_parser(vul_dir: Path):
    sys.path.insert(0, str(vul_dir))
    spec = importlib.util.spec_from_file_location("cpgfile", vul_dir / "utils" / "functions" / "cpg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    k = max(0, min(len(values) - 1, round(p / 100 * (len(values) - 1))))
    return values[k]


def file_index(name: str):
    if not name or name == "N/A":
        return None
    try:
        return int(name.split(".c")[0].split("/")[-1])
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sample-dir", type=Path, required=True, help="folder with <n>.c files and index.csv")
    ap.add_argument("--work-dir", type=Path, required=True, help="for the CPG file, JSON file and logs (not in git)")
    ap.add_argument("--results-dir", type=Path, required=True, help="for per_function.csv and summary.md")
    ap.add_argument("--joern-home", type=Path, required=True, help="folder with the joern and joern-parse programs")
    ap.add_argument("--vul-dir", type=Path, required=True, help="the copy of Vul-LMGNN in this repository")
    ap.add_argument("--parse-timeout", type=int, default=600)
    ap.add_argument("--script-timeout", type=int, default=1800)
    ap.add_argument(
        "--max-nodes",
        type=int,
        default=500,
        help="graphs with more nodes (nodes that have code and a line number) are excluded, as in the paper",
    )
    args = ap.parse_args()

    # Joern is started from the work folder, so every path must be absolute.
    for name in ("sample_dir", "work_dir", "results_dir", "joern_home", "vul_dir"):
        setattr(args, name, getattr(args, name).resolve())

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    cpg_file = args.work_dir / "cpg.bin"
    json_file = args.work_dir / "graphs.json"
    for p in (cpg_file, json_file):
        if p.exists():
            p.unlink()

    index = list(csv.DictReader(open(args.sample_dir / "index.csv", encoding="utf-8")))
    n_total = len(index)

    # Step 1
    st1, t1 = run(
        [str(args.joern_home / "joern-parse"), str(args.sample_dir), "--output", str(cpg_file)],
        args.parse_timeout,
        args.work_dir / "joern_parse.log",
    )
    mem1 = peak_child_mb()
    print(f"step 1 joern-parse: {st1}, {t1:.1f} s, peak {mem1:.0f} MB")

    # Step 2
    st2, t2 = "skipped", 0.0
    if st1 == "ok" and cpg_file.exists():
        st2, t2 = run(
            [
                str(args.joern_home / "joern"),
                "--script",
                str(args.vul_dir / "joern" / "graph-for-funcs.sc"),
                "--param",
                f"cpgFile={cpg_file}",
                "--param",
                f"outFile={json_file}",
            ],
            args.script_timeout,
            args.work_dir / "joern_script.log",
            cwd=args.work_dir,
        )
    mem2 = peak_child_mb()
    print(f"step 2 graph script: {st2}, {t2:.1f} s, peak {mem2:.0f} MB")

    # Step 3
    functions_by_idx = {}
    if json_file.exists():
        data = json.loads(json_file.read_text(encoding="utf-8"))
        for fn in data["functions"]:
            idx = file_index(fn.get("file"))
            if idx is not None:
                functions_by_idx.setdefault(idx, []).append(fn)

    parser = load_vul_parser(args.vul_dir)
    Function = parser.Function

    rows = []
    for rec in index:
        idx = int(rec["idx"])
        fns = functions_by_idx.get(idx, [])
        row = {
            "idx": idx,
            "label": rec["label"],
            "project": rec["project"],
            "chars": int(rec["chars"]),
            "n_methods": len(fns),
            "ast_nodes": 0,
            "kept_nodes": 0,
            "edges": 0,
            "status": "no_graph",
            "usable": 0,
        }
        if fns:
            main_fn = max(fns, key=lambda f: len(f["AST"]))  # the biggest method of the file
            nodes = Function(main_fn).get_nodes()
            kept = parser.filter_nodes(nodes)
            ids = set(kept)
            edges = 0
            for nid, node in kept.items():
                for edge in node.edges.values():
                    if edge.type != "Cpg":
                        continue
                    if edge.node_in in ids and edge.node_in != nid:
                        edges += 1
                    if edge.node_out in ids and edge.node_out != nid:
                        edges += 1
            row.update(ast_nodes=len(main_fn["AST"]), kept_nodes=len(kept), edges=edges)
            row["status"] = "ok" if kept else "no_graph"
            row["usable"] = int(row["status"] == "ok" and row["kept_nodes"] <= args.max_nodes)
        rows.append(row)

    with open(args.results_dir / "per_function.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["status"] == "ok"]
    failed = [r for r in rows if r["status"] != "ok"]
    multi = [r for r in rows if r["n_methods"] > 1]
    kept_counts = [r["kept_nodes"] for r in ok]
    over500 = [r for r in ok if r["kept_nodes"] > args.max_nodes]
    usable = [r for r in rows if r["usable"]]
    total_s = t1 + t2

    def stats_for(label):
        sel = [r for r in ok if r["label"] == label]
        k = [r["kept_nodes"] for r in sel]
        return len(sel), (statistics.median(k) if k else None), (max(k) if k else None)

    lines = []
    lines.append("# ReVeal graph test: summary\n")
    lines.append("Made by `datasets/reveal/graph_test.py`. Joern with our rewritten `graph-for-funcs.sc`.\n")
    if st1 != "ok" or st2 != "ok":
        lines.append(f"> **THE TEST DID NOT COMPLETE** (step 1: {st1}; step 2: {st2}). The numbers below are not valid results.")
        lines.append("> Read the logs in the work folder (`joern_parse.log`, `joern_script.log`).\n")
    lines.append("## Result\n")
    lines.append(f"- Functions in the sample: **{n_total}**")
    lines.append(f"- Graphs built: **{len(ok)}** ({100 * len(ok) / n_total:.1f}%)")
    lines.append(f"- No graph (missing or empty): **{len(failed)}** ({100 * len(failed) / n_total:.1f}%)")
    lines.append(f"- Files where Joern found more than one method: {len(multi)} (the biggest method is used)")
    lines.append(
        f"- **Usable** (graph built and at most {args.max_nodes} nodes): **{len(usable)}** "
        f"({100 * len(usable) / n_total:.1f}%) - vulnerable {sum(1 for r in usable if r['label'] == '1')}, "
        f"clean {sum(1 for r in usable if r['label'] == '0')}"
    )
    lines.append("")
    lines.append("## Time and memory\n")
    lines.append("| Step | Status | Seconds | Peak memory (MB, cumulative max) |")
    lines.append("|---|---|---|---|")
    lines.append(f"| 1. joern-parse | {st1} | {t1:.1f} | {mem1:.0f} |")
    lines.append(f"| 2. graph script | {st2} | {t2:.1f} | {mem2:.0f} |")
    lines.append(f"| Total | | {total_s:.1f} | |")
    lines.append(f"\n- Time per function (includes Joern start-up, so this is a rough upper bound): **{total_s / n_total:.2f} s**")
    for n_all in (22734, 18169):
        lines.append(f"- Rough estimate for {n_all} functions: **{total_s / n_total * n_all / 60:.0f} min**")
    lines.append("")
    lines.append("## Graph size (nodes that have code and a line number)\n")
    if kept_counts:
        lines.append("| Measure | Value |")
        lines.append("|---|---|")
        lines.append(f"| Median | {statistics.median(kept_counts):.0f} |")
        lines.append(f"| 90th percentile | {percentile(kept_counts, 90)} |")
        lines.append(f"| Largest | {max(kept_counts)} |")
        lines.append(f"| More than {args.max_nodes} nodes (excluded) | {len(over500)} ({100 * len(over500) / len(ok):.1f}% of the graphs) |")
        lines.append(f"| Median edges per graph | {statistics.median([r['edges'] for r in ok]):.0f} |")
        lines.append("")
        lines.append("| Label | Graphs | Median nodes | Largest |")
        lines.append("|---|---|---|---|")
        for label, name in (("1", "vulnerable"), ("0", "clean")):
            n_l, med, mx = stats_for(label)
            lines.append(f"| {name} | {n_l} | {med} | {mx} |")
    else:
        lines.append("No graphs were built.")
    lines.append("")
    if failed:
        lines.append("## Functions without a graph\n")
        lines.append("| idx | label | chars | methods found |")
        lines.append("|---|---|---|---|")
        for r in failed[:30]:
            lines.append(f"| {r['idx']} | {r['label']} | {r['chars']} | {r['n_methods']} |")
        if len(failed) > 30:
            lines.append(f"\n(first 30 of {len(failed)})")
        lines.append("")
    (args.results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
