"""Build graphs with Joern for a folder of C functions and measure what happens.

Used for the 300-function test and for the full ReVeal build.

Steps, for each batch of functions
  1. joern-parse on the batch folder   -> one CPG file
  2. our Joern script (graph-for-funcs.sc) -> one JSON file for the batch
  3. read the JSON with the Vul-LMGNN Python parser and measure each function

Outputs (small files, can go to git):
  <results-dir>/per_function.csv
  <results-dir>/summary.md
Large files stay in <work-dir> (not in git): one folder per batch with graphs.json and the logs.
The temporary files of a batch (copy of the C files, CPG file, Joern workspace) are deleted after
the batch, unless --keep-cpg is given.

--batch-size 0 means one batch with all functions. A large run needs batches: Joern and the JSON
text must fit in memory (the Vul-LMGNN authors also used batches of 500).
--resume skips the Joern steps of a batch whose graphs.json already exists.

Every Joern call has a time limit, because Joern does not always exit after an error.
Standard library only.
"""

import argparse
import csv
import importlib.util
import json
import resource
import shutil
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


def analyse_batch(json_file: Path, batch_index, parser, max_nodes):
    """Measure every function of one batch. Returns a list of row dicts."""
    functions_by_idx = {}
    if json_file.exists():
        data = json.loads(json_file.read_text(encoding="utf-8"))
        for fn in data["functions"]:
            idx = file_index(fn.get("file"))
            if idx is not None:
                functions_by_idx.setdefault(idx, []).append(fn)
        del data

    rows = []
    for rec in batch_index:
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
            nodes = parser.Function(main_fn).get_nodes()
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
            row["usable"] = int(row["status"] == "ok" and row["kept_nodes"] <= max_nodes)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sample-dir", type=Path, required=True, help="folder with <n>.c files and index.csv")
    ap.add_argument("--work-dir", type=Path, required=True, help="graphs.json and logs per batch (not in git)")
    ap.add_argument("--results-dir", type=Path, required=True, help="for per_function.csv and summary.md")
    ap.add_argument("--joern-home", type=Path, required=True, help="folder with the joern and joern-parse programs")
    ap.add_argument("--vul-dir", type=Path, required=True, help="the copy of Vul-LMGNN in this repository")
    ap.add_argument("--batch-size", type=int, default=0, help="functions per Joern run; 0 = all in one run")
    ap.add_argument("--parse-timeout", type=int, default=600, help="seconds, per batch")
    ap.add_argument("--script-timeout", type=int, default=1800, help="seconds, per batch")
    ap.add_argument(
        "--max-nodes",
        type=int,
        default=500,
        help="graphs with more nodes (nodes that have code and a line number) are excluded, as in the paper",
    )
    ap.add_argument("--keep-cpg", action="store_true", help="keep the CPG file of each batch")
    ap.add_argument("--resume", action="store_true", help="skip the Joern steps of a batch that already has graphs.json")
    args = ap.parse_args()

    # Joern is started from the batch folder, so every path must be absolute.
    for name in ("sample_dir", "work_dir", "results_dir", "joern_home", "vul_dir"):
        setattr(args, name, getattr(args, name).resolve())

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    index = list(csv.DictReader(open(args.sample_dir / "index.csv", encoding="utf-8")))
    n_total = len(index)
    size = args.batch_size if args.batch_size > 0 else n_total
    batches = [index[i : i + size] for i in range(0, n_total, size)]

    parser = load_vul_parser(args.vul_dir)
    rows = []
    batch_info = []  # (k, n, status1, t1, status2, t2)
    wall_start = time.time()

    for k, batch in enumerate(batches):
        bdir = args.work_dir / f"batch_{k:03d}"
        bdir.mkdir(parents=True, exist_ok=True)
        cpg_file = bdir / "cpg.bin"
        json_file = bdir / "graphs.json"
        src = bdir / "src"

        if args.resume and json_file.exists():
            st1, t1, st2, t2 = "resumed", 0.0, "resumed", 0.0
        else:
            for p in (cpg_file, json_file):
                if p.exists():
                    p.unlink()
            if src.exists():
                shutil.rmtree(src)
            src.mkdir()
            for rec in batch:
                shutil.copyfile(args.sample_dir / f"{rec['idx']}.c", src / f"{rec['idx']}.c")

            st1, t1 = run(
                [str(args.joern_home / "joern-parse"), str(src), "--output", str(cpg_file)],
                args.parse_timeout,
                bdir / "joern_parse.log",
            )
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
                    bdir / "joern_script.log",
                    cwd=bdir,
                )

        batch_rows = analyse_batch(json_file, batch, parser, args.max_nodes)
        rows.extend(batch_rows)
        batch_info.append((k, len(batch), st1, t1, st2, t2))

        # Remove the temporary files of the batch.
        if src.exists():
            shutil.rmtree(src)
        ws = bdir / "workspace"
        if ws.exists():
            shutil.rmtree(ws)
        if not args.keep_cpg and cpg_file.exists():
            cpg_file.unlink()

        n_ok = sum(1 for r in batch_rows if r["status"] == "ok")
        n_use = sum(r["usable"] for r in batch_rows)
        print(
            f"batch {k + 1}/{len(batches)}: {len(batch)} functions, parse {st1} {t1:.0f} s, "
            f"script {st2} {t2:.0f} s, graphs {n_ok}, usable {n_use}, "
            f"peak {peak_child_mb():.0f} MB, elapsed {(time.time() - wall_start) / 60:.1f} min",
            flush=True,
        )

    mem = peak_child_mb()
    t_parse = sum(b[3] for b in batch_info)
    t_script = sum(b[5] for b in batch_info)
    all_steps_ok = all(b[2] in ("ok", "resumed") and b[4] in ("ok", "resumed") for b in batch_info)

    with open(args.results_dir / "per_function.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["status"] == "ok"]
    failed = [r for r in rows if r["status"] != "ok"]
    multi = [r for r in rows if r["n_methods"] > 1]
    kept_counts = [r["kept_nodes"] for r in ok]
    over = [r for r in ok if r["kept_nodes"] > args.max_nodes]
    usable = [r for r in rows if r["usable"]]
    total_s = t_parse + t_script

    def stats_for(label):
        sel = [r for r in ok if r["label"] == label]
        k_ = [r["kept_nodes"] for r in sel]
        return len(sel), (statistics.median(k_) if k_ else None), (max(k_) if k_ else None)

    lines = []
    lines.append("# ReVeal graph build: summary\n")
    lines.append("Made by `datasets/reveal/graph_test.py`. Joern with our rewritten `graph-for-funcs.sc`.\n")
    if not all_steps_ok:
        bad = [b for b in batch_info if not (b[2] in ("ok", "resumed") and b[4] in ("ok", "resumed"))]
        lines.append(f"> **{len(bad)} OF {len(batch_info)} BATCHES DID NOT COMPLETE.** Their functions count as having no graph.")
        lines.append("> Read the logs in the work folder (`joern_parse.log`, `joern_script.log` in each batch folder).\n")
    lines.append("## Result\n")
    lines.append(f"- Functions: **{n_total}**")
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
    lines.append("| Step | Seconds |")
    lines.append("|---|---|")
    lines.append(f"| joern-parse (all batches) | {t_parse:.0f} |")
    lines.append(f"| graph script (all batches) | {t_script:.0f} |")
    lines.append(f"| Total of the Joern steps | {total_s:.0f} ({total_s / 60:.1f} min) |")
    lines.append(f"\n- Batches: {len(batches)} of up to {size} functions")
    lines.append(f"- Peak memory of one Joern process (largest over all runs): **{mem:.0f} MB**")
    lines.append(f"- Time per function: **{total_s / n_total:.3f} s**")
    if n_total < 2000:
        lines.append("  (includes Joern start-up, so it is a rough upper bound for a small run)")
    lines.append("")
    if len(batches) > 1:
        lines.append("| Batch | Functions | joern-parse | s | graph script | s |")
        lines.append("|---|---|---|---|---|---|")
        for k, n, s1, a, s2, b in batch_info:
            lines.append(f"| {k} | {n} | {s1} | {a:.0f} | {s2} | {b:.0f} |")
        lines.append("")
    lines.append("## Graph size (nodes that have code and a line number)\n")
    if kept_counts:
        lines.append("| Measure | Value |")
        lines.append("|---|---|")
        lines.append(f"| Median | {statistics.median(kept_counts):.0f} |")
        lines.append(f"| 90th percentile | {percentile(kept_counts, 90)} |")
        lines.append(f"| Largest | {max(kept_counts)} |")
        lines.append(f"| More than {args.max_nodes} nodes (excluded) | {len(over)} ({100 * len(over) / len(ok):.1f}% of the graphs) |")
        lines.append(f"| Median edges per graph | {statistics.median([r['edges'] for r in ok]):.0f} |")
        lines.append("")
        lines.append("| Label | Functions | Graphs built | Usable | Excluded as too big | Median nodes | Largest |")
        lines.append("|---|---|---|---|---|---|---|")
        for label, name in (("1", "vulnerable"), ("0", "clean")):
            n_all = sum(1 for r in rows if r["label"] == label)
            n_l, med, mx = stats_for(label)
            n_use = sum(1 for r in usable if r["label"] == label)
            n_big = sum(1 for r in over if r["label"] == label)
            lines.append(f"| {name} | {n_all} | {n_l} | {n_use} | {n_big} | {med} | {mx} |")
        lines.append("")
        lines.append("| Project | Functions | Graphs built | Usable |")
        lines.append("|---|---|---|---|")
        for proj in sorted({r["project"] for r in rows}):
            lines.append(
                f"| {proj} | {sum(1 for r in rows if r['project'] == proj)} | "
                f"{sum(1 for r in ok if r['project'] == proj)} | {sum(1 for r in usable if r['project'] == proj)} |"
            )
    else:
        lines.append("No graphs were built.")
    lines.append("")
    if failed:
        lines.append("## Functions without a graph\n")
        lines.append(f"{len(failed)} in total; the full list is in `per_function.csv` (status `no_graph`). First 30:\n")
        lines.append("| idx | label | chars | methods found |")
        lines.append("|---|---|---|---|")
        for r in failed[:30]:
            lines.append(f"| {r['idx']} | {r['label']} | {r['chars']} | {r['n_methods']} |")
        lines.append("")
    (args.results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
