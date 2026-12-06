"""Check the machine before running the experiments (step P1-0).

Prints Python and library versions, the GPU, Java and Joern, free disk space, network access to the
download sites, and the PR_Risk_Main checkout (Kafka S9 graphs and trained runs).

Uses only the standard library, so it runs even in an empty environment. Run it on the server and on
the laptop:

    python query-strategy-evaluation/scripts/env_check.py

Options:
    --pr-risk-main PATH   the PR_Risk_Main checkout
                          (default: $PR_RISK_MAIN, else ~/FYP_PR_Risk/PR_Risk_Main)
    --no-network          skip the network checks
    --json FILE           also write the report as JSON
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

LIBRARIES = [
    "torch", "torch_geometric", "numpy", "pandas", "scipy", "sklearn", "h5py", "tqdm",
    "transformers", "tree_sitter", "tree_sitter_java", "tree_sitter_c",
]

# Sites the experiments download from or install from.
SITES = {
    "osf.io (Draper VDISC)": "https://osf.io/d45bw",
    "drive.google.com (ReVeal)": "https://drive.google.com",
    "huggingface.co (CodeBERT)": "https://huggingface.co",
    "github.com (Joern, code)": "https://github.com",
    "pypi.org (pip)": "https://pypi.org/simple/pip/",
}


def run(command: list, timeout: int = 15) -> str:
    """First line of a command's output, or why it did not run."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return "not found"
    except Exception as error:  # noqa: BLE001 - this is a diagnostic tool
        return f"failed ({type(error).__name__})"
    text = (done.stdout + done.stderr).strip()
    return " | ".join(text.splitlines()) if text else "no output"


def library_versions() -> dict:
    found = {}
    for name in LIBRARIES:
        try:
            module = importlib.import_module(name)
            found[name] = str(getattr(module, "__version__", "installed (no version)"))
        except Exception as error:  # noqa: BLE001
            found[name] = f"MISSING ({type(error).__name__})"
    return found


def gpu_info() -> dict:
    info = {"nvidia_smi": run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                               "--format=csv,noheader"])}
    try:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            info["gpu_name"] = torch.cuda.get_device_properties(0).name
            info["gpu_free_mb"] = int(free / 2**20)
            info["gpu_total_mb"] = int(total / 2**20)
    except Exception as error:  # noqa: BLE001
        info["torch"] = f"not usable ({type(error).__name__})"
    return info


def java_and_joern() -> dict:
    joern_home = os.environ.get("JOERN_HOME", "")
    return {
        "java": run(["java", "-version"]),
        "joern-parse on PATH": shutil.which("joern-parse") or "not found",
        "JOERN_HOME": joern_home or "not set",
        "JOERN_HOME exists": bool(joern_home) and Path(joern_home).is_dir(),
    }


def disk_info() -> dict:
    info = {}
    for label, path in (("home", Path.home()), ("current folder", Path.cwd())):
        try:
            usage = shutil.disk_usage(path)
            info[label] = f"{usage.free / 2**30:.1f} GB free of {usage.total / 2**30:.1f} GB ({path})"
        except OSError as error:
            info[label] = f"failed ({error})"
    return info


def fetch_status(url: str, timeout: int) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "env-check"})
    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return f"reachable (HTTP {response.status}, {time.time() - start:.1f} s)"
    except urllib.error.HTTPError as error:
        return f"reachable (HTTP {error.code})"  # the site answered, so it can be reached
    except Exception as error:  # noqa: BLE001
        return f"NOT reachable ({type(error).__name__})"


def check_sites(sites: dict, timeout: int = 8) -> dict:
    """Check every site in parallel, with a hard limit.

    urllib's timeout does not cover the DNS lookup, which can hang, so each check runs in its own
    daemon thread and is given up on after `timeout + 4` seconds.
    """
    answers: dict = {}

    def worker(name: str, url: str) -> None:
        answers[name] = fetch_status(url, timeout)

    threads = [threading.Thread(target=worker, args=item, daemon=True) for item in sites.items()]
    for thread in threads:
        thread.start()
    deadline = time.time() + timeout + 4
    for thread in threads:
        thread.join(max(0.0, deadline - time.time()))
    return {name: answers.get(name, f"NOT reachable (no answer in {timeout + 4} s)") for name in sites}


def pr_risk_main_info(path: Path) -> dict:
    info = {"path": str(path), "exists": path.is_dir()}
    if not path.is_dir():
        return info
    info["git_commit"] = run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"])
    splits = path / "study" / "splits" / "apache_kafka"
    info["kafka_split_files"] = sorted(p.name for p in splits.glob("*.csv")) if splits.is_dir() else "missing"
    graphs = path / "study" / "graphs" / "kafka_S9"
    info["kafka_S9_graphs (expect 4395)"] = (
        sum(1 for _ in graphs.glob("PR_*")) if graphs.is_dir() else "folder missing")
    runs = path / "study" / "outputs" / "gnn" / "S9"
    if runs.is_dir():
        counts = Counter(p.parent.parent.name for p in runs.glob("*/seed*/run.json"))
        info["S9_finished_runs_per_setting"] = dict(sorted(counts.items())) or "none"
    else:
        info["S9_finished_runs_per_setting"] = "folder missing"
    return info


def show(title: str, values: dict) -> None:
    print(f"\n== {title}")
    width = max((len(str(key)) for key in values), default=0)
    for key, value in values.items():
        print(f"  {str(key):<{width}}  {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_root = os.environ.get("PR_RISK_MAIN", "~/FYP_PR_Risk/PR_Risk_Main")
    parser.add_argument("--pr-risk-main", default=default_root)
    parser.add_argument("--no-network", action="store_true")
    parser.add_argument("--json", default=None, help="also write the report to this file")
    args = parser.parse_args()

    report = {
        "machine": {
            "host": platform.node(),
            "system": f"{platform.system()} {platform.release()}",
            "python": sys.version.split()[0],
            "python_path": sys.executable,
        },
        "libraries": library_versions(),
        "gpu": gpu_info(),
        "java_and_joern": java_and_joern(),
        "disk": disk_info(),
        "pr_risk_main": pr_risk_main_info(Path(args.pr_risk_main).expanduser()),
    }
    if not args.no_network:
        report["network"] = check_sites(SITES)

    for title, values in report.items():
        show(title, values)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"\nReport written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
