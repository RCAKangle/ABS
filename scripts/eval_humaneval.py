# scripts/eval_humaneval.py
# Final stable evaluator for HumanEval using EvalPlus.
#
# Key guarantees:
# 1) Use --samples (NOT -s) to avoid Fire keyword bug.
# 2) Run EvalPlus in a clean temporary workdir.
# 3) Archive all raw outputs for auditing & reproducibility.
# 4) Never rely on cwd side-effects.
#
# English comments required for code.

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run EvalPlus HumanEval safely.")
    p.add_argument("--samples", type=str, required=True, help="Path to samples jsonl.")
    p.add_argument("--out_dir", type=str, required=True, help="Final output directory.")
    p.add_argument("--log_dir", type=str, required=True, help="Directory for logs.")
    p.add_argument("--dataset", type=str, default="humaneval", choices=["humaneval"])
    p.add_argument("--keep_workdir", action="store_true", help="Keep temp workdir for debugging.")
    return p.parse_args()


def _mkdir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _copy_tree(src: str, dst: str) -> None:
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _try_extract_summary(workdir: str) -> Optional[Dict[str, Any]]:
    # Heuristic scan for summary-like json files.
    for root, _, files in os.walk(workdir):
        for fn in files:
            if not fn.endswith(".json"):
                continue
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict):
                    if "pass@1" in obj:
                        return {"source": fp, "pass@1": obj["pass@1"], "raw": obj}
                    if "pass@1 (base)" in obj:
                        return {"source": fp, "pass@1": obj["pass@1 (base)"], "raw": obj}
            except Exception:
                continue
    return None


def main() -> None:
    args = parse_args()

    _mkdir(args.out_dir)
    _mkdir(args.log_dir)

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.log_dir, f"evalplus_{args.dataset}_{ts}.log")

    # Create a clean temporary workdir
    workdir = os.path.join(args.out_dir, "_evalplus_workdir", ts)
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)

    # IMPORTANT: use --samples (long form), NOT -s
    cmd = [
        "python", "-m", "evalplus.evaluate",
        args.dataset,
        "--samples", args.samples,
        "--i_just_wanna_run",
        "--test_details",
    ]

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("WORKDIR: " + workdir + "\n")
        f.write("CMD: " + " ".join(cmd) + "\n\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=workdir, stdout=f, stderr=subprocess.STDOUT)

    if proc.returncode != 0:
        raise SystemExit(
            f"EvalPlus failed with code {proc.returncode}. "
            f"See log: {log_path}. Workdir: {workdir}"
        )

    # Archive raw outputs
    archive_root = os.path.join(args.out_dir, "evalplus_raw")
    _mkdir(archive_root)
    archive_dir = os.path.join(archive_root, ts)
    _copy_tree(workdir, archive_dir)

    # Try to extract a concise summary
    summary = _try_extract_summary(workdir)
    if summary is not None:
        with open(os.path.join(args.out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    if not args.keep_workdir:
        shutil.rmtree(workdir, ignore_errors=True)

    print(f"✅ EvalPlus finished successfully")
    print(f"✅ Log: {log_path}")
    print(f"✅ Raw outputs archived to: {archive_dir}")
    if summary is not None:
        print(f"✅ Summary written: eval_summary.json")


if __name__ == "__main__":
    main()
