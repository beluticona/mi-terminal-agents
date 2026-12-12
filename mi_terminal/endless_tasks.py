"""Endless Terminals tasks in the TMax task layout, so the same harness runs them.

Each built Endless task (``endless-tasks/<id>/environment/container.sif``) becomes

    <out>/<id>/instruction.md
    <out>/<id>/tests/test_final_state.py
    <out>/<id>/tests/test.sh          ours: pytest only, writes /logs/verifier/reward.txt
    <out>/<id>/solution/solve.sh      the task's reference solution

plus one line in ``<out>/index.jsonl`` whose ``image`` is the task's own SIF, which
``sandbox.image_sif_path`` uses as is. Endless's own ``test.sh`` apt-installs curl
and fetches uv before running pytest; apt fails in our unprivileged containers and
the images already ship python3 and pytest, so the verifier runs pytest directly.

    python -m mi_terminal.endless_tasks build --tasks endless-tasks --out tmax-data/endless/tasks
    python -m mi_terminal.endless_tasks oracle --index tmax-data/endless/tasks/index.jsonl \
        --out tmax-data/endless/oracle.jsonl

``oracle`` checks every task in our sandbox: the untouched start state must fail
the verifier and the reference solution must pass it. Tasks that fail either check
cannot give a clean reward and are left out of training.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

TEST_SH = """#!/bin/bash
mkdir -p /logs/verifier
cd /home/user 2>/dev/null || cd /
if python3 -m pytest -q -p no:cacheprovider /tests/test_final_state.py; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""


def _summary(path: str) -> float | None:
    try:
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        return j["num_success"] / j["num_runs"]
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return None


def build(tasks_root: str, out: str) -> dict:
    os.makedirs(out, exist_ok=True)
    stats = {"tasks": 0, "built": 0, "no_tests": 0}
    rows = []
    for src in sorted(glob.glob(os.path.join(tasks_root, "task_*"))):
        stats["tasks"] += 1
        task_id = os.path.basename(src)
        sif = os.path.join(src, "environment", "container.sif")
        test = os.path.join(src, "tests", "test_final_state.py")
        if not os.path.isfile(sif):
            continue
        if not os.path.isfile(test):
            stats["no_tests"] += 1
            continue
        dst = os.path.join(out, task_id)
        os.makedirs(os.path.join(dst, "tests"), exist_ok=True)
        shutil.copyfile(os.path.join(src, "instruction.md"), os.path.join(dst, "instruction.md"))
        shutil.copyfile(test, os.path.join(dst, "tests", "test_final_state.py"))
        with open(os.path.join(dst, "tests", "test.sh"), "w", encoding="utf-8") as f:
            f.write(TEST_SH)
        solve = os.path.join(src, "solution", "solve.sh")
        if os.path.isfile(solve):
            os.makedirs(os.path.join(dst, "solution"), exist_ok=True)
            shutil.copyfile(solve, os.path.join(dst, "solution", "solve.sh"))
        llama = glob.glob(os.path.join(src, "solution", "meta-llama_Llama-3.2-3B*summary.json"))
        rows.append({"task_id": task_id, "image": os.path.abspath(sif), "task_dir": os.path.abspath(dst),
                     "source": "endless", "o3_pass": _summary(os.path.join(src, "solution", "o3_summary.json")),
                     "llama3b_pass": _summary(llama[0]) if llama else None})
        stats["built"] += 1
    with open(os.path.join(out, "index.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return stats


def oracle_one(entry: dict, sif_dir: str) -> dict:
    from .rollout import run_verifier
    from .sandbox import ApptainerSandbox

    row = {"task_id": entry["task_id"]}
    for check in ("initial", "solution"):
        box = ApptainerSandbox(entry["image"], sif_dir)
        try:
            box.start()
            if check == "solution":
                box.put_directory(os.path.join(entry["task_dir"], "solution"), "/solution")
                run = box.run("cd /home/user 2>/dev/null; bash /solution/solve.sh", timeout=300)
                row["solve_exit"] = run.exit_code
            row[check], out = run_verifier(box, entry["task_dir"], timeout=300)
            if row[check] == (0.0 if check == "initial" else 1.0):
                continue
            row[f"{check}_output"] = out[-600:]
        except Exception as exc:  # a broken image must not stop the sweep
            row[check], row[f"{check}_error"] = None, f"{type(exc).__name__}: {exc}"[:300]
        finally:
            box.close()
    row["ok"] = row.get("initial") == 0.0 and row.get("solution") == 1.0
    return row


def oracle(index: str, out: str, sif_dir: str, workers: int) -> dict:
    with open(index, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {json.loads(line)["task_id"] for line in f if line.strip()}
    todo = [e for e in entries if e["task_id"] not in done and os.path.isfile(os.path.join(e["task_dir"], "solution", "solve.sh"))]
    print(f"{len(entries)} tasks, {len(done)} already checked, {len(todo)} to check", flush=True)
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(lambda e: oracle_one(e, sif_dir), todo)):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(todo)}", flush=True)
    with open(out, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {"checked": len(rows), "ok": sum(r["ok"] for r in rows),
            "initial_passes": sum(r.get("initial") == 1.0 for r in rows),
            "solution_fails": sum(r.get("solution") == 0.0 for r in rows),
            "errors": sum(r.get("initial") is None or r.get("solution") is None for r in rows)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tasks", default="endless-tasks")
    b.add_argument("--out", default="tmax-data/endless/tasks")
    o = sub.add_parser("oracle")
    o.add_argument("--index", default="tmax-data/endless/tasks/index.jsonl")
    o.add_argument("--out", default="tmax-data/endless/oracle.jsonl")
    o.add_argument("--sif-dir", default="images/tasks")
    o.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.tasks, args.out)))
    else:
        print(json.dumps(oracle(args.index, args.out, args.sif_dir, args.workers)))


if __name__ == "__main__":
    main()
