"""Index the tmax-15k task corpus into one JSONL file the rollout driver can read.

``allenai/tmax-15k-open-instruct`` is the dataset TMax's RL run consumed. Its
rows carry ``env_config`` (``task_id`` plus the task's Docker ``image``) and the
repo ships ``task-data.tar.gz`` with one directory per task:

    <task_id>/instruction.md
    <task_id>/image.txt              (optional; the image when rows lack one)
    <task_id>/environment/seeds/     (optional; copied to /workspace)
    <task_id>/tests/test.sh          (verifier; writes /logs/verifier/reward.txt)

That layout is read from TMax's environment code; we could not inspect the
dataset itself, so ``build`` reports what it finds rather than assuming.

    python -m mi_terminal.tasks build --dataset-dir datasets/tmax-15k-open-instruct \
        --out datasets/tmax-15k-open-instruct/tasks_index.jsonl

``build`` needs pyarrow (run it inside the vLLM image). ``load_index`` is
standard-library only.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys


def _as_dict(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return {}


def _read_rows(dataset_dir: str) -> list[dict]:
    import pyarrow.parquet as pq

    rows: list[dict] = []
    for path in sorted(glob.glob(os.path.join(dataset_dir, "**", "*.parquet"), recursive=True)):
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def _find_task_dirs(dataset_dir: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for root, dirs, files in os.walk(dataset_dir):
        if "instruction.md" in files:
            found.setdefault(os.path.basename(root), root)
            dirs[:] = []
    return found


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def build_index(dataset_dir: str) -> tuple[list[dict], dict]:
    rows = _read_rows(dataset_dir)
    task_dirs = _find_task_dirs(dataset_dir)

    images: dict[str, str] = {}
    for row in rows:
        env = _as_dict(row.get("env_config"))
        task_id = env.get("task_id") or row.get("task_id") or row.get("ground_truth")
        if isinstance(task_id, str) and env.get("image"):
            images.setdefault(task_id, env["image"])

    entries = []
    skipped = {"no_image": 0, "no_tests": 0}
    for task_id, task_dir in sorted(task_dirs.items()):
        image = images.get(task_id)
        image_file = os.path.join(task_dir, "image.txt")
        if not image and os.path.isfile(image_file):
            image = _read(image_file) or None
        if not image:
            skipped["no_image"] += 1
            continue
        if not os.path.isfile(os.path.join(task_dir, "tests", "test.sh")):
            skipped["no_tests"] += 1
            continue
        entries.append(
            {
                "task_id": task_id,
                "image": image,
                "task_dir": os.path.abspath(task_dir),
                "has_seeds": os.path.isdir(os.path.join(task_dir, "environment", "seeds")),
            }
        )
    report = {
        "parquet_rows": len(rows),
        "rows_with_image": len(images),
        "task_dirs": len(task_dirs),
        "indexed": len(entries),
        "distinct_images": len({e["image"] for e in entries}),
        **{f"skipped_{k}": v for k, v in skipped.items()},
    }
    return entries, report


def load_index(
    path: str, limit: int | None = None, seed: int = 0, task_list: str | None = None
) -> list[dict]:
    """Tasks from the index: those named in ``task_list`` (one id per line, in
    order, ``#`` comments allowed), else a seeded random sample of ``limit``.

    Samples nest: the first k of a larger sample with the same seed are the
    k-sample, so raising ``limit`` only adds tasks.
    """
    with open(path, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    if task_list:
        by_id = {e["task_id"]: e for e in entries}
        with open(task_list, encoding="utf-8") as f:
            ids = [line.split("#", 1)[0].strip() for line in f]
        ids = [i for i in ids if i]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"{task_list}: {len(missing)} ids not in {path}, e.g. {missing[:3]}")
        entries = [by_id[i] for i in ids]
        return entries[:limit] if limit is not None else entries
    if limit is not None and limit < len(entries):
        entries = random.Random(seed).sample(entries, limit)
    return entries


def load_instruction(entry: dict) -> str:
    return _read(os.path.join(entry["task_dir"], "instruction.md"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="scan the dataset and write the task index")
    b.add_argument("--dataset-dir", required=True)
    b.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    entries, report = build_index(args.dataset_dir)
    print(json.dumps(report, indent=2))
    if not entries:
        sys.exit("no usable tasks found; inspect the dataset layout against the module docstring")
    with open(args.out, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    print(f"wrote {len(entries)} tasks to {args.out}")


if __name__ == "__main__":
    main()
