"""Convert the task images a rollout will need to SIFs ahead of time, on CPU.

Almost every tmax-15k task has its own image, a conversion takes minutes, and
``ensure_sif`` serialises them, so leaving it to the rollout job spends GPU time
on downloads. Run this first, as a Slurm array: each array task takes every
``num_shards``-th image of the same selection the rollout will use (same
``--index``, ``--num-tasks``, ``--seed``, ``--task-list``).

The limit is Docker Hub, not CPU: 100 anonymous pulls per hour per IP, and
a cluster's outbound address is usually shared. Keep the array throttled (``%6``), and a
rate-limited pull is retried after a wait. Images already converted are skipped,
so rerunning the same array only fills gaps.

    python -m mi_terminal.prepull --index datasets/.../tasks_index.jsonl --num-tasks 10

Standard library only (see harness.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import tasks
from .sandbox import ensure_sif, image_sif_path

_RATE_LIMITED = ("toomanyrequests", "429", "rate limit")


def select_images(entries: list[dict], shard: int, num_shards: int) -> list[str]:
    """Distinct images in selection order, then this shard's share of them."""
    images = list(dict.fromkeys(e["image"] for e in entries))
    return images[shard::num_shards]


def convert(image: str, sif_dir: str, retries: int, wait_s: int) -> str | None:
    """Convert one image; return an error message, or None on success."""
    for attempt in range(retries + 1):
        try:
            ensure_sif(image, sif_dir)
            return None
        except RuntimeError as exc:
            message = str(exc)
            if attempt < retries and any(k in message.lower() for k in _RATE_LIMITED):
                print(f"  rate limited, waiting {wait_s}s ({attempt + 1}/{retries})", flush=True)
                time.sleep(wait_s)
                continue
            return message
    return "unreachable"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True)
    p.add_argument("--num-tasks", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task-list", default=None)
    p.add_argument("--start", type=int, default=0,
                   help="skip the first N tasks of the selection, e.g. --num-tasks 1000 --start 500 "
                        "converts only what a 1000-task run adds to a 500-task one")
    p.add_argument("--sif-dir", default="images/tasks")
    p.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--rate-limit-wait", type=int, default=900, help="seconds")
    args = p.parse_args(argv)

    entries = tasks.load_index(args.index, args.num_tasks, args.seed, args.task_list)[args.start:]
    images = select_images(entries, args.shard, args.num_shards)
    print(f"shard {args.shard}/{args.num_shards}: {len(images)} images", flush=True)

    stats = {"converted": 0, "cached": 0, "failed": 0}
    for image in images:
        path = image_sif_path(image, args.sif_dir)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            stats["cached"] += 1
            continue
        start = time.time()
        error = convert(image, args.sif_dir, args.retries, args.rate_limit_wait)
        if error:
            stats["failed"] += 1
            print(f"  FAILED {image}: {error}", flush=True)
        else:
            stats["converted"] += 1
            print(f"  ok {image}  {time.time() - start:.0f}s  "
                  f"{os.path.getsize(path) / 1e6:.0f} MB", flush=True)
    print(json.dumps(stats))
    if stats["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
