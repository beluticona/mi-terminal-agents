"""Fetch checkpoints and the task corpus from the Hugging Face Hub.

TMax publishes intermediate RL checkpoints as branches of the model repo
(``main`` is step 200 of a 500-step run; open-instruct saved every 20 steps).
The branch names are not documented, so ``refs`` lists them first:

    python -m mi_terminal.download refs allenai/tmax-4b

Then download a selection. ``--every 100`` keeps branches whose step number is
a multiple of 100; ``--revisions`` names them explicitly:

    python -m mi_terminal.download model hamishivi/Qwen3.5-4B
    python -m mi_terminal.download model allenai/tmax-4b --revisions main --every 100
    python -m mi_terminal.download dataset allenai/tmax-15k-open-instruct

Checkpoints land in ``models/<org>--<name>/<revision>/`` and every download is
appended to ``models/manifest.jsonl`` (repo, revision, commit sha, path), which
the extraction job array reads.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess

MODELS_DIR = "models"
DATASETS_DIR = "datasets"
IGNORE = ["*.pth", "*.gguf", "original/*", "*.msgpack", "*.h5"]
# Qwen 3.5 is multimodal, and vLLM will not start one without its processor
# configs even for text-only use. allenai/tmax-4b ships none; its RL start point
# hamishivi/Qwen3.5-4B does, and RL left the vision side untouched.
PROCESSOR_FILES = ["preprocessor_config.json", "video_preprocessor_config.json"]


def add_processor_files(dest: str, source_dir: str) -> list[str]:
    """Copy the processor configs ``dest`` lacks from ``source_dir``; return their names."""
    copied = []
    for name in PROCESSOR_FILES:
        src, dst = os.path.join(source_dir, name), os.path.join(dest, name)
        if os.path.isfile(src) and not os.path.isfile(dst):
            shutil.copyfile(src, dst)
            copied.append(name)
    return copied


def step_of(branch: str) -> int | None:
    nums = re.findall(r"\d+", branch)
    return int(nums[-1]) if nums else None


def list_refs(repo: str) -> list[dict]:
    from huggingface_hub import list_repo_refs

    refs = list_repo_refs(repo)
    return [{"branch": b.name, "sha": b.target_commit, "step": step_of(b.name)} for b in refs.branches]


def local_dir(repo: str, revision: str) -> str:
    return os.path.join(MODELS_DIR, repo.replace("/", "--"), revision.replace("/", "--"))


def read_manifest(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def download_model(repo: str, revision: str, manifest: str, processor_from: str | None = None) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().model_info(repo, revision=revision).sha
    dest = local_dir(repo, revision)
    for entry in read_manifest(manifest):
        if entry["repo"] == repo and entry["revision"] == revision and entry["sha"] == sha and os.path.isdir(dest):
            print(f"{repo}@{revision} already at {dest} ({sha[:10]})")
            if processor_from:
                add_processor_files(dest, processor_from)
            return entry
    print(f"downloading {repo}@{revision} ({sha[:10]}) -> {dest}", flush=True)
    snapshot_download(repo, revision=sha, local_dir=dest, ignore_patterns=IGNORE)
    if processor_from:
        copied = add_processor_files(dest, processor_from)
        if copied:
            print(f"  added {', '.join(copied)} from {processor_from}")
    entry = {
        "repo": repo, "revision": revision, "sha": sha, "step": step_of(revision) if revision != "main" else None,
        "path": os.path.abspath(dest), "downloaded_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(manifest, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def download_dataset(repo: str) -> str:
    from huggingface_hub import snapshot_download

    dest = os.path.join(DATASETS_DIR, repo.split("/")[-1])
    print(f"downloading dataset {repo} -> {dest}", flush=True)
    snapshot_download(repo, repo_type="dataset", local_dir=dest)
    tarball = os.path.join(dest, "task-data.tar.gz")
    extracted = os.path.join(dest, "task-data")
    marker = os.path.join(extracted, ".extraction_complete")
    if os.path.isfile(tarball) and not os.path.isfile(marker):
        os.makedirs(extracted, exist_ok=True)
        print(f"extracting {tarball}", flush=True)
        subprocess.run(["tar", "-xzf", tarball, "-C", extracted], check=True)
        open(marker, "w").close()
    return dest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refs", help="list a model repo's branches")
    r.add_argument("repo")
    m = sub.add_parser("model", help="download one or more revisions of a model")
    m.add_argument("repo")
    m.add_argument("--revisions", nargs="*", default=None, help="default: main")
    m.add_argument("--every", type=int, default=None, help="also every branch whose step is a multiple of N")
    m.add_argument("--manifest", default=os.path.join(MODELS_DIR, "manifest.jsonl"))
    m.add_argument("--processor-from", default=None,
                   help="model dir to copy missing processor configs from (Qwen 3.5 needs them in vLLM)")
    d = sub.add_parser("dataset", help="download a dataset repo and unpack task-data.tar.gz")
    d.add_argument("repo")
    args = p.parse_args(argv)

    if args.cmd == "refs":
        for ref in sorted(list_refs(args.repo), key=lambda x: (x["step"] is None, x["step"] or 0, x["branch"])):
            print(f"{ref['branch']:40s} step={ref['step']}  {ref['sha'][:10]}")
        return
    if args.cmd == "dataset":
        download_dataset(args.repo)
        return

    os.makedirs(MODELS_DIR, exist_ok=True)
    revisions = list(args.revisions) if args.revisions else ["main"]
    if args.every:
        branches = list_refs(args.repo)
        picked = [b["branch"] for b in branches if b["branch"] != "main" and b["step"] and b["step"] % args.every == 0]
        print(f"--every {args.every}: {picked or 'no matching branches; run `refs` to see the names'}")
        revisions += [b for b in sorted(picked, key=step_of) if b not in revisions]
    for rev in revisions:
        download_model(args.repo, rev, args.manifest, args.processor_from)


if __name__ == "__main__":
    main()
