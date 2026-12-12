"""Is ECHO's extra exploration useful? What is it made of?

Reads the same validation dumps as ``behaviour.py`` (60 tasks x 4 attempts per
checkpoint) and asks four things, arm by arm and step by step:

1. Coverage: does exploring buy more tasks solved at least once (pass@4), even if
   fewer attempts succeed (pass@1)? Over steps 100-150 pooled, which tasks does only
   one arm ever solve?
2. Composition: what the extra commands are. Each command is put in one class:
   inspect (read-only look), probe (is a tool there / how is it used), write (changes
   files), run (executes a program or test), other. And where in the episode they
   fall: before the first write (orienting), between writes, after the last write
   (checking).
   Also how alike the attempts at one task are (a converged policy repeats itself).
3. Payoff within a task: on tasks an arm solves on some attempts but not others, do
   the successful attempts use more or fewer commands and tools?
4. Efficiency on tasks both arms solve: how many commands each needs.

    python3 mi_terminal/exploration.py [--data results/data]

Writes ``exploration_by_step.csv``, ``exploration_late.json`` and
``exploration.png`` next to ``data/``.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import itertools
import json
import os
import re

import numpy as np

from mi_terminal.behaviour import INSPECT, first_word, norm_cmd, parse_episode

PROBE = {"which", "type", "command", "man", "apropos", "whereis", "apt", "apt-get", "dpkg", "pip", "pip3",
         "help", "info", "locate", "compgen"}
WRITE = {"mkdir", "rm", "rmdir", "mv", "cp", "touch", "chmod", "chown", "ln", "tee", "sed", "awk", "truncate",
         "tar", "gzip", "gunzip", "zip", "unzip", "patch", "git", "sort", "uniq", "cut", "tr", "paste", "join",
         "split", "printf", "echo", "cat", "install", "crontab", "useradd", "openssl", "sqlite3", "jq", "csvcut"}
RUN = {"python", "python3", "bash", "sh", "make", "pytest", "node", "perl", "ruby", "go", "gcc", "cc", "javac",
       "java", "cargo", "npm", "./run.sh"}
_REDIRECT = re.compile(r"(?<![0-9&<>])>{1,2}\s*(?!&|/dev/null)\S")
LATE = range(100, 151)
CLASSES = ("inspect", "probe", "write", "run", "other")
PHASES = ("orient", "between", "check")


def classify(cmd: str) -> str:
    w = first_word(cmd)
    writes = bool(_REDIRECT.search(cmd)) or " -i" in f" {cmd}" and w in ("sed", "perl") or "<<" in cmd
    if "--help" in cmd or " -h" == cmd[-3:] or w in PROBE or "command -v" in cmd:
        return "probe"
    if writes or (w in WRITE and w not in INSPECT and w not in ("echo", "cat", "printf", "sort", "uniq", "cut",
                                                                "tr", "awk", "jq", "sqlite3", "openssl")):
        return "write"
    if w in RUN or w.endswith(".py") or w.endswith(".sh") or cmd.startswith("./"):
        return "run"
    if w in INSPECT or w in ("echo", "cat", "printf", "sort", "uniq", "cut", "tr", "awk", "jq", "sqlite3", "less",
                             "more", "readlink", "realpath", "id", "whoami", "env", "printenv", "date", "ps",
                             "df", "uname", "lsof", "netstat", "ss", "getent", "nl", "column", "basename",
                             "dirname", "test", "["):
        return "inspect"
    return "other"


def episode(d: dict) -> dict:
    steps = parse_episode(d["output_response"])
    execs = [s for s in steps if s["kind"] == "exec"]
    cmds = [norm_cmd(s["command"] or "") for s in execs]
    cls = [classify(c) for c in cmds]
    w_idx = [i for i, c in enumerate(cls) if c == "write"]
    phase = []
    for i in range(len(cmds)):
        if not w_idx or i < w_idx[0]:
            phase.append("orient")
        elif i > w_idx[-1]:
            phase.append("check")
        else:
            phase.append("between")
    return {
        "task": hashlib.sha1(d["input_prompt"].encode()).hexdigest()[:12],
        "success": float(d["score"] > 0),
        "commands": len(cmds),
        "tools": len({first_word(c) for c in cmds}),
        "not_found": sum(s["exit"] == 127 for s in execs),
        "fail": sum(s["exit"] != 0 for s in execs),
        "cls": collections.Counter(cls),
        "phase": collections.Counter(phase),
        "stop": d["stop_reason"],
        "cmdset": frozenset(cmds),
        "first": cmds[0] if cmds else "",
    }


def load(data: str, arm: str) -> dict[int, list[dict]]:
    out = {}
    root = os.path.join(data, arm)
    for name in os.listdir(root):
        m = re.match(r"global_step_(\d+)_evals$", name)
        path = os.path.join(root, name, "endless_val.jsonl")
        if m and os.path.exists(path):
            with open(path) as f:
                out[int(m.group(1))] = [episode(json.loads(line)) for line in f]
    return out


def by_task(eps: list[dict]) -> dict[str, list[dict]]:
    t = collections.defaultdict(list)
    for e in eps:
        t[e["task"]].append(e)
    return t


def step_row(arm: str, step: int, eps: list[dict]) -> dict:
    t = by_task(eps)
    n = len(eps)
    row = {"arm": arm, "step": step, "episodes": n,
           "pass1": np.mean([e["success"] for e in eps]),
           "pass4": np.mean([max(e["success"] for e in v) for v in t.values()]),
           "all4": np.mean([min(e["success"] for e in v) for v in t.values()]),
           "commands": np.mean([e["commands"] for e in eps]),
           "tools": np.mean([e["tools"] for e in eps]),
           "not_found": np.mean([e["not_found"] for e in eps])}
    # how alike the 4 attempts at one task are: command-set overlap (Jaccard), distinct first commands
    pairs = [len(a["cmdset"] & b["cmdset"]) / len(a["cmdset"] | b["cmdset"])
             for v in t.values() for a, b in itertools.combinations(v, 2) if a["cmdset"] | b["cmdset"]]
    row["attempt_overlap"] = float(np.mean(pairs)) if pairs else float("nan")
    row["distinct_first"] = np.mean([len({e["first"] for e in v}) for v in t.values()])
    for c in CLASSES:
        row[f"cls_{c}"] = np.mean([e["cls"][c] for e in eps])
    for p in PHASES:
        row[f"phase_{p}"] = np.mean([e["phase"][p] for e in eps])
    return row


def within_task(eps: list[dict]) -> dict:
    """Tasks with both outcomes: success-minus-failure difference in commands and tools, averaged over tasks."""
    diffs = collections.defaultdict(list)
    for v in by_task(eps).values():
        ok = [e for e in v if e["success"]]
        bad = [e for e in v if not e["success"]]
        if ok and bad:
            for k in ("commands", "tools", "not_found"):
                diffs[k].append(np.mean([e[k] for e in ok]) - np.mean([e[k] for e in bad]))
            for c in CLASSES:
                diffs[f"cls_{c}"].append(np.mean([e["cls"][c] for e in ok]) - np.mean([e["cls"][c] for e in bad]))
    return {"tasks": len(diffs["commands"]), **{k: round(float(np.mean(v)), 3) for k, v in diffs.items()}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/data")
    args = ap.parse_args(argv)
    out_dir = os.path.dirname(os.path.abspath(args.data))
    runs = {arm: load(args.data, arm) for arm in ("grpo", "echo")}

    rows = [step_row(arm, s, runs[arm][s]) for arm in runs for s in sorted(runs[arm])]
    with open(os.path.join(out_dir, "exploration_by_step.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

    late = {arm: [e for s, eps in runs[arm].items() if s in LATE for e in eps] for arm in runs}
    solved = {arm: {t for t, v in by_task(late[arm]).items() if any(e["success"] for e in v)} for arm in runs}
    rate = {arm: {t: np.mean([e["success"] for e in v]) for t, v in by_task(late[arm]).items()} for arm in runs}
    both = solved["grpo"] & solved["echo"]
    summary = {
        "late_steps": "100-150 pooled (6 evals x 4 attempts = 24 per task)",
        "tasks": len(rate["grpo"]),
        "solved_ever": {a: len(solved[a]) for a in runs},
        "solved_only_by": {a: sorted(solved[a] - solved[b]) for a, b in (("grpo", "echo"), ("echo", "grpo"))},
        "late_means": {a: step_row(a, -1, late[a]) for a in runs},
        "within_task_success_minus_failure": {a: within_task(late[a]) for a in runs},
        "co_solved_successes": {a: {"commands": round(float(np.mean([e["commands"] for e in late[a]
                                                                      if e["task"] in both and e["success"]])), 2),
                                    "tools": round(float(np.mean([e["tools"] for e in late[a]
                                                                  if e["task"] in both and e["success"]])), 2)}
                                for a in runs},
        "tasks_where_echo_rate_higher": int(sum(rate["echo"][t] > rate["grpo"][t] for t in rate["grpo"])),
        "tasks_where_grpo_rate_higher": int(sum(rate["grpo"][t] > rate["echo"][t] for t in rate["grpo"])),
    }
    for a in runs:
        summary["late_means"][a] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                    for k, v in summary["late_means"][a].items() if k not in ("arm", "step")}
    with open(os.path.join(out_dir, "exploration_late.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "solved_only_by"}, indent=1))
    print("solved only by:", {a: len(v) for a, v in summary["solved_only_by"].items()})


if __name__ == "__main__":
    main()
