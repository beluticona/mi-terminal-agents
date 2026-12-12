"""Why does an agent declare "done" on a task it has not solved? (RQ2, Table 4)

``extract``: late validation episodes (steps 100-150) that called done but scored 0,
one per task per arm, each with the instruction, a condensed transcript (agent text,
commands, outputs cut at 700 chars) and, if any attempt at the task passed, one
passing transcript as a reference. The first 20 tasks per arm are shuffled together
with the arm hidden (``blind_<k>.jsonl``, ``key.json``) and labelled by a reader that
does not see the arm, with fixed categories:

  A_weak_check          wrong/incomplete change; the final checks could not reveal it
  B_ignored_evidence    wrong/incomplete change; output the agent saw showed it
  C_misread_requirement did what it thought was asked; missed a requirement
  D_not_visible         looks correct; failure not identifiable
  E_premature           declared done without doing the core of the task

plus ``check_targets_failure`` (did the last check look at what was wrong?). Labels go
in ``labels_<k>.jsonl`` (id, category, failed_requirement, final_check,
check_targets_failure, confidence, why); ``tally`` unblinds and counts.

    python3 mi_terminal/false_done.py extract --out results/false_done
    python3 mi_terminal/false_done.py tally --out results/false_done

Held-out replication (600 tasks, one attempt each; 40 per arm, readers of 20):

    python3 mi_terminal/false_done.py extract --data results/heldout_eval \
        --pattern '{arm}/endless_heldout.jsonl' --steps 0 --per-arm 40 \
        --out results/heldout_eval/false_done
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
from math import comb

RESP = re.compile(r"<tool_response>\n(.*?)</tool_response>", re.S)
CMD = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)
WARN = re.compile(r"^WARNINGS:\n(?:- .*\n)+\n")


def instruction(prompt: str) -> str:
    m = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt, re.S)
    return m[-1].strip() if m else prompt[-3000:]


def condense(resp: str) -> str:
    out = []
    for i, t in enumerate(RESP.split(resp)):
        if i % 2 == 0:
            said = re.sub(r"<tool_call>.*", "", re.sub(r"<think>.*?</think>", "", t, flags=re.S), flags=re.S).strip()
            if said:
                out.append("AGENT: " + said[:400])
            c = CMD.search(t)
            if c:
                out.append("$ " + c.group(1)[:600])
            elif "function=done" in t:
                out.append("[done]")
        else:
            o = WARN.sub("", t)
            out.append("OUT: " + o[:700] + (" …[cut]" if len(o) > 700 else ""))
    return "\n".join(out)


def extract(data: str, out: str, per_arm: int, pattern: str, steps: list[int], batch: int) -> None:
    eps = collections.defaultdict(list)
    for arm in ("grpo", "echo"):
        for s in steps:
            for line in open(os.path.join(data, pattern.format(arm=arm, step=s))):
                d = json.loads(line)
                d.update(arm=arm, step=s, task=hashlib.sha1(d["input_prompt"].encode()).hexdigest()[:12])
                eps[d["task"]].append(d)
    random.seed(0)
    cases = []
    for arm in ("echo", "grpo"):
        arm_cases = []
        for task, v in eps.items():
            fd = [d for d in v if d["arm"] == arm and d["stop_reason"] == "done" and d["score"] <= 0]
            if not fd:
                continue
            d = random.choice(fd)
            ok = [x for x in v if x["score"] > 0]
            ref = random.choice(ok) if ok else None
            arm_cases.append({"arm": arm, "step": d["step"], "task": task,
                              "instruction": instruction(d["input_prompt"])[:4000],
                              "transcript": condense(d["output_response"]),
                              "reference_success": condense(ref["output_response"]) if ref else None})
        random.shuffle(arm_cases)
        print(f"{arm}: {len(arm_cases)} tasks with a late false done")
        cases += arm_cases[:per_arm]
    random.seed(1)
    random.shuffle(cases)
    os.makedirs(out, exist_ok=True)
    key = {}
    for i, c in enumerate(cases):
        cid = f"C{i:02d}"
        key[cid] = {k: c[k] for k in ("arm", "step", "task")}
        with open(os.path.join(out, f"blind_{i // batch}.jsonl"), "a") as f:
            f.write(json.dumps({"id": cid, **{k: c[k] for k in ("instruction", "transcript", "reference_success")}}) + "\n")
    json.dump(key, open(os.path.join(out, "key.json"), "w"), indent=1)


def fisher(a: int, b: int, c: int, d: int) -> float:
    n, r1, c1 = a + b + c + d, a + b, a + c
    p = lambda x: comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)  # noqa: E731
    return sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= p(a) + 1e-12)


def tally(out: str) -> None:
    key = json.load(open(os.path.join(out, "key.json")))
    labels = [json.loads(line) for f in sorted(glob.glob(os.path.join(out, "labels_*.jsonl"))) for line in open(f)]
    cat = collections.defaultdict(collections.Counter)
    tgt = collections.defaultdict(collections.Counter)
    for x in labels:
        a = key[x["id"]]["arm"]
        cat[a][x["category"]] += 1
        tgt[a][x["check_targets_failure"]] += 1
    for a in ("echo", "grpo"):
        print(a, sum(cat[a].values()), dict(cat[a]), "last check on the failure:", dict(tgt[a]))
    e, g = cat["echo"], cat["grpo"]
    ne, ng = sum(e.values()), sum(g.values())
    for c in sorted(set(e) | set(g)):
        print(f"{c}: echo {e[c]}/{ne} grpo {g[c]}/{ng}  Fisher p {fisher(e[c], ne - e[c], g[c], ng - g[c]):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("extract", "tally"))
    ap.add_argument("--data", default="results/data")
    ap.add_argument("--out", default="results/false_done")
    ap.add_argument("--per-arm", type=int, default=20)
    ap.add_argument("--batch", type=int, default=20, help="cases per blind file (one reader each)")
    ap.add_argument("--pattern", default="{arm}/global_step_{step}_evals/endless_val.jsonl",
                    help="dump path under --data; held-out: '{arm}/endless_heldout.jsonl' with --steps 0")
    ap.add_argument("--steps", default="100,110,120,130,140,150")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args.data, args.out, args.per_arm, args.pattern, [int(x) for x in args.steps.split(",")], args.batch)
    else:
        tally(args.out)


if __name__ == "__main__":
    main()
