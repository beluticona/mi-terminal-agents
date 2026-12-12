"""How the two Endless arms act on their own validation rollouts, step by step.

SkyRL dumps every evaluation as ``global_step_<N>_evals/endless_val.jsonl``: one
line per sample (60 tasks x 4) with the prompt, the whole multi-turn response
(assistant turns and ``<tool_response>`` messages in the chat template), the
score and the stop reason. The harness writes each executed command as

    Command '<cmd>' executed successfully. Output: <output>\\n\\n(exit_code=N)

("executed successfully" is printed whatever the exit code, so the outcome is
the ``exit_code``), ``... skipped due to parse error ...`` for a malformed call and
``No <tool_call> found in response.`` for a turn without one. A ``done`` call
ends the episode.

Per episode this records turns, characters, commands, failed commands
(exit != 0), what follows a failure (same command again / a different one / a
success next), repeats (consecutive and anywhere earlier in the episode),
command diversity and how the episode ended. Rates are pooled over episodes
(sum of numerators / sum of denominators) and bootstrapped over the 60 tasks,
paired between arms, for ECHO - GRPO at single steps and pooled over late steps.

Token counts are not in the dump; ``avg_num_tokens`` comes from
``aggregated_results.jsonl``, characters stand in per episode.

    python -m mi_terminal.behaviour \\
        --run grpo=results/data/grpo \\
        --run echo=results/data/echo \\
        --out results
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re

import numpy as np

_RESP = re.compile(r"<tool_response>\n(.*?)</tool_response>", re.S)
_CALL = re.compile(r"<function=(\w+)>(.*?)</function>", re.S)
_CMD_PARAM = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)
_CMD_RESP = re.compile(r"^Command '(.*)' executed successfully\. Output:", re.S)
_EXIT = re.compile(r"\(exit_code=(-?\d+)\)\s*$")
_WARN = re.compile(r"^WARNINGS:\n(?:- .*\n)+\n")
INSPECT = {"ls", "cat", "od", "hexdump", "xxd", "file", "stat", "wc", "head", "tail", "find", "grep",
           "diff", "cmp", "md5sum", "sha256sum", "tree", "du", "less", "pwd", "which", "type"}
STOPS = ("done", "max_turns", "max_context_tokens", "max_total_tokens")

# Per-episode quantities, each a (numerator, denominator) so that rates pool
# correctly over episodes and over bootstrap resamples of tasks.
METRICS = (
    "success", "turns", "chars", "commands", "fail_rate", "format_err_rate",
    "success_if_fail", "success_if_nofail", "fail_then_same", "fail_then_diff",
    "fail_then_ok", "consec_repeat", "dup_rate", "loop_episode",
    "distinct_first_words", "distinct_cmd_frac", "inspect_frac", "not_found_rate", "timeout_rate",
    "fail_repeated_later", "not_found_retried", "called_done",
) + tuple(f"end_{s}" for s in STOPS)


def norm_cmd(cmd: str) -> str:
    return " ".join(cmd.split())


def first_word(cmd: str) -> str:
    for tok in cmd.replace("|", " ").replace(";", " ").split():
        if "=" in tok and not tok.startswith("-"):
            continue  # VAR=value prefix
        if tok in ("sudo", "cd", "&&", "env", "time"):
            continue
        return os.path.basename(tok)
    return ""


def parse_episode(response: str) -> list[dict]:
    """Agent steps in order: ``{kind, command, exit}`` with kind exec/parse_error/no_call/done/none."""
    pieces = _RESP.split(response)
    turns, responses = pieces[0::2], pieces[1::2]
    steps = []
    for i, turn in enumerate(turns):
        calls = _CALL.findall(turn)
        resp = _WARN.sub("", responses[i]) if i < len(responses) else None
        name = calls[0][0] if calls else None
        cmd = None
        if name == "bash":
            m = _CMD_PARAM.search(calls[0][1])
            cmd = m.group(1) if m else None
        if resp is None:
            # last turn: a done call, or the episode was cut before a response
            if not turn.strip(" \n") or turn.strip().endswith("</think>"):
                continue
            steps.append({"kind": "done" if name == "done" else "none", "command": cmd, "exit": None})
            continue
        if resp.startswith("Command '"):
            e = _EXIT.search(resp)
            if e is None:
                steps.append({"kind": "parse_error", "command": cmd, "exit": None})
                continue
            if cmd is None:
                m = _CMD_RESP.match(resp)
                cmd = m.group(1) if m else ""
            steps.append({"kind": "exec", "command": cmd, "exit": int(e.group(1))})
        elif resp.startswith("No <tool_call>"):
            steps.append({"kind": "no_call", "command": None, "exit": None})
        else:
            steps.append({"kind": "other", "command": cmd, "exit": None})
    return steps


def episode_metrics(d: dict) -> dict[str, tuple[float, float]]:
    steps = parse_episode(d["output_response"])
    turns = len(steps)
    execs = [s for s in steps if s["kind"] == "exec"]
    cmds = [norm_cmd(s["command"]) for s in execs]
    fails = [s["exit"] != 0 for s in execs]
    succ = float(d["score"] > 0)
    nfail = sum(fails)
    after = [(cmds[i], cmds[i + 1], fails[i + 1]) for i in range(len(execs) - 1) if fails[i]]
    counts = collections.Counter(cmds)
    words = [first_word(c) for c in cmds]
    exits = [s["exit"] for s in execs]
    fail_idx = [i for i in range(len(execs)) if fails[i]]
    nf_idx = [i for i in fail_idx if exits[i] == 127]
    m = {
        "success": (succ, 1),
        "turns": (turns, 1),
        "chars": (len(d["output_response"]), 1),
        "commands": (len(execs), 1),
        "fail_rate": (nfail, len(execs)),
        "format_err_rate": (sum(s["kind"] in ("parse_error", "no_call", "other") for s in steps), turns),
        "success_if_fail": (succ * (nfail > 0), float(nfail > 0)),
        "success_if_nofail": (succ * (nfail == 0), float(nfail == 0)),
        "fail_then_same": (sum(a == b for a, b, _ in after), len(after)),
        "fail_then_diff": (sum(a != b for a, b, _ in after), len(after)),
        "fail_then_ok": (sum(not f for _, _, f in after), len(after)),
        "consec_repeat": (sum(cmds[i] == cmds[i - 1] for i in range(1, len(cmds))), max(len(cmds) - 1, 0)),
        "dup_rate": (len(cmds) - len(counts), len(cmds)),
        "loop_episode": (float(any(c >= 3 for c in counts.values())), 1),
        "distinct_first_words": (len({first_word(c) for c in cmds}), 1),
        "distinct_cmd_frac": (len(counts), len(cmds)),
        "inspect_frac": (sum(w in INSPECT and ">" not in c for w, c in zip(words, cmds)), len(cmds)),
        "not_found_rate": (len(nf_idx), len(execs)),
        "timeout_rate": (sum(e == 124 for e in exits), len(execs)),
        # a failed command run again later in the episode and failing again
        "fail_repeated_later": (sum(any(cmds[k] == cmds[i] and fails[k] for k in range(i + 1, len(cmds)))
                                    for i in fail_idx), len(fail_idx)),
        # a tool reported missing (exit 127) and invoked again later, failing again
        "not_found_retried": (sum(any(words[k] == words[i] and exits[k] == 127 for k in range(i + 1, len(cmds)))
                                  for i in nf_idx), len(nf_idx)),
        "called_done": (float(any(s["kind"] == "done" for s in steps)), 1),
    }
    for s in STOPS:
        m[f"end_{s}"] = (float(d["stop_reason"] == s), 1)
    return m


def load_step(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            rows.append({"task": hashlib.sha1(d["input_prompt"].encode()).hexdigest()[:12],
                         "metrics": episode_metrics(d),
                         "exits": [s["exit"] for s in parse_episode(d["output_response"]) if s["kind"] == "exec"]})
    return rows


def task_sums(rows: list[dict], tasks: list[str]) -> np.ndarray:
    """``[task, metric, (num, den)]`` sums."""
    idx = {t: i for i, t in enumerate(tasks)}
    a = np.zeros((len(tasks), len(METRICS), 2))
    for r in rows:
        for j, k in enumerate(METRICS):
            a[idx[r["task"]], j] += r["metrics"][k]
    return a


def ratio(a: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return a[..., 0] / a[..., 1]


def bootstrap_diff(a: np.ndarray, b: np.ndarray, boot: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired task bootstrap of ratio(b) - ratio(a): (point, lo, hi) per metric."""
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    point = ratio(b.sum(0)) - ratio(a.sum(0))
    draws = np.empty((boot, a.shape[1]))
    for i in range(boot):
        s = rng.integers(0, n, n)
        draws[i] = ratio(b[s].sum(0)) - ratio(a[s].sum(0))
    return point, np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)


def find_steps(run_dir: str) -> list[int]:
    out = []
    for name in os.listdir(run_dir):
        m = re.fullmatch(r"global_step_(\d+)_evals", name)
        if m and os.path.exists(os.path.join(run_dir, name, "endless_val.jsonl")):
            out.append(int(m.group(1)))
    return sorted(out)


def plot(table: dict, arms: list[str], steps: list[int], out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("success", "val pass@1"), ("fail_rate", "failed commands / commands"),
              ("success_if_fail", "success | episode had a failure"), ("fail_then_ok", "next command succeeds | failure"),
              ("fail_then_same", "same command repeated | failure"), ("dup_rate", "commands repeating an earlier one"),
              ("end_max_turns", "episodes ending at the turn limit"), ("commands", "commands per episode"),
              ("inspect_frac", "read-only inspection commands / commands"), ("not_found_rate", "exit 127 / commands"),
              ("not_found_retried", "missing tool tried again | exit 127"), ("success_if_nofail", "success | no failure")]
    colors = {"grpo": "#3a6ea5", "echo": "#d1603d"}
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5))
    for ax, (k, title) in zip(axes.flat, panels):
        for arm in arms:
            xs = [s for s in steps if (arm, s) in table]
            ax.plot(xs, [table[(arm, s)][k] for s in xs], marker="o", ms=3, label=arm.upper(),
                    color=colors.get(arm))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("training step", fontsize=9)
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.suptitle("Endless validation rollouts (60 tasks x 4), per checkpoint", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="name=dumped_evals dir; first is the reference arm")
    p.add_argument("--out", required=True)
    p.add_argument("--late", default="100,110,120,130,140,150", help="steps pooled for the late comparison")
    p.add_argument("--compare-steps", default="0,20,40,60,100,120,150")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    runs = dict(r.split("=", 1) for r in args.run)
    arms = list(runs)
    data, agg = {}, {}
    for arm, d in runs.items():
        for s in find_steps(d):
            data[(arm, s)] = load_step(os.path.join(d, f"global_step_{s}_evals", "endless_val.jsonl"))
            ap = os.path.join(d, f"global_step_{s}_evals", "aggregated_results.jsonl")
            if os.path.exists(ap):
                with open(ap) as f:
                    agg[(arm, s)] = json.loads(f.readline())
    tasks = sorted({r["task"] for rows in data.values() for r in rows})
    steps = sorted({s for _, s in data})
    sums = {k: task_sums(v, tasks) for k, v in data.items()}

    # 1. per arm and step
    table = {}
    with open(os.path.join(args.out, "behaviour_by_step.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step", "episodes", *METRICS, "avg_num_tokens", "fail_exit_codes"])
        for (arm, s), a in sorted(sums.items(), key=lambda kv: (arms.index(kv[0][0]), kv[0][1])):
            vals = dict(zip(METRICS, ratio(a.sum(0))))
            table[(arm, s)] = vals
            codes = collections.Counter(e for r in data[(arm, s)] for e in r["exits"] if e)
            top = ";".join(f"{c}:{n}" for c, n in codes.most_common(5))
            tok = agg.get((arm, s), {}).get("eval/all/generate/avg_num_tokens", "")
            w.writerow([arm, s, len(data[(arm, s)]), *[round(float(vals[k]), 4) for k in METRICS],
                        round(tok, 1) if tok != "" else "", top])

    # 2. paired bootstrap, second arm minus first, at single steps and pooled late
    ref, other = arms[0], arms[1]
    late = [int(x) for x in args.late.split(",")]
    cmp_rows = []
    groups = [(str(s), [s]) for s in map(int, args.compare_steps.split(",")) if (ref, s) in sums and (other, s) in sums]
    groups.append((f"pooled_{late[0]}-{late[-1]}", [s for s in late if (ref, s) in sums and (other, s) in sums]))
    for label, ss in groups:
        a = sum(sums[(ref, s)] for s in ss)
        b = sum(sums[(other, s)] for s in ss)
        point, lo, hi = bootstrap_diff(a, b, args.boot, args.seed)
        for j, k in enumerate(METRICS):
            cmp_rows.append({"steps": label, "metric": k, ref: round(float(ratio(a.sum(0))[j]), 4),
                             other: round(float(ratio(b.sum(0))[j]), 4), "diff": round(float(point[j]), 4),
                             "ci_lo": round(float(lo[j]), 4), "ci_hi": round(float(hi[j]), 4),
                             "excludes_0": bool(lo[j] > 0 or hi[j] < 0)})
    with open(os.path.join(args.out, "behaviour_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cmp_rows[0]))
        w.writeheader()
        w.writerows(cmp_rows)

    # 3. per task: success at first vs last step per arm
    first, last = steps[0], steps[-1]
    j = METRICS.index("success")
    per_task = {arm: (ratio(sums[(arm, first)])[:, j], ratio(sums[(arm, last)])[:, j]) for arm in arms}
    with open(os.path.join(args.out, "per_task_success.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", *[f"{arm}_{s}" for arm in arms for s in (first, last)]])
        for i, t in enumerate(tasks):
            w.writerow([t, *[round(float(per_task[arm][k][i]), 3) for arm in arms for k in (0, 1)]])
    summary = {}
    for arm in arms:
        a0, a1 = per_task[arm]
        summary[arm] = {"gained": int((a1 > a0).sum()), "lost": int((a1 < a0).sum()), "same": int((a1 == a0).sum()),
                        "solved_any_first": int((a0 > 0).sum()), "solved_any_last": int((a1 > 0).sum()),
                        "solved_all_last": int((a1 == 1).sum())}
    a1g, a1e = per_task[ref][1], per_task[other][1]
    summary["last_step_head_to_head"] = {f"{ref}_better": int((a1g > a1e).sum()),
                                        f"{other}_better": int((a1e > a1g).sum()), "tie": int((a1e == a1g).sum())}
    with open(os.path.join(args.out, "per_task_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot(table, arms, steps, os.path.join(args.out, "behaviour_vs_step.png"))
    print(json.dumps(summary))
    for r in cmp_rows:
        if r["steps"].startswith("pooled") or r["steps"] in (str(last), "60"):
            if r["metric"] in ("success", "fail_rate", "success_if_fail", "fail_then_same", "fail_then_ok",
                               "dup_rate", "loop_episode", "commands", "turns", "end_max_turns", "inspect_frac",
                               "not_found_rate", "not_found_retried", "fail_repeated_later", "success_if_nofail"):
                print(r)


if __name__ == "__main__":
    main()
