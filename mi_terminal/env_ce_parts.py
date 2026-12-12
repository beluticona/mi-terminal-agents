"""Where ECHO's environment cross-entropy gain sits, part by part.

``mi_terminal.env_ce run`` writes ``spans.jsonl`` per checkpoint: for every
tool message of the shared held-out rollouts, the summed cross-entropy and the
tokens of each part (``output`` / ``no_output`` / ``exit_wrap`` / ``exit_value`` /
``feedback``, see ``env_ce.env_parts``). This reads those files for every run and
writes

* ``envce_parts.csv``    — per run and part (and per exit-code class for the
                           decision-relevant parts): tokens, CE per token, the
                           part's share of all env nats, and its share of the
                           drop in summed nats from the base model;
* ``envce_bins.csv``     — ``output`` spans binned by the base model's CE per token
                           (quintiles): does a run's gain sit in content the base
                           already found predictable or in hard content?
* ``envce_copy.csv``     — with ``--rollouts``: ``output`` spans binned by how much
                           of the output already appears earlier in the episode
                           (share of its word trigrams found in the preceding
                           messages): copied text versus genuinely new text;
* ``envce_arm_diff.csv`` — ECHO - GRPO per part at matched steps, with a paired
                           bootstrap over tasks;
* ``envce_parts.png``    — CE per part vs step for both arms and the base.

    python -m mi_terminal.env_ce_parts \\
        --runs results/data/envce_parts/*@* \\
        --base Qwen3.5-2B --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re

import numpy as np

PARTS = ("output", "no_output", "exit_wrap", "exit_value", "feedback")
COPY_BINS = ((0.0, 0.25), (0.25, 0.75), (0.75, 1.01))
_EXIT = re.compile(r"\n\n\(exit_code=(-?\d+)\)\s*$")


def trigrams(text: str) -> set[tuple[str, ...]]:
    w = text.split()
    return {tuple(w[i : i + 3]) for i in range(len(w) - 2)}


def copy_fractions(rollouts: str) -> dict[tuple[str, int], float]:
    """{(episode_id, msg_index): share of the output's word trigrams seen earlier in the episode}"""
    out = {}
    with open(rollouts) as f:
        for line in f:
            ep = json.loads(line)
            seen: set = set()
            for i, m in enumerate(ep["messages"]):
                text = m.get("content") or ""
                for tc in m.get("tool_calls") or []:
                    args = tc["function"].get("arguments")
                    text += "\n" + (args if isinstance(args, str) else json.dumps(args))
                if m["role"] == "tool":
                    e = _EXIT.search(text)
                    body = text[: e.start()] if e else text
                    g = trigrams(body)
                    if g:
                        out[(ep["episode_id"], i)] = len(g & seen) / len(g)
                seen |= trigrams(text)
    return out


def load_env_spans(run_dir: str) -> list[dict]:
    out = []
    with open(os.path.join(run_dir, "spans.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] == "env":
                out.append(r)
    return out


def groups(span: dict):
    """(group name, [ce sum, tokens]) pairs a span contributes to."""
    parts = span.get("parts") or {}
    ok = "exit0" if span.get("exit_code") == 0 else ("exit_nonzero" if span.get("exit_code") is not None else "none")
    yield "env", [span["ce_sum"], span["tokens"]]
    for p, v in parts.items():
        yield p, v
        if p in ("output", "exit_value", "exit_wrap"):
            yield f"{p}:{ok}", v


def run_label(run_dir: str) -> tuple[str, int | None]:
    name = os.path.basename(run_dir.rstrip("/"))
    m = re.search(r"fixed-(\w+)@step_(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else (name.split("@")[0], None)


def summarise(spans: list[dict]) -> dict[str, list[float]]:
    acc: dict[str, list[float]] = {}
    for s in spans:
        for g, (ce, n) in groups(s):
            a = acc.setdefault(g, [0.0, 0])
            a[0] += ce
            a[1] += n
    return acc


def task_matrix(spans: list[dict], tasks: list[str], names: list[str]) -> np.ndarray:
    """``[task, group, (ce sum, tokens)]``"""
    idx = {t: i for i, t in enumerate(tasks)}
    gi = {g: j for j, g in enumerate(names)}
    a = np.zeros((len(tasks), len(names), 2))
    for s in spans:
        for g, (ce, n) in groups(s):
            if g in gi:
                a[idx[s["task_id"]], gi[g]] += (ce, n)
    return a


def plot(rows: list[dict], out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [("output", "command output"), ("exit_value", "exit-code value"), ("exit_wrap", "exit-code wrapper"),
             ("no_output", "'(no output)' placeholder"), ("feedback", "harness feedback"),
             ("output:exit_nonzero", "output of failed commands")]
    colors = {"grpo": "#3a6ea5", "echo": "#d1603d"}
    fig, axes = plt.subplots(1, len(shown), figsize=(3.1 * len(shown), 3.4), sharey=False)
    for ax, (g, title) in zip(axes, shown):
        sel = [r for r in rows if r["group"] == g]
        base = [r for r in sel if r["arm"] not in colors]
        for arm, c in colors.items():
            pts = sorted((r["step"], r["ce_per_token"]) for r in sel if r["arm"] == arm)
            if base:
                pts = [(0, base[0]["ce_per_token"])] + pts
            if pts:
                ax.plot(*zip(*pts), marker="o", ms=3, color=c, label=arm.upper())
        n = sel[0]["tokens"] if sel else 0
        ax.set_title(f"{title}\n({n:,} tokens)", fontsize=9)
        ax.set_xlabel("training step (0 = base)", fontsize=8)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cross-entropy per token (nats)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Environment-token CE on held-out Endless episodes, by part", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="env_ce run directories (with spans.jsonl)")
    p.add_argument("--base", required=True, help="substring naming the base run")
    p.add_argument("--out", required=True)
    p.add_argument("--rollouts", default=None, help="the rollouts.jsonl the runs scored, for envce_copy.csv")
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    runs = [r for r in args.runs if os.path.exists(os.path.join(r, "spans.jsonl"))]
    spans = {r: load_env_spans(r) for r in runs}
    base = next(r for r in runs if args.base in r)
    sums = {r: summarise(s) for r, s in spans.items()}
    b = sums[base]
    total_drop = {r: b["env"][0] - sums[r]["env"][0] for r in runs}

    # 1. per run and part
    rows = []
    for r in runs:
        arm, step = run_label(r)
        for g in sorted(sums[r], key=lambda g: (g != "env", g)):
            ce, n = sums[r][g]
            drop = b[g][0] - ce
            rows.append({"arm": arm, "step": step, "group": g, "tokens": int(n),
                         "token_share": round(n / sums[r]["env"][1], 4),
                         "ce_per_token": round(ce / n, 4) if n else "",
                         "base_ce_per_token": round(b[g][0] / b[g][1], 4) if b[g][1] else "",
                         "nats_share": round(ce / sums[r]["env"][0], 4),
                         "drop_nats": round(drop, 1),
                         "drop_share": round(drop / total_drop[r], 4) if r != base and total_drop[r] else ""})
    rows.sort(key=lambda x: (x["arm"], x["step"] or 0, x["group"]))
    with open(os.path.join(args.out, "envce_parts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 2. output spans binned by the base model's CE per token
    key = lambda s: (s["episode_id"], s["msg_index"])
    base_out = {key(s): s["parts"]["output"] for s in spans[base] if "output" in (s.get("parts") or {})}
    pt = {k: v[0] / v[1] for k, v in base_out.items() if v[1] > 0}
    edges = np.quantile(list(pt.values()), np.linspace(0, 1, args.bins + 1))
    which = {k: min(int(np.searchsorted(edges, v, side="right")) - 1, args.bins - 1) for k, v in pt.items()}
    bin_rows = []
    for r in runs:
        arm, step = run_label(r)
        acc = np.zeros((args.bins, 2))
        for s in spans[r]:
            k = key(s)
            if k in which and "output" in (s.get("parts") or {}):
                acc[which[k]] += s["parts"]["output"]
        for i in range(args.bins):
            bin_rows.append({"arm": arm, "step": step, "bin": i, "base_ce_lo": round(float(edges[i]), 3),
                             "base_ce_hi": round(float(edges[i + 1]), 3), "tokens": int(acc[i, 1]),
                             "ce_per_token": round(float(acc[i, 0] / acc[i, 1]), 4) if acc[i, 1] else ""})
    with open(os.path.join(args.out, "envce_bins.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bin_rows[0]))
        w.writeheader()
        w.writerows(bin_rows)

    # 2b. output spans binned by how much of them is copied from earlier context
    if args.rollouts:
        frac = copy_fractions(args.rollouts)
        copy_rows = []
        for r in runs:
            arm, step = run_label(r)
            acc = np.zeros((len(COPY_BINS), 2))
            for s in spans[r]:
                f = frac.get(key(s))
                if f is None or "output" not in (s.get("parts") or {}):
                    continue
                acc[next(i for i, (lo, hi) in enumerate(COPY_BINS) if lo <= f < hi)] += s["parts"]["output"]
            for i, (lo, hi) in enumerate(COPY_BINS):
                copy_rows.append({"arm": arm, "step": step, "copied_lo": lo, "copied_hi": min(hi, 1.0),
                                  "tokens": int(acc[i, 1]),
                                  "ce_per_token": round(float(acc[i, 0] / acc[i, 1]), 4) if acc[i, 1] else ""})
        with open(os.path.join(args.out, "envce_copy.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(copy_rows[0]))
            w.writeheader()
            w.writerows(copy_rows)

    # 3. ECHO - GRPO at matched steps, paired task bootstrap of CE per token
    names = ["env", *PARTS, "output:exit0", "output:exit_nonzero", "exit_value:exit0", "exit_value:exit_nonzero"]
    tasks = sorted({s["task_id"] for s in spans[base]})
    by = {run_label(r): r for r in runs}
    rng = np.random.default_rng(args.seed)
    diff_rows = []
    for step in sorted({s for a, s in by if a == "grpo" and ("echo", s) in by}):
        g = task_matrix(spans[by[("grpo", step)]], tasks, names)
        e = task_matrix(spans[by[("echo", step)]], tasks, names)
        draws = []
        for _ in range(args.boot):
            i = rng.integers(0, len(tasks), len(tasks))
            gs, es = g[i].sum(0), e[i].sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                draws.append(es[:, 0] / es[:, 1] - gs[:, 0] / gs[:, 1])
        draws = np.array(draws)
        gs, es = g.sum(0), e.sum(0)
        for j, n in enumerate(names):
            if not gs[j, 1]:
                continue
            diff_rows.append({"step": step, "group": n, "tokens": int(gs[j, 1]),
                              "grpo": round(gs[j, 0] / gs[j, 1], 4), "echo": round(es[j, 0] / es[j, 1], 4),
                              "diff": round(es[j, 0] / es[j, 1] - gs[j, 0] / gs[j, 1], 4),
                              "ci_lo": round(float(np.nanpercentile(draws[:, j], 2.5)), 4),
                              "ci_hi": round(float(np.nanpercentile(draws[:, j], 97.5)), 4)})
    with open(os.path.join(args.out, "envce_arm_diff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0]))
        w.writeheader()
        w.writerows(diff_rows)

    plot(rows, os.path.join(args.out, "envce_parts.png"))
    for x in rows:
        if x["group"] in ("env", *PARTS, "exit_value:exit0", "exit_value:exit_nonzero", "output:exit_nonzero"):
            print(x)


if __name__ == "__main__":
    main()
