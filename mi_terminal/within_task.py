"""Is the outcome probe more than a task-difficulty detector?

A pooled AUROC mixes two things: ranking commands *within* a task (this command
will fail, that one will not) and ranking *tasks* by how often their commands
fail. A probe that only recognised hard tasks could still score high pooled
(arXiv 2610.05572 finds exactly that for several published probes). Here, for
each run and layer, the probe of ``probe.py`` (same balanced rows, same
task-grouped folds, StandardScaler + L2 logistic regression, same ``C``, no PCA)
gives out-of-fold scores, and from them:

* ``pooled_auc`` — AUROC over all rows (what ``probe.py`` reports, up to the
  fold averaging: here it is computed once over the pooled out-of-fold scores);
* ``task_auc`` — within-task pairwise AUC: over every (failed, succeeded) pair of
  commands from the *same task*, the fraction where the failed one scores higher
  (ties 1/2), summed over tasks, i.e. weighted by pair count. 0.5 = no
  within-task information. CI: bootstrap over tasks;
* ``episode_auc`` — the same over pairs from the same episode;
* ``difficulty_auc`` — a baseline that knows only the task: each row is scored by
  the failure rate of the *other* rows of its task (leave-one-out over all usable
  rows, not just the balanced ones). Folds hold whole tasks out, so a
  "training-fold rate" does not exist for a test task; leave-one-out is the
  closest equivalent and, if anything, flatters the baseline less than an
  in-sample rate would. Its within-task AUC is not reported: leave-one-out makes
  it anti-correlated with the row's own label by construction.

Also ``echo - grpo`` differences of ``task_auc`` at matched steps, with paired
bootstrap CIs (the same task resamples for both runs).

    python -m mi_terminal.within_task --acts runs/r500-main/acts/{Qwen3.5-2B@main,fixed-*} \\
        --out runs/r500-main/within_task --layers 7,10,11,15,18,24
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re

import numpy as np

from mi_terminal.probe import LABELS, load_run, make_folds, run_name, select_rows


def oof_scores(X: np.ndarray, y: np.ndarray, folds, C: float) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    s = np.full(len(y), np.nan)
    for train, test in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[train], y[train])
        s[test] = clf.decision_function(X[test])
    return s


def one(name: str, path: str, idx: np.ndarray, layer: int, y, folds, C: float):
    acts = np.load(os.path.join(path, "acts.npy"), mmap_mode="r")
    order = np.argsort(idx)  # memmap reads are fastest in file order
    X = np.empty((len(idx), acts.shape[2]), dtype=np.float32)
    X[order] = acts[idx[order], layer]
    return name, layer, oof_scores(X, y, folds, C)


def group_pair_stats(score: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Per group: (concordant pairs incl. half ties, number of (pos, neg) pairs)."""
    conc, npairs = {}, {}
    for g in np.unique(groups):
        m = groups == g
        sp, sn = score[m & (y == 1)], score[m & (y == 0)]
        if len(sp) == 0 or len(sn) == 0:
            continue
        d = sp[:, None] - sn[None, :]
        conc[g] = float((d > 0).sum() + 0.5 * (d == 0).sum())
        npairs[g] = float(d.size)
    return conc, npairs


def pooled_auc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label", choices=sorted(LABELS), default="exit_nonzero")
    p.add_argument("--layers", default="7,10,11,15,18,24")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=0.1)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    from joblib import Parallel, delayed

    runs = [(path, *load_run(path)) for path in args.acts]
    keys = [{(r["episode_id"], r["step"]): i for i, r in enumerate(index)} for _, _, index, _ in runs]
    shared = set(keys[0]).intersection(*keys[1:]) if len(keys) > 1 else set(keys[0])
    ordered = sorted(shared, key=lambda k: keys[0][k])
    ref = [runs[0][2][keys[0][k]] for k in ordered]
    sel, y = select_rows(ref, args.label, False, None, args.seed)
    rows = [ref[i] for i in sel]
    sel_keys = [ordered[i] for i in sel]
    tasks = np.array([r["task_id"] for r in rows])
    episodes = np.array([r["episode_id"] for r in rows])
    folds = make_folds(list(tasks), args.folds, args.seed)
    layers = [int(x) for x in args.layers.split(",")]
    os.makedirs(args.out, exist_ok=True)

    # Task-only baseline: leave-one-out failure rate of the row's task over all usable rows.
    fn = LABELS[args.label]
    usable = [r for r in ref if not r.get("infra_error")]
    tot, fail = collections.Counter(), collections.Counter()
    for r in usable:
        tot[r["task_id"]] += 1
        fail[r["task_id"]] += fn(r)
    prior = float(np.mean([fn(r) for r in usable]))
    diff = np.array([(fail[t] - yy) / (tot[t] - 1) if tot[t] > 1 else prior for t, yy in zip(tasks, y)])
    difficulty_auc = pooled_auc(diff, y)

    uniq_tasks = np.unique(tasks)
    rng = np.random.default_rng(args.seed + 7)
    boots = [rng.choice(len(uniq_tasks), len(uniq_tasks), replace=True) for _ in range(args.boot)]
    # Cluster bootstrap of pooled AUCs (probe and difficulty): row indices per task.
    rows_of = {t: np.flatnonzero(tasks == t) for t in uniq_tasks}

    def boot_pooled(score):
        out = []
        for b in boots[:200]:
            ix = np.concatenate([rows_of[uniq_tasks[j]] for j in b])
            if len(set(y[ix])) == 2:
                out.append(pooled_auc(score[ix], y[ix]))
        return np.percentile(out, [2.5, 97.5])

    n_mixed = sum(1 for t in uniq_tasks if len(set(y[tasks == t])) == 2)
    n_mixed_ep = sum(1 for e in np.unique(episodes) if len(set(y[episodes == e])) == 2)
    d_lo, d_hi = boot_pooled(diff)
    info = {"n": int(len(y)), "positives": int(y.sum()), "tasks": int(len(uniq_tasks)),
            "tasks_with_both_classes": n_mixed, "episodes": int(len(np.unique(episodes))),
            "episodes_with_both_classes": n_mixed_ep,
            "difficulty_auc": difficulty_auc, "difficulty_auc_ci": [float(d_lo), float(d_hi)]}
    print(json.dumps(info), flush=True)

    def task_auc_boot(conc, npairs):
        """Point estimate and per-bootstrap values (aligned with `boots`)."""
        c = np.array([conc.get(t, 0.0) for t in uniq_tasks])
        n = np.array([npairs.get(t, 0.0) for t in uniq_tasks])
        point = c.sum() / n.sum()
        bs = np.array([c[b].sum() / n[b].sum() if n[b].sum() else np.nan for b in boots])
        return float(point), bs

    row_idx = [np.array([keys[r_i][k] for k in sel_keys]) for r_i in range(len(runs))]
    jobs = [(run_name(m, pth), pth, row_idx[r_i], layer)
            for r_i, (pth, m, _, _) in enumerate(runs) for layer in layers]
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(one)(name, pth, idx, layer, y, folds, args.C) for name, pth, idx, layer in jobs)

    out, task_boot = [], {}
    scores = {}
    for name, layer, s in results:
        scores[f"{name}|L{layer}"] = s
        pa = pooled_auc(s, y)
        p_lo, p_hi = boot_pooled(s)
        tc, tn = group_pair_stats(s, y, tasks)
        ta, tbs = task_auc_boot(tc, tn)
        task_boot[(name, layer)] = tbs
        ec, en = group_pair_stats(s, y, episodes)
        ea = sum(ec.values()) / sum(en.values())
        row = {"run": name, "layer": layer, "pooled_auc": pa, "pooled_lo": float(p_lo), "pooled_hi": float(p_hi),
               "task_auc": ta, "task_lo": float(np.nanpercentile(tbs, 2.5)),
               "task_hi": float(np.nanpercentile(tbs, 97.5)), "task_pairs": int(sum(tn.values())),
               "episode_auc": float(ea), "episode_pairs": int(sum(en.values())),
               "difficulty_auc": difficulty_auc}
        out.append(row)
        print(f"{name:24s} L{layer:2d} pooled {pa:.3f} [{p_lo:.3f},{p_hi:.3f}]  within-task {ta:.3f} "
              f"[{row['task_lo']:.3f},{row['task_hi']:.3f}]  within-episode {ea:.3f}", flush=True)

    with open(os.path.join(args.out, "within_task.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # Paired ECHO - GRPO (and each arm - base) differences in within-task AUC.
    deltas = []
    names = {r["run"] for r in out}
    base = next((n for n in names if "@main" in n), None)
    for n in sorted(names):
        m = re.match(r"(.*)echo(.*)", n)
        if not m:
            continue
        g = f"{m.group(1)}grpo{m.group(2)}"
        for layer in layers:
            pairs = [("echo-grpo", n, g)] if g in names else []
            if base:
                pairs += [("echo-base", n, base)] + ([("grpo-base", g, base)] if g in names else [])
            for kind, a, b in pairs:
                if (a, layer) not in task_boot or (b, layer) not in task_boot:
                    continue
                pa = next(r["task_auc"] for r in out if r["run"] == a and r["layer"] == layer)
                pb = next(r["task_auc"] for r in out if r["run"] == b and r["layer"] == layer)
                bs = task_boot[(a, layer)] - task_boot[(b, layer)]
                deltas.append({"kind": kind, "a": a, "b": b, "layer": layer, "delta": pa - pb,
                               "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5))})
    if deltas:
        with open(os.path.join(args.out, "deltas.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(deltas[0]))
            w.writeheader()
            w.writerows(deltas)
    np.savez_compressed(os.path.join(args.out, "oof_scores.npz"), y=y, tasks=tasks, episodes=episodes,
                        difficulty=diff, **{k.replace("@", "_at_"): v for k, v in scores.items()})
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), **info, "runs": sorted(names)}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
