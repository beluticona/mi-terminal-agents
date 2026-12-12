"""Do hidden states predict a command's outcome *within* one kind of command?

The pooled probe (``probe.py``) can score well by recognising the command:
``ls`` almost always succeeds, ``python3 script.py`` often fails. Here every
command name (``command_name``: ``ls``, ``cat``, ``python3``...) with enough
successes and failures gets its own balanced subset, and on it

* a hidden-state probe per layer, the same family and ``C`` as ``probe.py``;
* the command-text baseline (character n-grams of the full command line);
* folds grouped by task, as everywhere else.

Within one name the name itself carries nothing, so whatever the probe beats the
text baseline by is outcome information that is not "which command is it".
A pooled ``name_only`` baseline (one-hot command name) is also reported: how far
the name alone gets on the full balanced set.

    python -m mi_terminal.within_command --acts runs/r500/acts/* \\
        --out runs/r500/within --layers 7,15,18,24
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os

import numpy as np

from mi_terminal.probe import (LABELS, command_name, command_text_baseline, fit_eval, load_run,
                                   make_folds, run_name, select_rows)


def name_only_baseline(rows: list[dict], y: np.ndarray, folds, C: float) -> dict[str, float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.preprocessing import OneHotEncoder

    names = np.array([[command_name(r["command"])] for r in rows], dtype=object)
    accs, aucs = [], []
    for train, test in folds:
        enc = OneHotEncoder(handle_unknown="ignore").fit(names[train])
        clf = LogisticRegression(C=C, max_iter=2000).fit(enc.transform(names[train]), y[train])
        p = clf.predict_proba(enc.transform(names[test]))[:, 1]
        accs.append(accuracy_score(y[test], (p > 0.5).astype(int)))
        aucs.append(roc_auc_score(y[test], p))
    return {"acc": float(np.mean(accs)), "auc": float(np.mean(aucs))}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label", choices=sorted(LABELS), default="exit_nonzero")
    p.add_argument("--layers", default="7,15,18,24")
    p.add_argument("--min-per-class", type=int, default=40, help="a name needs this many of each class")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    runs = [(path, *load_run(path)) for path in args.acts]
    keys = [{(r["episode_id"], r["step"]): i for i, r in enumerate(index)} for _, _, index, _ in runs]
    shared = set(keys[0]).intersection(*keys[1:])
    ordered = sorted(shared, key=lambda k: keys[0][k])
    ref = [runs[0][2][keys[0][k]] for k in ordered]
    fn = LABELS[args.label]
    usable = [i for i, r in enumerate(ref) if not r.get("infra_error")]
    layers = [int(x) for x in args.layers.split(",")]
    os.makedirs(args.out, exist_ok=True)

    # Pooled, for reference: how much does the name alone give?
    sel, y = select_rows(ref, args.label, False, None, args.seed)
    rows = [ref[i] for i in sel]
    folds = make_folds([r["task_id"] for r in rows], args.folds, args.seed)
    pooled = {"name_only": name_only_baseline(rows, y, folds, args.C),
              "command_text": command_text_baseline(rows, y, folds, args.C)}
    print("pooled baselines", json.dumps(pooled), flush=True)

    by_name = collections.defaultdict(list)
    for i in usable:
        by_name[command_name(ref[i]["command"])].append(i)
    counts = {n: (sum(fn(ref[i]) for i in ix), len(ix)) for n, ix in by_name.items()}
    eligible = sorted((n for n, (pos, tot) in counts.items()
                       if pos >= args.min_per_class and tot - pos >= args.min_per_class),
                      key=lambda n: -counts[n][1])
    print("names with enough of both classes:",
          ", ".join(f"{n} ({counts[n][0]}/{counts[n][1]} fail)" for n in eligible), flush=True)

    out = []
    for name in eligible:
        sub = [ref[i] for i in by_name[name]]
        s_sel, s_y = select_rows(sub, args.label, False, None, args.seed)
        s_rows = [sub[i] for i in s_sel]
        s_keys = [(r["episode_id"], r["step"]) for r in s_rows]
        n_tasks = len({r["task_id"] for r in s_rows})
        s_folds = make_folds([r["task_id"] for r in s_rows], min(args.folds, n_tasks), args.seed)
        text = command_text_baseline(s_rows, s_y, s_folds, args.C)
        base = {"name": name, "n": len(s_y), "tasks": n_tasks, "text_auc": text["auc"]}
        print(f"== {name}: n={len(s_y)} tasks={n_tasks} text auc={text['auc']:.3f}", flush=True)
        for r_i, (path, meta, index, acts) in enumerate(runs):
            idx = np.array([keys[r_i][k] for k in s_keys])
            order = np.argsort(idx)
            for layer in layers:
                X = np.empty((len(idx), acts.shape[2]), dtype=np.float32)
                X[order] = acts[idx[order], layer]
                res = fit_eval(X, s_y, s_folds, args.C, None)
                out.append({**base, "run": run_name(meta, path), "layer": layer,
                            "auc": res["auc"], "auc_std": res["auc_std"], "acc": res["acc"]})
            best = max((o for o in out if o["name"] == name and o["run"] == run_name(meta, path)),
                       key=lambda o: o["auc"])
            print(f"   {best['run']:32s} best layer {best['layer']:2d} auc={best['auc']:.3f} "
                  f"(text {text['auc']:.3f})", flush=True)

    with open(os.path.join(args.out, "within.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # One number per run and layer: the n-weighted mean over names of (probe auc - text auc).
    summary = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for o in out:
        s = summary[(o["run"], o["layer"])]
        s[0] += o["n"] * o["auc"]
        s[1] += o["n"] * o["text_auc"]
        s[2] += o["n"]
    table = [{"run": r, "layer": l, "auc": a / n, "text_auc": t / n, "gain": (a - t) / n}
             for (r, l), (a, t, n) in sorted(summary.items())]
    print("\nweighted over names (probe auc, text auc, gain):")
    for t in table:
        print(f"  {t['run']:32s} L{t['layer']:2d} {t['auc']:.3f} {t['text_auc']:.3f} {t['gain']:+.3f}")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "pooled": pooled, "names": {n: counts[n] for n in eligible},
                   "weighted": table}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
