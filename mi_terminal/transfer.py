"""Does a probe trained on one checkpoint read another checkpoint's states?

``probe.py`` fits a fresh probe per checkpoint, so equal scores say the outcome
is *decodable* everywhere, not that it is encoded the *same way*: RL could rotate
the direction and a fresh probe would never notice. Here a probe trained on run
A's activations (train folds) is scored on run B's activations of the same rows
(test folds), for every ordered pair, at a few layers.

Two scalings, because residual-stream scale can drift between checkpoints for
reasons unrelated to the direction:

* ``source`` — B is standardised with A's training statistics (the probe as is)
* ``own``    — B is standardised with its own training-fold statistics, so only
               the direction has to transfer

    python -m mi_terminal.transfer --acts runs/r500/acts/* \\
        --out runs/r500/transfer --layers 7,15,18,24
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from mi_terminal.probe import LABELS, load_run, make_folds, run_name, select_rows


def main(argv: list[str] | None = None) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label", choices=sorted(LABELS), default="exit_nonzero")
    p.add_argument("--layers", default="7,15,18,24")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    runs = [(path, *load_run(path)) for path in args.acts]
    keys = [{(r["episode_id"], r["step"]): i for i, r in enumerate(index)} for _, _, index, _ in runs]
    shared = set(keys[0]).intersection(*keys[1:])
    ordered = sorted(shared, key=lambda k: keys[0][k])
    ref = [runs[0][2][keys[0][k]] for k in ordered]
    sel, y = select_rows(ref, args.label, False, None, args.seed)
    rows = [ref[i] for i in sel]
    sel_keys = [ordered[i] for i in sel]
    folds = make_folds([r["task_id"] for r in rows], args.folds, args.seed)
    names = [run_name(m, pth) for pth, m, _, _ in runs]
    print(f"{len(y)} balanced rows, {len({r['task_id'] for r in rows})} tasks; runs: {', '.join(names)}", flush=True)

    def layer_matrix(r_i: int, layer: int) -> np.ndarray:
        acts = runs[r_i][3]
        idx = np.array([keys[r_i][k] for k in sel_keys])
        order = np.argsort(idx)
        X = np.empty((len(idx), acts.shape[2]), dtype=np.float32)
        X[order] = acts[idx[order], layer]
        return X

    out = []
    for layer in [int(x) for x in args.layers.split(",")]:
        X = [layer_matrix(i, layer) for i in range(len(runs))]
        scores = {(a, b, s): [] for a in range(len(runs)) for b in range(len(runs)) for s in ("source", "own")}
        for train, test in folds:
            own = [StandardScaler().fit(Xi[train]) for Xi in X]
            for a in range(len(runs)):
                clf = LogisticRegression(C=args.C, max_iter=2000).fit(own[a].transform(X[a][train]), y[train])
                for b in range(len(runs)):
                    for s, scaler in (("source", own[a]), ("own", own[b])):
                        pr = clf.predict_proba(scaler.transform(X[b][test]))[:, 1]
                        scores[(a, b, s)].append(roc_auc_score(y[test], pr))
        for (a, b, s), v in scores.items():
            out.append({"layer": layer, "train": names[a], "test": names[b], "scaling": s,
                        "auc": float(np.mean(v)), "auc_std": float(np.std(v))})
        print(f"\nlayer {layer}, AUC (rows: trained on, cols: tested on), own scaling", flush=True)
        print(" " * 30 + "".join(f"{n[-12:]:>13s}" for n in names))
        for a in range(len(runs)):
            print(f"{names[a][-29:]:30s}" + "".join(f"{np.mean(scores[(a, b, 'own')]):13.3f}" for b in range(len(runs))))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "transfer.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "n": int(len(y)), "runs": names}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
