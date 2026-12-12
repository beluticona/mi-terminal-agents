"""RQ1: per-layer linear probes for the command outcome at the pre-execution
position, with their controls.

For each model and layer, a logistic-regression probe predicts ``y_t`` from
``h_t``. Reported next to it:

* **control tasks** — the same probe trained on labels that carry no outcome
  information: (a) labels shuffled across rows, (b) a random label per command
  name (``cat``, ``ls``, ...), which a probe can only fit by memorising the
  command. ``selectivity = accuracy - control accuracy``.
* **command-text baseline** — a probe on character n-grams of the command
  alone, to show the hidden-state probe is not just reading ``a_t``. Run
  ``extract.py --context action_only`` for the stronger, model-internal version
  of this baseline and pass its output directory here like any other model.
* **fixed capacity** — one probe family, one regularisation strength and,
  optionally, one PCA width for every layer and model.

Rows are aligned across models on (episode_id, step), so every model is probed
on the same examples, and folds are grouped by task so no task appears on both
sides of a split. Classes are balanced by construction before any fitting.

    python -m mi_terminal.probe --acts runs/acts/* --out runs/probe
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import zlib

import numpy as np

LABELS = {
    # exit code != 0, the label TMax's own observations expose as "(exit_code=N)"
    "exit_nonzero": lambda r: int(r["exit_code"] != 0),
    "stderr_nonempty": lambda r: int(bool(r["stderr_nonempty"])),
}


def load_run(path: str):
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(path, "index.jsonl"), encoding="utf-8") as f:
        index = [json.loads(line) for line in f if line.strip()]
    acts = np.load(os.path.join(path, "acts.npy"), mmap_mode="r")
    if len(index) != acts.shape[0]:
        raise ValueError(f"{path}: index has {len(index)} rows, acts {acts.shape[0]}")
    return meta, index, acts


def command_name(command: str) -> str:
    words = command.strip().split()
    while words and ("=" in words[0] and not words[0].startswith("=")):  # FOO=1 cmd
        words = words[1:]
    if words and words[0] in ("sudo", "timeout", "env", "time", "nohup"):
        words = words[1:]
        while words and (words[0].startswith("-") or words[0][:1].isdigit()):
            words = words[1:]
    return os.path.basename(words[0]) if words else ""


def select_rows(index: list[dict], label: str, drop_timeouts: bool, max_per_class: int | None, seed: int):
    """Indices of a class-balanced subset, and its labels."""
    fn = LABELS[label]
    # A sandbox failure says nothing about the command, so it is never a label.
    pool = [i for i, r in enumerate(index)
            if not r.get("infra_error") and not (drop_timeouts and r["timed_out"])]
    y = np.array([fn(index[i]) for i in pool])
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n = min(len(pos), len(neg))
    if max_per_class:
        n = min(n, max_per_class)
    if n == 0:
        raise ValueError(f"label {label!r} has only one class in the data")
    chosen = np.sort(np.concatenate([rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)]))
    return np.array(pool)[chosen], y[chosen]


def control_labels(rows: list[dict], y: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 1)
    shuffled = rng.permutation(y)
    rate = y.mean()

    def by_name(name: str) -> int:
        h = zlib.crc32(f"{seed}:{name}".encode())
        return int((h / 2**32) < rate)

    cmdtype = np.array([by_name(command_name(r["command"])) for r in rows])
    return {"shuffled": shuffled, "cmdtype": cmdtype}


def make_folds(groups: list[str], k: int, seed: int):
    from sklearn.model_selection import GroupKFold

    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    perm = {g: int(i) for i, g in zip(rng.permutation(len(uniq)), uniq)}
    g = np.array([perm[x] for x in groups])
    return list(GroupKFold(n_splits=k).split(np.zeros(len(g)), groups=g))


def fit_eval(X: np.ndarray, y: np.ndarray, folds, C: float, pca: int | None) -> dict[str, float]:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    accs, aucs = [], []
    for train, test in folds:
        if len(set(y[train])) < 2 or len(set(y[test])) < 2:
            continue
        steps = [StandardScaler()]
        if pca:
            steps += [PCA(n_components=min(pca, len(train) - 1, X.shape[1]), random_state=0), StandardScaler()]
        clf = make_pipeline(*steps, LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[train], y[train])
        accs.append(accuracy_score(y[test], clf.predict(X[test])))
        aucs.append(roc_auc_score(y[test], clf.predict_proba(X[test])[:, 1]))
    if not accs:  # e.g. a command-name control that came out single-class
        return {"acc": float("nan"), "acc_std": float("nan"), "auc": float("nan"), "auc_std": float("nan"), "folds": 0}
    return {"acc": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "auc": float(np.mean(aucs)), "auc_std": float(np.std(aucs)), "folds": len(accs)}


def command_text_baseline(rows: list[dict], y: np.ndarray, folds, C: float) -> dict[str, float]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score

    text = np.array([r["command"] for r in rows], dtype=object)
    accs, aucs = [], []
    for train, test in folds:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=50000)
        Xtr = vec.fit_transform(text[train])
        clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, y[train])
        Xte = vec.transform(text[test])
        accs.append(accuracy_score(y[test], clf.predict(Xte)))
        aucs.append(roc_auc_score(y[test], clf.predict_proba(Xte)[:, 1]))
    return {"acc": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "auc": float(np.mean(aucs)), "auc_std": float(np.std(aucs)), "folds": len(accs)}


def run_name(meta: dict, path: str) -> str:
    return meta.get("label") or os.path.basename(os.path.normpath(path))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", nargs="+", required=True, help="extract.py output directories")
    p.add_argument("--out", required=True)
    p.add_argument("--label", choices=sorted(LABELS), default="exit_nonzero")
    p.add_argument("--drop-timeouts", action="store_true")
    p.add_argument("--max-per-class", type=int, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=0.1, help="inverse L2 strength, fixed across layers and models")
    p.add_argument("--pca", type=int, default=None, help="project to this many dims first (equalises capacity)")
    p.add_argument("--layers", default=None, help="e.g. 0,4,8 (default: all)")
    p.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    from joblib import Parallel, delayed

    runs = [(path, *load_run(path)) for path in args.acts]
    # Align on (episode_id, step): every model sees exactly the same examples.
    keys = [{(r["episode_id"], r["step"]): i for i, r in enumerate(index)} for _, _, index, _ in runs]
    shared = set(keys[0]).intersection(*keys[1:]) if len(keys) > 1 else set(keys[0])
    base_index = runs[0][2]
    ordered = sorted(shared, key=lambda k: keys[0][k])
    ref_rows = [base_index[keys[0][k]] for k in ordered]
    sel, y = select_rows(ref_rows, args.label, args.drop_timeouts, args.max_per_class, args.seed)
    rows = [ref_rows[i] for i in sel]
    sel_keys = [ordered[i] for i in sel]
    folds = make_folds([r["task_id"] for r in rows], args.folds, args.seed)
    controls = control_labels(rows, y, args.seed)
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(shared)} shared rows; {len(y)} after balancing ({int(y.sum())} positive); "
          f"{len({r['task_id'] for r in rows})} tasks; {len(runs)} runs", flush=True)

    baselines = {"majority": {"acc": float(max(y.mean(), 1 - y.mean()))},
                 "command_text": command_text_baseline(rows, y, folds, args.C)}
    print("baselines", json.dumps(baselines), flush=True)

    out_rows = []
    for r_i, (path, meta, index, acts) in enumerate(runs):
        name = run_name(meta, path)
        idx = np.array([keys[r_i][k] for k in sel_keys])
        order = np.argsort(idx)  # memmap reads are fastest in file order
        layers = range(acts.shape[1]) if args.layers is None else [int(x) for x in args.layers.split(",")]

        def one(layer: int):
            X = np.empty((len(idx), acts.shape[2]), dtype=np.float32)
            X[order] = acts[idx[order], layer]
            res = {"run": name, "layer": layer, **fit_eval(X, y, folds, args.C, args.pca)}
            for cname, cy in controls.items():
                c = fit_eval(X, cy, folds, args.C, args.pca)
                res[f"ctrl_{cname}_acc"] = c["acc"]
                res[f"selectivity_{cname}"] = res["acc"] - c["acc"]
            return res

        results = Parallel(n_jobs=args.jobs)(delayed(one)(layer) for layer in layers)
        out_rows.extend(results)
        best = max(results, key=lambda r: r["acc"])
        print(f"{name}: best layer {best['layer']} acc={best['acc']:.3f} auc={best['auc']:.3f} "
              f"sel(shuffled)={best['selectivity_shuffled']:.3f} sel(cmdtype)={best['selectivity_cmdtype']:.3f}",
              flush=True)

    with open(os.path.join(args.out, "layers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "n": int(len(y)), "positives": int(y.sum()),
                   "tasks": len({r["task_id"] for r in rows}), "baselines": baselines,
                   "runs": [run_name(m, pth) for pth, m, _, _ in runs]}, f, indent=2)
    plot(out_rows, baselines, os.path.join(args.out, "layers.png"))
    print(f"wrote {args.out}")


def plot(rows: list[dict], baselines: dict, path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in dict.fromkeys(r["run"] for r in rows):
        rs = [r for r in rows if r["run"] == name]
        ax.plot([r["layer"] for r in rs], [r["acc"] for r in rs], label=name)
    ax.axhline(baselines["command_text"]["acc"], ls="--", c="gray", label="command-text baseline")
    ax.axhline(0.5, ls=":", c="gray")
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("probe accuracy (balanced classes)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
