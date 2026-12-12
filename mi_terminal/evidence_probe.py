"""Does the agent register a problem when it reads the output that shows it?

RQ2: in most of ECHO's false "done"s, output the agent
had already seen showed what was wrong, and its last check often looked at exactly that.
The done-probe asked at the start of the final turn whether the hidden state separates
unsolved from solved tasks, and found nothing beyond episode length. This asks earlier,
at every point where the agent has just read the output of a check on its finished work.

``extract`` (GPU): episodes that end with ``done``, each model on its own held-out
episodes. Positions: right after each tool reply from the last changing command on (the
last ``write`` command's own reply, then every reply after it; see
``exploration.classify``), at the last token of the next ``<|im_start|>assistant\\n``
header, i.e. the state with which the agent starts reacting to that output. The last of
these is the done-probe position. All layers saved (float16). Label: the task is unsolved,
which after the last change is a fact about the work the output describes.

``probe`` (CPU): per layer, logistic regression with 5 task-grouped folds over all
positions; AUC for "unsolved" on all positions, on the last one (done position) and on the
earlier ones, against baselines read off the surface (position in tokens, replies so far,
the reply's exit code, the reply's length). With ``--labels``: probe scores of ECHO/GRPO
false dones that blind readers labelled "ignored evidence", against the other false dones
and the true dones.

    python -m mi_terminal.evidence_probe extract --model <ckpt> --tokenizer <tok> --dumps <jsonl> --out <dir>
    python -m mi_terminal.evidence_probe probe --runs <dir>... --out <csv> [--labels <false_done dir>]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re

import numpy as np

from mi_terminal.behaviour import norm_cmd
from mi_terminal.done_probe import HEADER, auc_ci, done_position
from mi_terminal.exploration import classify

_RESP = re.compile(r"<tool_response>\n(.*?)</tool_response>", re.S)
_CMD = re.compile(r"<function=bash>.*?<parameter=command>\n?(.*?)\n?</parameter>", re.S)
_EXIT = re.compile(r"\(exit_code=(-?\d+)\)\s*$")


def positions(d: dict) -> list[dict] | None:
    """Character cuts (in input_prompt + output_response) after each reply from the last write on."""
    done = done_position(d)
    if done is None:
        return None
    off, resp = len(d["input_prompt"]), d["output_response"]
    text = d["input_prompt"] + resp
    replies, prev = [], 0
    for m in _RESP.finditer(resp):
        c = _CMD.search(resp[prev:m.start()])
        cmd = norm_cmd(c.group(1)) if c else ""
        e = _EXIT.search(m.group(1))
        h = text.find(HEADER, off + m.end())
        if h < 0 or h + len(HEADER) > done:
            break
        replies.append({"cut": h + len(HEADER), "cls": classify(cmd) if c else "none",
                        "exit": int(e.group(1)) if e else None, "reply_chars": len(m.group(1))})
        prev = m.end()
    if not replies:
        return None
    writes = [i for i, r in enumerate(replies) if r["cls"] == "write"]
    start = writes[-1] if writes else 0
    keep = replies[start:]
    for k, r in enumerate(keep):
        r["k_from_end"] = len(keep) - 1 - k
        r["replies_so_far"] = start + k + 1
        r["had_write"] = bool(writes)
    return keep


def extract(args) -> None:
    import torch
    from transformers import AutoTokenizer

    from mi_terminal.extract import Capture, load_model

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model, _ = load_model(args.model, torch.bfloat16, "cuda")
    cap = Capture(model)
    feats, meta, skipped = [], [], 0
    for path in args.dumps:
        for line in open(path):
            d = json.loads(line)
            pos = positions(d)
            if not pos:
                continue
            text = (d["input_prompt"] + d["output_response"])[: pos[-1]["cut"]]
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ends = np.array([e for _, e in enc["offset_mapping"]])
            idx = [int(np.searchsorted(ends, p["cut"], side="right")) - 1 for p in pos]
            if len(enc["input_ids"]) > args.max_tokens:
                skipped += 1
                continue
            h = cap.run(model, enc["input_ids"], idx)  # [n_pos, L+1, d]
            task = hashlib.sha1(d["input_prompt"].encode()).hexdigest()[:12]
            for p, t, hp in zip(pos, idx, h):
                feats.append(hp)
                meta.append({"task": task, "unsolved": int(d["score"] <= 0), "tokens": t, **{k: p[k] for k in (
                    "k_from_end", "replies_so_far", "had_write", "cls", "exit", "reply_chars")}})
        print(f"{path}: {len(meta)} positions, {skipped} episodes skipped (too long)", flush=True)
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "hidden.npy"), np.stack(feats))
    with open(os.path.join(args.out, "meta.jsonl"), "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    json.dump({"model": args.model, "positions": len(meta), "skipped": skipped},
              open(os.path.join(args.out, "summary.json"), "w"))


def probe(args) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = {}
    if args.labels:
        key = json.load(open(os.path.join(args.labels, "key.json")))
        for f in sorted(os.listdir(args.labels)):
            if f.startswith("labels_"):
                for line in open(os.path.join(args.labels, f)):
                    x = json.loads(line)
                    labels[(key[x["id"]]["arm"], key[x["id"]]["task"])] = x["category"]
    rows, groups_out = [], {}
    for run in args.runs:
        name = os.path.basename(run.rstrip("/"))
        X = np.load(os.path.join(run, "hidden.npy"), mmap_mode="r")
        meta = [json.loads(line) for line in open(os.path.join(run, "meta.jsonl"))]
        y = np.array([m["unsolved"] for m in meta])
        g = np.array([m["task"] for m in meta])
        last = np.array([m["k_from_end"] == 0 for m in meta])
        subsets = {"all": np.ones(len(y), bool), "last": last, "earlier": ~last}
        base = {"run": name}
        for sub, sel in subsets.items():
            if len(np.unique(y[sel])) < 2:
                continue
            info = {**base, "subset": sub, "n": int(sel.sum()), "episodes": int(last.sum()),
                    "unsolved_rate": round(float(y[sel].mean()), 3)}
            for feat in ("tokens", "replies_so_far", "reply_chars"):
                s = np.array([m[feat] for m in meta], float)[sel]
                a, lo, hi = auc_ci(y[sel], s, g[sel])
                rows.append({**info, "layer": feat, "auc": a, "lo": lo, "hi": hi})
            s = np.array([(m["exit"] or 0) != 0 for m in meta], float)[sel]
            a, lo, hi = auc_ci(y[sel], s, g[sel])
            rows.append({**info, "layer": "exit_nonzero", "auc": a, "lo": lo, "hi": hi})
        scores = {}
        for layer in range(1, X.shape[1]):
            Xl = np.asarray(X[:, layer], dtype=np.float32)
            s = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(Xl, y, g):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000))
                s[te] = clf.fit(Xl[tr], y[tr]).predict_proba(Xl[te])[:, 1]
            scores[layer] = s
            for sub, sel in subsets.items():
                if len(np.unique(y[sel])) < 2:
                    continue
                a, lo, hi = auc_ci(y[sel], s[sel], g[sel])
                rows.append({**base, "subset": sub, "n": int(sel.sum()), "layer": layer, "auc": a, "lo": lo, "hi": hi})
            print(name, layer, round(rows[-1]["auc"], 3), flush=True)
        if labels:
            arm = "echo" if "echo" in name else "grpo" if "grpo" in name else None
            best = max(scores, key=lambda L: next(r["auc"] for r in rows if r["run"] == name
                                                    and r["subset"] == "all" and r["layer"] == L))
            s = scores[best]
            per = {}
            for m, v in zip(meta, s):
                per.setdefault(m["task"], {"unsolved": m["unsolved"], "s": [], "last": None})
                per[m["task"]]["s"].append(v)
                if m["k_from_end"] == 0:
                    per[m["task"]]["last"] = v
            grp = {"true_done": [], "false_ignored_evidence": [], "false_other_labelled": [], "false_unlabelled": []}
            for t, p in per.items():
                if not p["unsolved"]:
                    k = "true_done"
                elif (arm, t) in labels:
                    k = "false_ignored_evidence" if labels[(arm, t)] == "B_ignored_evidence" else "false_other_labelled"
                else:
                    k = "false_unlabelled"
                grp[k].append((max(p["s"]), p["last"]))
            groups_out[name] = {"layer": best, **{k: {"episodes": len(v),
                                                       "mean_max_score": round(float(np.mean([a for a, _ in v])), 3) if v else None,
                                                       "mean_last_score": round(float(np.mean([b for _, b in v])), 3) if v else None}
                                                   for k, v in grp.items()}}
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "subset", "n", "episodes", "unsolved_rate", "layer", "auc", "lo", "hi"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    if groups_out:
        json.dump(groups_out, open(args.out.replace(".csv", "_groups.json"), "w"), indent=1)


def gain(args) -> None:
    """Does the hidden state add to length? Cross-validated (tasks apart) AUC of length alone
    (log tokens, replies so far) vs length + hidden state at a layer, per subset, with a paired
    task bootstrap of the difference; plus, per labelled group, the mean of the length+hidden
    score minus the length-only score (what the state adds for those episodes)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = {}
    if args.labels:
        key = json.load(open(os.path.join(args.labels, "key.json")))
        for f in sorted(os.listdir(args.labels)):
            if f.startswith("labels_"):
                for line in open(os.path.join(args.labels, f)):
                    x = json.loads(line)
                    labels[(key[x["id"]]["arm"], key[x["id"]]["task"])] = x["category"]
    out, groups = [], {}
    rng = np.random.default_rng(0)
    for run in args.runs:
        name = os.path.basename(run.rstrip("/"))
        arm = "echo" if "echo" in name else "grpo" if "grpo" in name else None
        X = np.load(os.path.join(run, "hidden.npy"), mmap_mode="r")
        meta = [json.loads(line) for line in open(os.path.join(run, "meta.jsonl"))]
        y = np.array([m["unsolved"] for m in meta])
        g = np.array([m["task"] for m in meta])
        Lf = np.array([[np.log1p(m["tokens"]), m["replies_so_far"]] for m in meta], float)
        last = np.array([m["k_from_end"] == 0 for m in meta])
        folds = list(GroupKFold(5).split(Lf, y, g))

        def cv(F, C):
            s = np.zeros(len(y))
            for tr, te in folds:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
                s[te] = clf.fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
            return s

        s0 = cv(Lf, 1.0)
        tasks = np.unique(g)
        idx = {t: np.where(g == t)[0] for t in tasks}
        boots = [np.concatenate([idx[t] for t in rng.choice(tasks, len(tasks))]) for _ in range(args.boot)]
        for layer in args.layers:
            s1 = cv(np.hstack([np.asarray(X[:, layer], dtype=np.float32), Lf]), args.C)
            for sub, sel in (("all", np.ones(len(y), bool)), ("last", last), ("earlier", ~last)):
                d = []
                for b in boots:
                    b = b[sel[b]]
                    if len(np.unique(y[b])) == 2:
                        d.append(roc_auc_score(y[b], s1[b]) - roc_auc_score(y[b], s0[b]))
                out.append({"run": name, "layer": layer, "subset": sub, "n": int(sel.sum()),
                            "auc_length": round(roc_auc_score(y[sel], s0[sel]), 4),
                            "auc_length_hidden": round(roc_auc_score(y[sel], s1[sel]), 4),
                            "gain": round(roc_auc_score(y[sel], s1[sel]) - roc_auc_score(y[sel], s0[sel]), 4),
                            "lo": round(float(np.percentile(d, 2.5)), 4), "hi": round(float(np.percentile(d, 97.5)), 4)})
                print(out[-1], flush=True)
            if labels and arm:
                grp = {}
                for m, a, b in zip(meta, s1 - s0, s1):
                    k = ("true_done" if not m["unsolved"] else
                         {"B_ignored_evidence": "false_ignored_evidence"}.get(labels.get((arm, m["task"])), "false_other"))
                    grp.setdefault(k, []).append(a)
                groups[f"{name}_L{layer}"] = {k: {"positions": len(v), "mean_added_score": round(float(np.mean(v)), 3)}
                                              for k, v in grp.items()}
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    if groups:
        json.dump(groups, open(args.out.replace(".csv", "_groups.json"), "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model", required=True)
    e.add_argument("--tokenizer", required=True)
    e.add_argument("--dumps", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--max-tokens", type=int, default=24576)
    p = sub.add_parser("probe")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--labels", default="")
    p.add_argument("--C", type=float, default=0.01)
    q = sub.add_parser("gain")
    q.add_argument("--runs", nargs="+", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--labels", default="")
    q.add_argument("--layers", type=int, nargs="+", default=[6, 10, 12, 18, 23])
    q.add_argument("--C", type=float, default=0.01)
    q.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    {"extract": extract, "probe": probe, "gain": gain}[args.cmd](args)


if __name__ == "__main__":
    main()
