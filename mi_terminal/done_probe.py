"""Does the agent know it has not finished when it declares done?

RQ2: ECHO's false dones mostly follow output that showed the problem. If its hidden
state at the moment it starts the turn that calls ``done`` still separates solved from
unsolved tasks, the model holds the information but does not act on it.

``extract`` (GPU): for every validation episode that ends with a ``done`` call, the
hidden state at every layer at the last token of the ``<|im_start|>assistant\\n`` header
of that final turn (after the last terminal reply, before anything of the final turn is
generated). Label: tests failed (score 0). Each checkpoint reads its own episodes.

``probe`` (CPU): per run and layer, logistic regression with 5 task-grouped folds; AUC
for "unsolved", with a task-bootstrap 95% CI; baseline AUC of episode length (commands,
characters), so the probe is not just reading how long the episode was.

    python -m mi_terminal.done_probe extract --model <ckpt> --dumps <endless_val.jsonl>... --out <dir>
    python -m mi_terminal.done_probe probe --runs <dir>... --out <csv>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

HEADER = "<|im_start|>assistant\n"


def done_position(d: dict) -> int | None:
    text = d["input_prompt"] + d["output_response"]
    at = text.rfind("<function=done>")
    if at < 0 or d.get("stop_reason") != "done":
        return None
    h = text.rfind(HEADER, 0, at)
    return h + len(HEADER) if h >= 0 else None


def extract(args) -> None:
    import torch
    from transformers import AutoTokenizer

    from mi_terminal.extract import load_model

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model, _ = load_model(args.model, torch.bfloat16, "cuda")
    feats, meta = [], []
    for path in args.dumps:
        step = int(path.split("global_step_")[1].split("_")[0]) if "global_step_" in path else -1
        for line in open(path):
            d = json.loads(line)
            cut = done_position(d)
            if cut is None:
                continue
            text = d["input_prompt"] + d["output_response"]
            ids = tok.encode(text[:cut], add_special_tokens=False)[-args.max_tokens:]
            with torch.no_grad():
                try:
                    out = model(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True,
                                use_cache=False, logits_to_keep=1)
                except TypeError:
                    out = model(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True, use_cache=False)
            feats.append(torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy().astype(np.float16))
            resp = d["output_response"]
            meta.append({"task": hashlib.sha1(d["input_prompt"].encode()).hexdigest()[:12], "step": step,
                         "unsolved": int(d["score"] <= 0), "commands": resp.count("<function=bash>"),
                         "chars": len(resp), "tokens": len(ids)})
        print(f"{path}: {len(meta)} done episodes so far", flush=True)
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "hidden.npy"), np.stack(feats))
    with open(os.path.join(args.out, "meta.jsonl"), "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    print(f"saved {len(meta)} positions x {feats[0].shape[0]} layers", flush=True)


def auc_ci(y, s, groups, boot=1000, seed=0):
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    tasks = np.unique(groups)
    idx = {t: np.where(groups == t)[0] for t in tasks}
    vals = []
    for _ in range(boot):
        pick = np.concatenate([idx[t] for t in rng.choice(tasks, len(tasks))])
        if len(np.unique(y[pick])) == 2:
            vals.append(roc_auc_score(y[pick], s[pick]))
    return roc_auc_score(y, s), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def probe(args) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = []
    for run in args.runs:
        X = np.load(os.path.join(run, "hidden.npy")).astype(np.float32)
        meta = [json.loads(line) for line in open(os.path.join(run, "meta.jsonl"))]
        y = np.array([m["unsolved"] for m in meta])
        g = np.array([m["task"] for m in meta])
        name = os.path.basename(run.rstrip("/"))
        base = {"run": name, "n": len(y), "unsolved_rate": round(float(y.mean()), 3)}
        for feat in ("commands", "chars", "tokens"):
            s = np.array([m[feat] for m in meta], dtype=float)
            a, lo, hi = auc_ci(y, s, g)
            rows.append({**base, "layer": feat, "auc": a, "lo": lo, "hi": hi})
        for layer in range(X.shape[1]):
            s = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, g):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000))
                clf.fit(X[tr, layer], y[tr])
                s[te] = clf.predict_proba(X[te, layer])[:, 1]
            a, lo, hi = auc_ci(y, s, g)
            rows.append({**base, "layer": layer, "auc": a, "lo": lo, "hi": hi})
            print(name, layer, round(a, 3), flush=True)
    import csv

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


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
    p.add_argument("--C", type=float, default=0.01)
    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else probe(args)


if __name__ == "__main__":
    main()
