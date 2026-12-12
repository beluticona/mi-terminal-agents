"""Logit lens on the exit-code prediction: where does the model lose what it knows?

``exit_forecast`` found that every model predicts a command's exit code worse than a
linear probe reads it from the same model's hidden state (ECHO: forecast AUC 0.81,
probe 0.88; the 2B base and GRPO near chance). This asks *where* that happens.

Same commands as ``exit_forecast`` (same seed: every failure + as many successes), same
two conditions (``read``: real tool reply; ``forecast``: reply replaced by
``(exit_code=N)``). At the position that predicts the code's first character (right after
``(exit_code=``), every layer's hidden state is

* pushed through the model's own final norm and output layer (the logit lens), giving per
  layer P("0"), P(true first character), P(any digit or "-"), and P("0" | digit), the
  success probability renormalised over digits;
* saved (float16), so ``summary`` can fit a linear probe per layer on the same position:
  how much of the outcome is in the state there, whether or not the output layer reads it.

Last-layer lens equals the model's real prediction (checked on the first command).

    python -m mi_terminal.exit_lens extract --rollouts runs/endless-heldout/rollouts.jsonl \\
        --model <ckpt> --tokenizer <tok> --out runs/exit_lens/<tag>
    python -m mi_terminal.exit_lens summary --runs runs/exit_lens/* --out runs/exit_lens/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

CONDS = ("read", "forecast")


def final_norm(model, layers):
    for name, mod in model.named_modules():
        if mod is layers:
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            return parent.norm
    raise RuntimeError("final norm not found")


def extract(args) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from mi_terminal import positions as P
    from mi_terminal.extract import Capture, decoder_layers, iter_episodes, load_model
    from mi_terminal.exit_forecast import cases

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    todo = cases(list(iter_episodes(args.rollouts)), args.seed, args.max_per_class)
    model, _ = load_model(args.model, torch.bfloat16, "cuda")
    cap = Capture(model)
    norm, head = final_norm(model, decoder_layers(model)), model.get_output_embeddings()
    one = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    digit_ids = [one(str(k))[0] for k in range(10)] + [one("-")[0]]
    zero = digit_ids[0]
    os.makedirs(args.out, exist_ok=True)
    rows, feats, checked, t0 = [], {c: [] for c in CONDS}, False, time.time()
    for n, (ep, i, code) in enumerate(todo):
        msgs = P.template_messages(ep["messages"][: i + 1])
        if any(not isinstance(tc["function"].get("arguments"), dict) for m in msgs for tc in m.get("tool_calls") or []):
            continue
        row, hs = {"episode_id": ep["episode_id"], "task_id": ep["task_id"], "exit_code": int(code)}, {}
        for cond in CONDS:
            m = dict(msgs[-1])
            if cond == "forecast":
                m["content"] = f"(exit_code={code})"
            text = P._render(tok, msgs[:-1] + [m], generation_prompt=False)
            at = text.rfind(f"(exit_code={code})")
            ids = tok.encode(text[: at + len("(exit_code=")], add_special_tokens=False)
            if len(ids) > args.max_tokens:
                break
            h = cap.run(model, ids, [len(ids) - 1])[0]  # [L+1, d]
            with torch.no_grad():
                x = torch.tensor(h[1:], device="cuda", dtype=torch.bfloat16)  # layer outputs
                logp = F.log_softmax(head(norm(x)).float(), -1)
                if not checked:
                    ids_t = torch.tensor([ids], device="cuda")
                    try:
                        lg = model(input_ids=ids_t, use_cache=False, logits_to_keep=1).logits
                    except TypeError:
                        lg = model(input_ids=ids_t, use_cache=False).logits
                    real = F.log_softmax(lg[0, -1].float(), -1)
                    print("last-layer lens vs real log-probs, max abs diff:",
                          float((real - logp[-1]).abs().max()), flush=True)
                    checked = True
            first = one(code)[0]
            pd = logp[:, digit_ids].exp()
            row[cond] = {"p_zero": logp[:, zero].exp().tolist(), "p_true": logp[:, first].exp().tolist(),
                         "p_digit": pd.sum(-1).tolist(), "p_zero_given_digit": (pd[:, 0] / pd.sum(-1)).tolist()}
            hs[cond] = h
        else:
            rows.append(row)
            for c in CONDS:
                feats[c].append(hs[c])
        if (n + 1) % 200 == 0:
            print(f"{n + 1}/{len(todo)}, {time.time() - t0:.0f}s", flush=True)
    for c in CONDS:
        np.save(os.path.join(args.out, f"hidden_{c}.npy"), np.stack(feats[c]))
    with open(os.path.join(args.out, "lens.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"model": args.model, "commands": len(rows), "seconds": round(time.time() - t0)},
              open(os.path.join(args.out, "summary.json"), "w"))
    print("saved", len(rows), flush=True)


def summary(args) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = []
    for run in args.runs:
        name = os.path.basename(run.rstrip("/"))
        rows = [json.loads(line) for line in open(os.path.join(run, "lens.jsonl"))]
        y = np.array([r["exit_code"] != 0 for r in rows], int)
        g = np.array([r["task_id"] for r in rows])
        for cond in CONDS:
            X = np.load(os.path.join(run, f"hidden_{cond}.npy"), mmap_mode="r")
            L = len(rows[0][cond]["p_zero"])
            for layer in range(L):
                rec = {"run": name, "cond": cond, "layer": layer + 1, "n": len(y)}
                for k in ("p_zero", "p_zero_given_digit"):
                    rec[f"lens_auc_{k}"] = roc_auc_score(y, [-r[cond][k][layer] for r in rows])
                rec["p_digit"] = float(np.mean([r[cond]["p_digit"][layer] for r in rows]))
                rec["p_true"] = float(np.mean([r[cond]["p_true"][layer] for r in rows]))
                s = np.zeros(len(y))
                Xl = np.asarray(X[:, layer + 1], dtype=np.float32)
                for tr, te in GroupKFold(5).split(Xl, y, g):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000))
                    s[te] = clf.fit(Xl[tr], y[tr]).predict_proba(Xl[te])[:, 1]
                rec["probe_auc"] = roc_auc_score(y, s)
                out.append(rec)
            print(name, cond, "done", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--rollouts", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--tokenizer", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--max-per-class", type=int, default=1000)
    e.add_argument("--max-tokens", type=int, default=32768)
    s = sub.add_parser("summary")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--C", type=float, default=0.01)
    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else summary(args)


if __name__ == "__main__":
    main()
