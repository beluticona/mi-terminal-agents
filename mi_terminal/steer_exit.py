"""Steering test: does the model's output read the direction the outcome probe finds?

Probes and the logit lens are correlational. Here we *push* the hidden state along the
"this command fails" direction and see whether the model's written exit code moves.

Direction: difference of class means (failed − succeeded) of the hidden state after layer
L at the ``(exit_code=`` position, forecast condition, from ``exit_lens`` outputs; scaled
by the standard deviation of the projections onto it (one "sigma" = typical spread of the
signal across commands). Control: a random direction of the same norm, six of them (fixed seed), pushed at ±max α: their spread is the
noise level of a push this size.

``--residualize command|task`` builds the direction within groups instead: each hidden
state minus the mean of its group (same command name, or same task), class means taken
only over groups that contain both failures and successes. This removes what differs
between failing and working cases only because failures are more common for some commands
or tasks; sigma stays the spread of the unresidualized states along the new direction, so
push sizes are comparable with the plain run.

For a balanced subsample of the same commands, the model is rerun with α·sigma·direction
added to layer L's output at that position only, α in ``--alphas``, and P("0" | digit)
(success probability renormalised over digit characters) and P(digit) recorded. If the
output uses the direction, pushing toward "fail" lowers P("0" | digit) and pushing toward
"succeed" raises it, beyond what the random direction does.

    python -m mi_terminal.steer_exit --lens runs/exit_lens/echo150 --rollouts ... \\
        --model <ckpt> --tokenizer <tok> --layers 12 18 --out runs/steer_exit/echo150
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np


def command_of(ep: dict, i: int) -> str:
    """The shell command whose tool reply is message i (last tool call of the preceding assistant turn)."""
    for m in reversed(ep["messages"][:i]):
        if m["role"] == "assistant" and m.get("tool_calls"):
            a = m["tool_calls"][-1]["function"].get("arguments")
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    return ""
            return (a or {}).get("command", "") if isinstance(a, dict) else ""
    return ""


def group_labels(rows: list[dict], episodes: list[dict], by: str) -> list[str]:
    """Group of each lens row: its task, or its command name. Rows follow exit_lens's case order
    (cases(seed 0) minus skipped ones), so they are matched to cases in order by (episode, code)."""
    if by == "task":
        return [str(r["task_id"]) for r in rows]
    from mi_terminal.probe import command_name
    from mi_terminal.exit_forecast import cases

    out, it = [], iter(cases(episodes, 0, 1000))
    for r in rows:
        for ep, i, code in it:
            if (ep["episode_id"], int(code)) == (r["episode_id"], r["exit_code"]):
                out.append(command_name(command_of(ep, i)) or "?")
                break
        else:
            raise RuntimeError("lens rows do not follow the case order")
    return out


def main() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from mi_terminal import positions as P
    from mi_terminal.extract import decoder_layers, iter_episodes, load_model
    from mi_terminal.exit_forecast import cases

    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=[-4, -2, 0, 2, 4])
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--n-random", type=int, default=6, help="random directions of the same norm, pushed at ±max alpha")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--residualize", choices=["none", "command", "task"], default="none")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(os.path.join(args.lens, "lens.jsonl"))]
    H = np.load(os.path.join(args.lens, "hidden_forecast.npy"), mmap_mode="r")
    y = np.array([r["exit_code"] != 0 for r in rows])
    episodes = list(iter_episodes(args.rollouts))
    groups = None
    if args.residualize != "none":
        groups = np.array(group_labels(rows, episodes, args.residualize))
        both = {g for g in set(groups) if y[groups == g].any() and (~y[groups == g]).any()}
        keep = np.array([g in both for g in groups])
        print(f"residualize by {args.residualize}: {len(both)} groups with both classes, "
              f"{keep.sum()} of {len(rows)} commands ({y[keep].sum()} failures)", flush=True)
    dirs = {}
    rng = np.random.default_rng(0)
    for L in args.layers:
        X = np.asarray(H[:, L], dtype=np.float32)
        d0 = X[y].mean(0) - X[~y].mean(0)
        if groups is None:
            d = d0
        else:
            R = X.copy()
            for g in set(groups[keep]):
                R[groups == g] -= X[groups == g].mean(0)
            d = R[keep & y].mean(0) - R[keep & ~y].mean(0)
        u = d / np.linalg.norm(d)
        sigma = float((X @ u).std())
        cos = float(u @ (d0 / np.linalg.norm(d0)))
        dirs[L] = {"probe": u * sigma, "sigma": sigma, "sep": float(np.linalg.norm(d) / sigma), "cos_plain": cos}
        print(f"layer {L}: cosine with the plain class-mean direction {cos:.2f}", flush=True)
        for k in range(args.n_random):
            r = rng.standard_normal(u.shape).astype(np.float32)
            dirs[L][f"random{k}"] = r / np.linalg.norm(r) * sigma
        print(f"layer {L}: sigma {sigma:.2f}, class-mean gap {dirs[L]['sep']:.2f} sigma", flush=True)

    key = {(r["episode_id"], r["exit_code"]) for r in rows}
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    todo = [c for c in cases(episodes, 0, 1000) if (c[0]["episode_id"], int(c[2])) in key]
    random.seed(0)
    fails = [c for c in todo if c[2] != "0"]
    oks = [c for c in todo if c[2] == "0"]
    random.shuffle(fails)
    random.shuffle(oks)
    todo = fails[: args.per_class] + oks[: args.per_class]

    model, _ = load_model(args.model, torch.bfloat16, "cuda")
    layers = decoder_layers(model)
    one = lambda s: tok.encode(s, add_special_tokens=False)[0]  # noqa: E731
    digit_ids = [one(str(k)) for k in range(10)] + [one("-")]
    state = {"vec": None, "layer": None}

    def hook(i):
        def fn(module, inputs, output):
            if state["layer"] != i or state["vec"] is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            h[:, -1] += state["vec"].to(h.dtype)
            return output
        return fn

    for i, layer in enumerate(layers):
        layer.register_forward_hook(hook(i + 1))
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(args.out, "steer.jsonl"), "w") as f:
        for n, (ep, i, code) in enumerate(todo):
            msgs = P.template_messages(ep["messages"][: i + 1])
            m = dict(msgs[-1])
            m["content"] = f"(exit_code={code})"
            text = P._render(tok, msgs[:-1] + [m], generation_prompt=False)
            at = text.rfind(f"(exit_code={code})")
            ids = tok.encode(text[: at + len("(exit_code=")], add_special_tokens=False)
            if len(ids) > args.max_tokens:
                continue
            x = torch.tensor([ids], device="cuda")
            row = {"episode_id": ep["episode_id"], "exit_code": int(code), "res": []}
            for L in args.layers:
                for kind in ["probe"] + [f"random{k}" for k in range(args.n_random)]:
                    for a in (args.alphas if kind == "probe" else [-max(args.alphas), max(args.alphas)]):
                        state["layer"], state["vec"] = L, torch.tensor(a * dirs[L][kind], device="cuda")
                        with torch.no_grad():
                            try:
                                lg = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1]
                            except TypeError:
                                lg = model(input_ids=x, use_cache=False).logits[0, -1]
                        p = F.softmax(lg.float(), -1)[digit_ids]
                        row["res"].append({"layer": L, "kind": kind, "alpha": a, "p_digit": float(p.sum()),
                                           "p_zero_given_digit": float(p[0] / p.sum())})
            state["vec"] = None
            f.write(json.dumps(row) + "\n")
            if (n + 1) % 20 == 0:
                print(f"{n + 1}/{len(todo)}, {time.time() - t0:.0f}s", flush=True)
    json.dump({"model": args.model, "layers": args.layers, "residualize": args.residualize,
               "dirs": {L: {k: d[k] for k in ("sigma", "sep", "cos_plain")}
                                                                      for L, d in dirs.items()}},
              open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
