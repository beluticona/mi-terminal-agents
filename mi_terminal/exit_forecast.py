"""Forecast vs read: can the model name a command's exit code before seeing its output?

``env_ce`` scores the exit code after the command's output, so a model can read the
code off the error text (K2). Here every sampled command is scored twice, with the real
history up to and including the command:

* ``read``:     the tool reply as it was (output, then ``(exit_code=N)``);
* ``forecast``: the reply replaced by ``(exit_code=N)`` alone, so nothing of this
                command's output is visible.

Per command: CE of the code's digits, P(true code), and P(first digit = "0"), i.e. the
model's own probability that the command succeeded. From the last, AUC for "the command
failed" is comparable with the probe AUC read from the hidden state before execution.

Sample: every failing command and an equal number of succeeding ones (seeded), from
the shared rollouts (messages format, as ``env_ce``).

    python -m mi_terminal.exit_forecast --rollouts runs/endless-heldout/rollouts.jsonl \\
        --model <checkpoint> --tokenizer <reference tokenizer> --out runs/exit_forecast/<tag>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time

_EXIT = re.compile(r"\n\n\(exit_code=(-?\d+)\)\s*$")


def cases(episodes: list[dict], seed: int, max_per_class: int) -> list[tuple[dict, int, str]]:
    """(episode, tool message index, exit code string): all failures + as many successes."""
    fails, oks = [], []
    for ep in episodes:
        for i, m in enumerate(ep["messages"]):
            if m["role"] != "tool":
                continue
            mm = _EXIT.search(m.get("content") or "")
            if mm:
                (oks if mm.group(1) == "0" else fails).append((ep, i, mm.group(1)))
    rng = random.Random(seed)
    rng.shuffle(fails)
    rng.shuffle(oks)
    n = min(len(fails), max_per_class)
    return fails[:n] + oks[:n]


def main(argv: list[str] | None = None) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from mi_terminal import positions as P
    from mi_terminal.extract import check_tokenizer, iter_episodes, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-class", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=32768)
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    print("tokenizer vs reference:", check_tokenizer(args.model, tok, True), flush=True)
    episodes = list(iter_episodes(args.rollouts))
    todo = cases(episodes, args.seed, args.max_per_class)
    print(f"{len(todo)} commands ({sum(c != '0' for _, _, c in todo)} failing)", flush=True)
    model, _ = load_model(args.model, torch.bfloat16, "cuda")
    zero = tok.encode("0", add_special_tokens=False)
    assert len(zero) == 1, "digits are expected to be single tokens"
    zero = zero[0]
    os.makedirs(args.out, exist_ok=True)
    t0, skipped = time.time(), 0
    tmp = os.path.join(args.out, "commands.jsonl.partial")
    with open(tmp, "w") as f:
        for n, (ep, i, code) in enumerate(todo):
            msgs = P.template_messages(ep["messages"][: i + 1])
            if any(not isinstance(tc["function"].get("arguments"), dict)
                   for m in msgs for tc in m.get("tool_calls") or []):
                skipped += 1
                continue
            row = {"episode_id": ep["episode_id"], "task_id": ep["task_id"], "msg_index": i, "exit_code": int(code)}
            for cond in ("read", "forecast"):
                m = dict(msgs[-1])
                if cond == "forecast":
                    m["content"] = f"(exit_code={code})"
                text = P._render(tok, msgs[:-1] + [m], generation_prompt=False)
                at = text.rfind(f"(exit_code={code})")
                prefix = text[: at + len("(exit_code=")]
                ids = tok.encode(prefix, add_special_tokens=False)
                digits = tok.encode(code, add_special_tokens=False)
                if len(ids) + len(digits) > args.max_tokens:
                    skipped += 1
                    break
                x = torch.tensor([ids + digits], device="cuda")
                with torch.no_grad():
                    try:
                        out = model(input_ids=x, use_cache=False, logits_to_keep=len(digits) + 1)
                        logits = out.logits[0, :-1].float()
                    except TypeError:
                        logits = model(input_ids=x, use_cache=False).logits[0, -len(digits) - 1:-1].float()
                logp = F.log_softmax(logits, -1)
                ce = -sum(float(logp[k, d]) for k, d in enumerate(digits))
                row[cond] = {"ce": ce, "p_true": float(torch.exp(torch.tensor(-ce))),
                             "p_zero": float(logp[0, zero].exp())}
            else:
                f.write(json.dumps(row) + "\n")
            if (n + 1) % 200 == 0:
                print(f"{n + 1}/{len(todo)} commands, {time.time() - t0:.0f}s", flush=True)
    os.replace(tmp, os.path.join(args.out, "commands.jsonl"))
    json.dump({"model": args.model, "label": args.label, "rollouts": args.rollouts, "commands": len(todo),
               "skipped": skipped, "seconds": round(time.time() - t0)},
              open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print("done", skipped, "skipped", flush=True)


if __name__ == "__main__":
    main()
