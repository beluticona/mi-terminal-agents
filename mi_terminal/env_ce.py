"""Cross-entropy of one checkpoint on the environment's tokens of shared trajectories.

ECHO adds ``L_env``, a next-token loss on the tool outputs, to the policy loss, so
its first measurable effect should be a lower cross-entropy on tool-output
tokens than the matched GRPO arm. This teacher-forces a checkpoint over the same
rollouts (rendered with the reference tokenizer, as ``extract`` does) and records
the summed cross-entropy per message:

* ``env``     — the content of each tool message (the observation itself, not the
                template's ``<tool_response>`` wrapper);
* ``action``  — the assistant turns, as a control: how far the checkpoint has moved
                away from the policy that wrote the trajectories.

Each env token is also put in one part, by the character it starts on, so a drop in
``env`` can be traced to the harness's own text or to what the environment said
(``harness.format_observation`` writes ``<output>\n\n(exit_code=N)``):

* ``output``      — the command's output (the content the world model must predict);
* ``no_output``   — the fixed ``(no output)`` placeholder;
* ``exit_wrap``   — the fixed ``\n\n(exit_code=`` … ``)`` wrapper;
* ``exit_value``  — the exit code's digits (the outcome itself);
* ``feedback``    — harness messages after a malformed call (no exit code).

The rollouts come from another policy and from held-out tasks, so this measures
world modelling on unseen transitions, not on the arm's own training data.

    python -m mi_terminal.env_ce run --rollouts runs/rollouts.jsonl \\
        --model <checkpoint> --tokenizer models/allenai--tmax-4b/main --out runs/envce/<tag>
    python -m mi_terminal.env_ce compare --runs runs/envce/* --base Qwen3.5-2B \\
        --out runs/envce/compare.csv
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import re
import time

import numpy as np

from . import positions as P


def _token_ends(enc) -> list[int]:
    ends = [e for _, e in enc["offset_mapping"]]
    for t in range(1, len(ends)):
        ends[t] = max(ends[t], ends[t - 1])
    return ends


_EXIT = re.compile(r"\n\n\(exit_code=(-?\d+)\)\s*$")
PARTS = ("output", "no_output", "exit_wrap", "exit_value", "feedback")


def env_parts(content: str) -> list[tuple[int, str]]:
    """``[(first char, part)]`` boundaries of a tool message, in order (see PARTS)."""
    m = _EXIT.search(content)
    if m is None:
        return [(0, "feedback")]
    body = content[: m.start()]
    out = [(0, "no_output" if body.strip() == "(no output)" else "output")] if body else []
    return out + [(m.start(), "exit_wrap"), (m.start(1), "exit_value"), (m.end(1), "exit_wrap")]


def render_spans(tokenizer, episode: dict, max_tokens: int | None = None):
    """Token ids for the whole episode and, per message, the token indices to score.

    Returns ``(ids, spans, stats)`` with ``spans`` a list of dicts: ``kind``
    (env/action), ``msg_index``, ``step`` (the step whose command produced or
    is this message, or None) and ``first``/``last`` token indices (inclusive);
    env spans also carry ``parts``, the part (see PARTS) of each scored token.
    """
    msgs = P.template_messages(episode["messages"])
    stats = {"unaligned": 0, "truncated": 0, "cut_malformed": 0}
    # The chat template needs tool-call arguments as a mapping; a call whose
    # arguments were not valid JSON cannot be rendered, so stop before it.
    for i, m in enumerate(msgs):
        if any(not isinstance(tc["function"].get("arguments"), dict) for tc in m.get("tool_calls") or []):
            msgs = msgs[:i]
            stats["cut_malformed"] = 1
            break
    if not msgs:
        return [], [], stats
    full = P._render(tokenizer, msgs, generation_prompt=False)
    by_msg = {s["msg_index"]: k for k, s in enumerate(episode.get("steps", []))}

    chars = []  # (kind, msg_index, step, first char, last char)
    cursor = 0
    for i, m in enumerate(msgs):
        if m["role"] == "tool":
            content = m.get("content") or ""
            if not content.strip():
                continue
            at = full.find(content, cursor)
            if at < 0:
                stats["unaligned"] += 1
                continue
            # The tool message answers the assistant message right before it.
            chars.append(("env", i, by_msg.get(i - 1), at, at + len(content) - 1,
                          [(at + c, part) for c, part in env_parts(content)]))
            cursor = at + len(content)
        elif m["role"] == "assistant":
            bounds = P._segment_bounds(tokenizer, msgs, i)
            if bounds is None or not full.startswith(bounds[0]):
                stats["unaligned"] += 1
                continue
            _, start, last = bounds
            chars.append(("action", i, by_msg.get(i), start, last, None))
            cursor = max(cursor, last + 1)

    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    starts = [s for s, _ in enc["offset_mapping"]]
    ends = _token_ends(enc)
    spans = []
    for kind, i, step, a, b, bounds in chars:
        # Tokens whose text lies inside [a, b]: from the first token ending after a
        # to the last token ending at or before b + 1 (end offsets are exclusive).
        first = bisect.bisect_right(ends, a)
        last = bisect.bisect_right(ends, b + 1) - 1
        if first < len(starts) and starts[first] < a:
            first += 1  # a token straddling the boundary belongs to the wrapper
        if first == 0:
            first = 1  # the first token has no prediction
        if last < first:
            continue
        if max_tokens is not None and last >= max_tokens:
            stats["truncated"] += 1
            continue
        span = {"kind": kind, "msg_index": i, "step": step, "first": first, "last": last}
        if bounds:
            cuts = [c for c, _ in bounds]
            span["parts"] = [bounds[max(bisect.bisect_right(cuts, starts[t]) - 1, 0)][1]
                             for t in range(first, last + 1)]
        spans.append(span)
    if max_tokens is not None:
        ids = ids[:max_tokens]
    return ids, spans, stats


def final_norm(model):
    """The norm after the text decoder stack, whose output feeds the LM head."""
    import torch

    best, best_name = None, None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and name.split(".")[-1] == "layers":
            if "vision" in name or "visual" in name:
                continue
            if best is None or len(module) > len(best):
                best, best_name = module, name
    if best is None:
        raise RuntimeError("could not find the decoder layer stack")
    parent = best_name.rsplit(".", 1)[0]
    return model.get_submodule(f"{parent}.norm" if parent != best_name else "norm")


class Scorer:
    """One forward pass per episode; cross-entropy only at the scored tokens."""

    def __init__(self, model, chunk: int = 2048):
        self.model, self.chunk = model, chunk
        self.hidden = None
        self.head = model.get_output_embeddings()
        self.handle = final_norm(model).register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.hidden = (output[0] if isinstance(output, tuple) else output)[0]

    def run(self, ids: list[int], spans: list[dict]) -> list[tuple[float, dict]]:
        """Per span: summed cross-entropy and, for spans with ``parts``, {part: [sum, tokens]}."""
        import torch
        import torch.nn.functional as F

        device = next(self.model.parameters()).device
        end = max(s["last"] for s in spans) + 1
        x = torch.tensor([ids[:end]], device=device)
        with torch.no_grad():
            try:
                self.model(input_ids=x, use_cache=False, logits_to_keep=1)
            except TypeError:
                self.model(input_ids=x, use_cache=False)
            targets = torch.cat([torch.arange(s["first"], s["last"] + 1, device=device) for s in spans])
            nll = torch.empty(len(targets), device=device, dtype=torch.float32)
            for c in range(0, len(targets), self.chunk):
                t = targets[c : c + self.chunk]
                logits = self.head(self.hidden[t - 1]).float()
                nll[c : c + self.chunk] = F.cross_entropy(logits, x[0, t], reduction="none")
        self.hidden = None
        nll = nll.cpu().numpy()
        out, k = [], 0
        for s in spans:
            n = s["last"] - s["first"] + 1
            parts = {}
            for part, v in zip(s.get("parts") or [], nll[k : k + n]):
                acc = parts.setdefault(part, [0.0, 0])
                acc[0] += float(v)
                acc[1] += 1
            out.append((float(nll[k : k + n].sum()), parts))
            k += n
        return out

    def remove(self):
        self.handle.remove()


def cmd_run(args) -> None:
    import torch
    from transformers import AutoTokenizer

    from .extract import check_tokenizer, iter_episodes, load_model

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer_check = check_tokenizer(args.model, tokenizer, args.allow_tokenizer_mismatch)
    print(f"tokenizer vs reference: {tokenizer_check}", flush=True)
    items, stats = [], {"episodes": 0, "unaligned": 0, "truncated": 0, "cut_malformed": 0}
    for ep in iter_episodes(args.rollouts):
        stats["episodes"] += 1
        ids, spans, s = render_spans(tokenizer, ep, args.max_tokens)
        stats["unaligned"] += s["unaligned"]
        stats["truncated"] += s["truncated"]
        stats["cut_malformed"] += s["cut_malformed"]
        if spans:
            items.append((ep, ids, spans))
    print(json.dumps({**stats, "scored_episodes": len(items)}), flush=True)
    if not items:
        raise SystemExit("nothing to score")

    model, config = load_model(args.model, getattr(torch, args.dtype), args.device)
    scorer = Scorer(model)
    os.makedirs(args.out, exist_ok=True)
    totals = {"env": [0.0, 0], "action": [0.0, 0]}
    t0 = time.time()
    tmp = os.path.join(args.out, "spans.jsonl.partial")
    with open(tmp, "w", encoding="utf-8") as f:
        for i, (ep, ids, spans) in enumerate(items):
            for s, (ce, parts) in zip(spans, scorer.run(ids, spans)):
                n = s["last"] - s["first"] + 1
                step = ep["steps"][s["step"]] if s["step"] is not None else {}
                f.write(json.dumps({
                    "episode_id": ep["episode_id"], "task_id": ep["task_id"], "kind": s["kind"],
                    "msg_index": s["msg_index"], "step": s["step"], "tokens": n, "ce_sum": ce,
                    "exit_code": step.get("exit_code"), "episode_reward": ep.get("reward"),
                    **({"parts": parts} if parts else {}),
                }) + "\n")
                totals[s["kind"]][0] += ce
                totals[s["kind"]][1] += n
            if (i + 1) % 50 == 0 or i + 1 == len(items):
                print(f"{i + 1}/{len(items)} episodes, {time.time() - t0:.0f}s", flush=True)
    os.replace(tmp, os.path.join(args.out, "spans.jsonl"))
    scorer.remove()
    summary = {
        "model": os.path.abspath(args.model), "label": args.label, "rollouts": os.path.abspath(args.rollouts),
        "tokenizer": os.path.abspath(args.tokenizer), "tokenizer_check": tokenizer_check,
        "max_tokens": args.max_tokens, "dtype": args.dtype, **stats, "scored_episodes": len(items),
        **{f"{k}_ce": (v[0] / v[1] if v[1] else None) for k, v in totals.items()},
        **{f"{k}_tokens": v[1] for k, v in totals.items()},
        "seconds": round(time.time() - t0),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("env_ce", "action_ce", "env_tokens", "action_tokens")}))


def load_spans(run_dir: str) -> dict:
    """{(episode_id, kind, msg_index): (task_id, tokens, ce_sum, exit_code, parts or None)}"""
    out = {}
    with open(os.path.join(run_dir, "spans.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["episode_id"], r["kind"], r["msg_index"])] = (r["task_id"], r["tokens"], r["ce_sum"], r["exit_code"],
                                                                 r.get("parts"))
    return out


def compare(runs: list[str], base: str, boot: int = 2000, seed: int = 0) -> list[dict]:
    """Token-weighted cross-entropy per run on the spans every run scored, and the
    difference from the base run with a task-bootstrap 95% interval."""
    data = {os.path.basename(r.rstrip("/")): load_spans(r) for r in runs}
    names = sorted(data)
    base_name = next(n for n in names if base in n)
    shared = set.intersection(*(set(d) for d in data.values()))
    rng = np.random.default_rng(seed)
    rows = []
    whole = lambda v: (v[1], v[2])  # noqa: E731
    subsets = {"env": (lambda k, v: k[1] == "env", whole),
               "env_exit0": (lambda k, v: k[1] == "env" and v[3] == 0, whole),
               "env_exit_nonzero": (lambda k, v: k[1] == "env" and v[3] not in (0, None), whole),
               "action": (lambda k, v: k[1] == "action", whole)}
    # Per-part subsets only when every run recorded parts.
    if all(v[4] is not None for d in data.values() for k, v in d.items() if k[1] == "env"):
        for part in PARTS:
            subsets[f"env:{part}"] = (lambda k, v, p=part: k[1] == "env" and p in v[4],
                                      lambda v, p=part: (v[4][p][1], v[4][p][0]))
    for subset, (keep, get) in subsets.items():
        keys = [k for k in shared if keep(k, data[base_name][k])]
        if not keys:
            continue
        tasks = sorted({data[base_name][k][0] for k in keys})
        t_index = {t: j for j, t in enumerate(tasks)}
        tid = np.array([t_index[data[base_name][k][0]] for k in keys])
        tok = np.array([get(data[base_name][k])[0] for k in keys], dtype=float)
        tok_t = np.bincount(tid, weights=tok, minlength=len(tasks))
        ce_t = {n: np.bincount(tid, weights=[get(data[n][k])[1] for k in keys], minlength=len(tasks)) for n in names}
        draws = rng.integers(0, len(tasks), size=(boot, len(tasks)))
        w = np.stack([np.bincount(d, minlength=len(tasks)) for d in draws])  # [boot, tasks]
        denom = w @ tok_t
        base_b = (w @ ce_t[base_name]) / denom
        for n in names:
            mean = ce_t[n].sum() / tok_t.sum()
            diff_b = (w @ ce_t[n]) / denom - base_b
            rows.append({"subset": subset, "run": n, "spans": len(keys), "tasks": len(tasks), "tokens": int(tok.sum()),
                         "ce": round(mean, 4), "diff_vs_base": round(mean - ce_t[base_name].sum() / tok_t.sum(), 4),
                         "ci_lo": round(float(np.percentile(diff_b, 2.5)), 4),
                         "ci_hi": round(float(np.percentile(diff_b, 97.5)), 4)})
    return rows


def cmd_compare(args) -> None:
    rows = compare(args.runs, args.base, args.boot)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['subset']:17s} {r['run']:28s} ce {r['ce']:.4f}  diff {r['diff_vs_base']:+.4f} "
              f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--rollouts", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", required=True, help="reference tokenizer, the same for every model")
    r.add_argument("--out", required=True)
    r.add_argument("--max-tokens", type=int, default=32768)
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--device", default=None)
    r.add_argument("--label", default="")
    r.add_argument("--allow-tokenizer-mismatch", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--base", required=True, help="substring naming the base run")
    c.add_argument("--out", required=True)
    c.add_argument("--boot", type=int, default=2000)
    args = p.parse_args(argv)
    if args.cmd == "run":
        if args.device is None:
            import torch

            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        cmd_run(args)
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
