"""Teacher-force one model over the shared trajectories and save ``h_t`` per layer.

One forward pass per episode: because the model is causal, the hidden state at
an action's last token depends only on the tokens up to it, so a single pass
over the whole episode yields ``h_t`` for every step at once. Forward hooks
copy out only the requested positions, so memory stays flat in sequence length.

Output directory::

    acts.npy     float16 [N, L+1, d]  — embeddings, then the residual stream after
                                        each decoder block (before the final norm)
    index.jsonl  one row per N: episode_id, task_id, step, positions, exit_code, ...
    meta.json    model, revision, tokenizer, position kind, shapes

Run it once per checkpoint against the same rollouts and tokenizer:

    python -m mi_terminal.extract --rollouts runs/rollouts.jsonl \
        --model models/allenai--tmax-4b/main --tokenizer models/allenai--tmax-4b/main \
        --out runs/acts/tmax-4b@main
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from . import positions as P


def load_model(path: str, dtype: torch.dtype, device: str):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    except (ValueError, KeyError):
        # Qwen 3.5 checkpoints may be registered only as image-text models.
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype)
    # Trainer exports can declare float32 in nested configs, which survives the
    # dtype argument and doubles attention memory: cast everything.
    return model.to(device=device, dtype=dtype).eval(), config


def decoder_layers(model) -> torch.nn.ModuleList:
    """The longest ``*.layers`` ModuleList: the text decoder stack."""
    best = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and name.split(".")[-1] == "layers":
            if "vision" in name or "visual" in name:
                continue
            if best is None or len(module) > len(best):
                best = module
    if best is None:
        raise RuntimeError("could not find the decoder layer stack")
    return best


class Capture:
    """Hooks that copy the hidden state at ``self.positions`` from each layer."""

    def __init__(self, model):
        self.positions: torch.Tensor | None = None
        self.out: list[torch.Tensor | None] = []
        layers = decoder_layers(model)
        self.num_layers = len(layers)
        self.handles = [model.get_input_embeddings().register_forward_hook(self._hook(0))]
        for i, layer in enumerate(layers):
            self.handles.append(layer.register_forward_hook(self._hook(i + 1)))

    def _hook(self, slot: int):
        def fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self.out[slot] = hidden[0, self.positions].detach().to("cpu", torch.float16)

        return fn

    @torch.no_grad()
    def run(self, model, input_ids: list[int], positions: list[int]) -> np.ndarray:
        device = next(model.parameters()).device
        self.positions = torch.tensor(positions, device=device)
        self.out = [None] * (self.num_layers + 1)
        # Nothing after the last wanted position can affect it, so stop there, and
        # ask for one position of logits instead of [T, vocab].
        ids = torch.tensor([input_ids[: max(positions) + 1]], device=device)
        try:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(input_ids=ids, use_cache=False)
        if any(o is None for o in self.out):
            raise RuntimeError("a layer hook did not fire")
        return torch.stack(self.out, dim=1).numpy()  # [n_pos, L+1, d]

    def remove(self):
        for h in self.handles:
            h.remove()


def check_tokenizer(model_path: str, reference, allow: bool) -> str:
    """Refuse to read a model with someone else's token ids.

    Every model is teacher-forced over ids rendered with one reference tokenizer,
    which is only meaningful while they share a vocabulary. When they do not, the
    forward pass still succeeds and every activation is simply read off the wrong
    tokens, so this has to be caught here rather than noticed in the results.
    """
    from transformers import AutoTokenizer

    try:
        own = AutoTokenizer.from_pretrained(model_path)
    except Exception as exc:  # no tokenizer shipped with the checkpoint
        return f"unchecked ({type(exc).__name__})"
    if own.get_vocab() == reference.get_vocab():
        return "match"
    detail = (f"tokenizer mismatch: {model_path} has {len(own.get_vocab())} tokens, the "
              f"reference has {len(reference.get_vocab())}" if len(own.get_vocab()) != len(reference.get_vocab())
              else f"tokenizer mismatch: {model_path} has the same vocabulary size but different ids")
    if not allow:
        raise SystemExit(detail + "\nRows would not be comparable. Pass --allow-tokenizer-mismatch to override.")
    return "mismatch (allowed)"


def iter_episodes(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def plan(tokenizer, rollouts: str, kind: str, context: str, max_tokens: int):
    """Tokenise everything first so the output array can be preallocated."""
    items = []  # (input_ids, positions, rows)
    stats = {"episodes": 0, "unaligned": 0, "truncated": 0, "no_command_pos": 0}
    for ep in iter_episodes(rollouts):
        stats["episodes"] += 1
        if context == "full":
            ids, steps, s = P.render_episode(tokenizer, ep, max_tokens)
            stats["unaligned"] += s["unaligned"]
            stats["truncated"] += s["truncated"]
            groups = [(ids, steps)] if steps else []
        else:
            groups = []
            for k in P.labelled_steps(ep):
                r = P.render_action_only(tokenizer, ep, k)
                if r is None:
                    stats["unaligned"] += 1
                else:
                    groups.append((r[0], [r[1]]))
        for ids, steps in groups:
            keep, rows = [], []
            for sp in steps:
                pos = getattr(sp, kind)
                if pos is None:
                    stats["no_command_pos"] += 1
                    continue
                s = ep["steps"][sp.step]
                keep.append(pos)
                rows.append({
                    "episode_id": ep["episode_id"], "task_id": ep["task_id"], "step": sp.step,
                    "position": pos, "action_end": sp.action_end, "command_end": sp.command_end,
                    "command": s["command"], "exit_code": s["exit_code"], "timed_out": s["timed_out"],
                    "stderr_nonempty": s["stderr_nonempty"], "infra_error": s.get("infra_error", False),
                    "episode_reward": ep.get("reward"),
                })
            if keep:
                items.append((ids, keep, rows))
    return items, stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollouts", required=True)
    p.add_argument("--model", required=True, help="local checkpoint directory")
    p.add_argument("--tokenizer", required=True, help="reference tokenizer, the same for every model")
    p.add_argument("--out", required=True)
    p.add_argument("--position", choices=P.POSITION_KINDS, default="action_end")
    p.add_argument("--context", choices=("full", "action_only"), default="full",
                   help="action_only: the command-tokens-only baseline, no history")
    p.add_argument("--max-tokens", type=int, default=32768, help="truncate episodes; later steps are dropped")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--label", default="", help="free-form model tag stored in meta.json")
    p.add_argument("--allow-tokenizer-mismatch", action="store_true",
                   help="extract even if the checkpoint does not share the reference vocabulary")
    args = p.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer_check = check_tokenizer(args.model, tokenizer, args.allow_tokenizer_mismatch)
    print(f"tokenizer vs reference: {tokenizer_check}", flush=True)
    items, stats = plan(tokenizer, args.rollouts, args.position, args.context, args.max_tokens)
    n = sum(len(k) for _, k, _ in items)
    print(json.dumps({**stats, "rows": n, "forward_passes": len(items)}), flush=True)
    if n == 0:
        raise SystemExit("nothing to extract")

    model, config = load_model(args.model, getattr(torch, args.dtype), args.device)
    cap = Capture(model)
    hidden = model.get_input_embeddings().embedding_dim
    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "acts.npy.partial")
    acts = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, cap.num_layers + 1, hidden))

    t0, row = time.time(), 0
    with open(os.path.join(args.out, "index.jsonl"), "w", encoding="utf-8") as idx:
        for i, (ids, keep, rows) in enumerate(items):
            acts[row : row + len(keep)] = cap.run(model, ids, keep)
            for r in rows:
                idx.write(json.dumps(r) + "\n")
            row += len(keep)
            if (i + 1) % 25 == 0 or i + 1 == len(items):
                print(f"{i + 1}/{len(items)} passes, {row}/{n} rows, {time.time() - t0:.0f}s", flush=True)
    acts.flush()
    del acts
    os.replace(tmp, os.path.join(args.out, "acts.npy"))
    cap.remove()

    meta = {
        "model": os.path.abspath(args.model), "label": args.label, "tokenizer": os.path.abspath(args.tokenizer),
        "rollouts": os.path.abspath(args.rollouts), "position": args.position, "context": args.context,
        "max_tokens": args.max_tokens, "dtype": args.dtype, "rows": n, "num_layers": cap.num_layers,
        "hidden_size": hidden, "model_type": getattr(config, "model_type", None), "tokenizer_check": tokenizer_check, **stats,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
