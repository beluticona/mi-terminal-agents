"""Turn a stored trajectory into token ids plus the positions we read ``h_t`` at.

Every model is run over the *same* token sequence, rendered once with one
reference tokenizer (by default TMax-4B's), so positions are identical across
models (replayed trajectories, Section 3.1 of the paper).

Two positions per action, both before the environment has run it:

* ``action_end``  — the last token of the assistant turn before the end-of-turn
  marker, i.e. the end of the complete tool call. This is the default ``h_t``.
* ``command_end`` — the last token of the command string itself.

Re-rendering through the chat template is not guaranteed to reproduce the
policy's sampled tokens byte for byte (the server parsed its tool call into
JSON). That is acceptable here: the probe compares models on identical inputs,
and the inputs are what the template would feed any of them.
"""

from __future__ import annotations

import bisect
import copy
import json
from dataclasses import dataclass

from .harness import BASH_TOOL

ASSISTANT_HEADER = "<|im_start|>assistant"
END_OF_TURN = "<|im_end|>"
POSITION_KINDS = ("action_end", "command_end")


@dataclass
class StepPositions:
    step: int  # index into the episode's "steps"
    action_end: int
    command_end: int | None


def template_messages(messages: list[dict]) -> list[dict]:
    """Chat templates for Qwen's XML tool format iterate ``arguments|items``, so
    arguments must be a dict rather than the JSON string the API returns."""
    out = copy.deepcopy(messages)
    for m in out:
        for tc in m.get("tool_calls") or []:
            args = tc["function"].get("arguments")
            if isinstance(args, str):
                try:
                    tc["function"]["arguments"] = json.loads(args)
                except json.JSONDecodeError:
                    pass
    return out


def _render(tokenizer, messages: list[dict], generation_prompt: bool) -> str:
    return tokenizer.apply_chat_template(
        messages, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=generation_prompt
    )


def _segment_bounds(tokenizer, msgs: list[dict], i: int) -> tuple[str, int, int] | None:
    """Render through message ``i`` and return (text, segment start, char index of
    the turn's last non-space character before the end-of-turn marker)."""
    text = _render(tokenizer, msgs[: i + 1], generation_prompt=False)
    prefix = _render(tokenizer, msgs[:i], generation_prompt=True)
    if text.startswith(prefix):
        start = len(prefix)
    else:
        start = text.rfind(ASSISTANT_HEADER)
        if start < 0:
            return None
        start += len(ASSISTANT_HEADER)
    eot_markers = [m for m in (END_OF_TURN, getattr(tokenizer, "eos_token", None)) if m]
    ends = [text.find(m, start) for m in eot_markers]
    ends = [e for e in ends if e >= 0]
    end = min(ends) if ends else len(text)
    body = text[start:end].rstrip()
    if not body:
        return None
    return text, start, start + len(body) - 1


def _command_last_char(text: str, start: int, last: int, command: str) -> int | None:
    region = text[start : last + 1]
    for form in (command, json.dumps(command)[1:-1]):
        pos = region.rfind(form)
        if pos >= 0:
            return start + pos + len(form) - 1
    return None


def _char_to_token(ends: list[int], c: int) -> int:
    return bisect.bisect_right(ends, c)


def labelled_steps(episode: dict) -> list[int]:
    """Steps that carry an outcome: a command ran, and it was not the submission."""
    return [k for k, s in enumerate(episode["steps"]) if s.get("exit_code") is not None and not s.get("submit")]


def render_episode(tokenizer, episode: dict, max_tokens: int | None = None) -> tuple[list[int], list[StepPositions], dict]:
    """Token ids for the whole episode, and positions for its labelled steps."""
    msgs = template_messages(episode["messages"])
    wanted = labelled_steps(episode)
    stats = {"unaligned": 0, "truncated": 0}
    if not wanted:
        return [], [], stats

    last_msg = max(episode["steps"][k]["msg_index"] for k in wanted)
    full = _render(tokenizer, msgs[: last_msg + 1], generation_prompt=False)

    chars: list[tuple[int, int, int | None]] = []
    for k in wanted:
        step = episode["steps"][k]
        bounds = _segment_bounds(tokenizer, msgs, step["msg_index"])
        if bounds is None or not full.startswith(bounds[0]):
            stats["unaligned"] += 1
            continue
        text, start, last = bounds
        chars.append((k, last, _command_last_char(text, start, last, step["command"])))

    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    ends = [e for _, e in enc["offset_mapping"]]
    # bisect needs ends non-decreasing; zero-width tokens can report (0, 0).
    for t in range(1, len(ends)):
        ends[t] = max(ends[t], ends[t - 1])

    positions = []
    for k, last, cmd_last in chars:
        a = _char_to_token(ends, last)
        c = _char_to_token(ends, cmd_last) if cmd_last is not None else None
        if max_tokens is not None and a >= max_tokens:
            stats["truncated"] += 1
            continue
        positions.append(StepPositions(k, a, c))
    if max_tokens is not None:
        ids = ids[:max_tokens]
    return ids, positions, stats


def render_action_only(tokenizer, episode: dict, k: int) -> tuple[list[int], StepPositions] | None:
    """The assistant turn for step ``k`` on its own, with no history: the input
    for the command-tokens-only baseline."""
    msgs = template_messages(episode["messages"])
    step = episode["steps"][k]
    bounds = _segment_bounds(tokenizer, msgs, step["msg_index"])
    if bounds is None:
        return None
    text, start, last = bounds
    header = text.rfind(ASSISTANT_HEADER, 0, start + 1)
    origin = header if header >= 0 else start
    snippet = text[origin : last + 1]
    cmd_last = _command_last_char(text, start, last, step["command"])
    enc = tokenizer(snippet, add_special_tokens=False, return_offsets_mapping=True)
    ends = [e for _, e in enc["offset_mapping"]]
    for t in range(1, len(ends)):
        ends[t] = max(ends[t], ends[t - 1])
    a = _char_to_token(ends, last - origin)
    c = _char_to_token(ends, cmd_last - origin) if cmd_last is not None else None
    return list(enc["input_ids"]), StepPositions(k, a, c)
