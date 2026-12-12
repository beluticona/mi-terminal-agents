"""Collect agent trajectories once, for every model to be teacher-forced over later.

The policy is served by vLLM's OpenAI-compatible server exactly as TMax serves it
for evaluation (``--enable-auto-tool-choice --tool-call-parser qwen3_xml``); this
driver plays the environment side. It runs on the host because it has to call
``apptainer`` to start task sandboxes, so it is standard-library only.

One JSON line per episode::

    {"episode_id", "task_id", "image", "policy", "sampling",
     "messages": [...],            # OpenAI chat format, replayable as-is
     "steps": [                    # one per assistant message
        {"msg_index", "command", "exit_code", "timed_out", "stderr_nonempty",
         "output_chars", "submit", "format_error", "infra_error"}],
     "reward", "verifier_output", "finish_reason", "error"}

``infra_error`` marks a step whose command never finished inside the sandbox
(the sandbox failed, not the command); probes should drop those steps.

``exit_code`` is what the environment actually returned for the command, which
is the raw material for the outcome label ``y_t``; probe.py decides how to
binarise it.

    python -m mi_terminal.rollout --index datasets/.../tasks_index.jsonl \
        --base-url http://127.0.0.1:8000 --model tmax-4b --out runs/rollouts.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import shlex
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

from . import harness, tasks
from .sandbox import ApptainerSandbox, Sandbox


class ContextExceeded(Exception):
    pass


@dataclass
class ChatClient:
    base_url: str
    model: str
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 16384
    timeout_s: float = 1800.0
    retries: int = 3

    def complete(self, messages: list[dict]) -> dict:
        """Return the assistant message (``content``, ``tool_calls``) and finish reason."""
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "tools": [harness.BASH_TOOL],
                "tool_choice": "auto",
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
            }
        ).encode("utf-8")
        url = self.base_url.rstrip("/") + "/v1/chat/completions"
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read())
                choice = payload["choices"][0]
                return {"message": choice["message"], "finish_reason": choice.get("finish_reason")}
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                # vLLM answers 400 when the prompt plus max_tokens no longer fits.
                if e.code == 400 and ("context length" in detail or "maximum" in detail):
                    raise ContextExceeded(detail[:500]) from e
                if attempt == self.retries:
                    raise RuntimeError(f"HTTP {e.code}: {detail[:500]}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == self.retries:
                    raise
            time.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")


def _assistant_message(message: dict) -> dict:
    """Keep only what a chat template needs to re-render the turn."""
    out = {"role": "assistant", "content": message.get("content") or ""}
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        out["reasoning_content"] = reasoning
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": (tc.get("function") or {}).get("name"),
                    "arguments": (tc.get("function") or {}).get("arguments"),
                },
            }
            for tc in message["tool_calls"]
        ]
    return out


@dataclass
class Episode:
    task: dict
    instruction: str
    episode_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    messages: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    reward: float | None = None
    verifier_output: str | None = None
    finish_reason: str | None = None
    error: str | None = None


VERIFIER_TAIL_CHARS = 4000


def run_verifier(sandbox: Sandbox, task_dir: str, timeout: int = 600) -> tuple[float, str]:
    """Run the task's tests/test.sh; return the reward and the tail of its output.

    The output is kept because a reward of 0 alone cannot tell a failed task from
    a verifier that never ran (missing pytest, wrong path, timeout).
    """
    sandbox.put_directory(os.path.join(task_dir, "tests"), "/tests")
    run = sandbox.run(f"bash {shlex.quote(sandbox.resolve('/tests/test.sh'))}", timeout=timeout)
    output = f"(exit_code={run.exit_code})\n{run.stdout}{run.stderr}"[-VERIFIER_TAIL_CHARS:]
    result = sandbox.run(f"cat {shlex.quote(sandbox.resolve('/logs/verifier/reward.txt'))}")
    try:
        return max(0.0, min(1.0, float(result.stdout.strip()))), output
    except ValueError:
        return 0.0, output + f"\n(no readable reward.txt: {result.stdout.strip()!r} {result.stderr.strip()!r})"


def run_tests(sandbox: Sandbox, task_dir: str, timeout: int = 600) -> float:
    return run_verifier(sandbox, task_dir, timeout)[0]


def run_episode(client: ChatClient, sandbox: Sandbox, episode: Episode, max_steps: int = harness.MAX_STEPS,
                verify_on_stop: bool = False) -> Episode:
    """``verify_on_stop``: also score episodes that run out of steps or context on
    the task's final state, as the ECHO trainer does (difficulty calibration);
    by default only a submission is verified, as in TMax's evaluation."""
    task = episode.task
    sandbox.start()
    try:
        sandbox.prepare_shell()
        seeds = os.path.join(task["task_dir"], "environment", "seeds")
        if os.path.isdir(seeds):
            sandbox.put_directory(seeds, "/workspace")

        episode.messages = [
            {"role": "system", "content": harness.SYSTEM_PROMPT},
            {"role": "user", "content": harness.render_instance(episode.instruction)},
        ]
        for _ in range(max_steps):
            try:
                reply = client.complete(episode.messages)
            except ContextExceeded:
                episode.finish_reason = "context"
                if verify_on_stop:
                    episode.reward, episode.verifier_output = run_verifier(sandbox, task["task_dir"])
                return episode
            assistant = _assistant_message(reply["message"])
            episode.messages.append(assistant)
            step = {"msg_index": len(episode.messages) - 1, "command": None, "exit_code": None,
                    "timed_out": False, "stderr_nonempty": False, "output_chars": 0,
                    "submit": False, "format_error": False, "infra_error": False}
            episode.steps.append(step)

            command, error = harness.parse_bash_call(assistant.get("tool_calls"))
            if command is None:
                step["format_error"] = True
                feedback = harness.format_error_message(error)
                if assistant.get("tool_calls"):
                    for tc in assistant["tool_calls"]:
                        episode.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": feedback})
                else:
                    episode.messages.append({"role": "user", "content": feedback})
                continue

            step["command"] = command
            result = sandbox.run_agent_command(command)
            step.update(exit_code=result.exit_code, timed_out=result.timed_out, infra_error=result.infra_error,
                        stderr_nonempty=bool(result.stderr.strip()),
                        output_chars=len(result.stdout) + len(result.stderr))
            if harness.SUBMIT_MARKER in result.stdout + result.stderr:
                step["submit"] = True
                episode.reward, episode.verifier_output = run_verifier(sandbox, task["task_dir"])
                episode.finish_reason = "submitted"
                return episode
            observation = harness.format_observation(result.stdout, result.stderr, result.exit_code)
            episode.messages.append(
                {"role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"], "content": observation}
            )
        episode.finish_reason = "max_steps"
        if verify_on_stop:
            episode.reward, episode.verifier_output = run_verifier(sandbox, task["task_dir"])
        return episode
    finally:
        sandbox.close()


def episode_record(ep: Episode, policy: dict, sampling: dict) -> dict:
    return {
        "episode_id": ep.episode_id,
        "task_id": ep.task["task_id"],
        "image": ep.task["image"],
        "policy": policy,
        "sampling": sampling,
        "messages": ep.messages,
        "steps": ep.steps,
        "reward": ep.reward,
        "verifier_output": ep.verifier_output,
        "finish_reason": ep.finish_reason,
        "error": ep.error,
    }


def _done_task_ids(path: str) -> tuple[dict[str, int], int]:
    """Episodes already collected per task, and how many failed records we skip.

    A record with ``error`` set is not a collected episode: the usual cause is the
    server going away mid-run, which fails every episode still in flight and every
    one after it. Counting those as done would let a resume quietly walk past the
    whole tail of the run, so they are retried instead.
    """
    counts: dict[str, int] = {}
    failed = 0
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a killed job
                if rec.get("error"):
                    failed += 1
                    continue
                counts[rec["task_id"]] = counts.get(rec["task_id"], 0) + 1
    return counts, failed


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True, help="tasks_index.jsonl from tasks.py build")
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--policy-repo", default="", help="recorded in the output, e.g. allenai/tmax-4b")
    p.add_argument("--policy-revision", default="")
    p.add_argument("--num-tasks", type=int, default=None, help="random subset of the index")
    p.add_argument("--episodes-per-task", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task-list", default=None, help="file of task ids, one per line; overrides the random sample")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=harness.MAX_STEPS)
    p.add_argument("--verify-on-stop", action="store_true",
                   help="score episodes that hit max steps or context too (calibration)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=16384, help="per turn")
    p.add_argument("--sif-dir", default="images/tasks")
    p.add_argument("--plan-only", action="store_true",
                   help="print how many episodes remain and exit, without contacting the server")
    args = p.parse_args(argv)

    if sys.version_info < (3, 8):
        sys.exit("rollout.py needs Python >= 3.8")

    # One writer per output file. The same rollout may be queued on several GPU
    # types at once; whichever starts second finds the lock held and leaves.
    # The Slurm job takes this lock itself, before vLLM, and says so in the
    # environment; a lock taken here would collide with the one it holds.
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.environ.get("MIT_ROLLOUT_LOCK_HELD") != "1":
        lock = open(args.out + ".lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another rollout is writing {args.out}; nothing to do here")
            print("todo=0")
            return

    entries = tasks.load_index(args.index, args.num_tasks, args.seed, args.task_list)
    done, failed = _done_task_ids(args.out)
    todo = [e for e in entries for i in range(args.episodes_per_task) if i >= done.get(e["task_id"], 0)]
    print(f"{len(entries)} tasks, {sum(done.values())} episodes already in {args.out} "
          f"({failed} failed records ignored), {len(todo)} to run", flush=True)
    if args.plan_only:
        print(f"todo={len(todo)}")
        return

    client = ChatClient(args.base_url, args.model, temperature=args.temperature, max_tokens=args.max_tokens)
    policy = {"served_name": args.model, "repo": args.policy_repo, "revision": args.policy_revision}
    sampling = {"temperature": args.temperature, "top_p": 1.0, "max_tokens": args.max_tokens,
                "max_steps": args.max_steps}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_lock = threading.Lock()
    stats = {"ok": 0, "failed": 0}

    def work(entry: dict) -> None:
        ep = Episode(entry, tasks.load_instruction(entry))
        try:
            run_episode(client, ApptainerSandbox(entry["image"], args.sif_dir), ep, args.max_steps,
                        verify_on_stop=args.verify_on_stop)
        except Exception:
            ep.error = traceback.format_exc(limit=5)
            ep.finish_reason = ep.finish_reason or "error"
        with write_lock, open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(episode_record(ep, policy, sampling)) + "\n")
            stats["failed" if ep.error else "ok"] += 1
            labelled = sum(1 for s in ep.steps if s["exit_code"] is not None and not s["submit"])
            print(f"[{stats['ok'] + stats['failed']}/{len(todo)}] {entry['task_id']} "
                  f"{ep.finish_reason} steps={len(ep.steps)} labelled={labelled} reward={ep.reward}"
                  + (f" ERROR {ep.error.strip().splitlines()[-1]}" if ep.error else ""), flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(work, todo))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
