"""The TMax agent harness, reproduced so our rollouts match what TMax was trained on.

TMax-4B was RL-trained in open-instruct's ``swerl_vanillux_sandbox`` environment
(hamishivi/tmax, ``training/open-instruct/open_instruct/environments/``). The
prompts, the single ``bash`` tool, the persistent-shell wrapper, the observation
truncation and the ``(exit_code=N)`` suffix below are copied from there
(Apache-2.0; the prompts are in turn vendored from mini-swe-agent, MIT).

Standard library only: this module is imported by the rollout driver, which runs
on the host Python next to ``apptainer`` rather than inside a container.
"""

from __future__ import annotations

import json
import shlex

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

SYSTEM_PROMPT = """\
You are a helpful assistant that can interact with a computer.

Your response must include a THOUGHT section before your action where you
explain your reasoning. After the THOUGHT, you must call the `bash` tool
with EXACTLY ONE bash command (multiple commands chained with `&&` or `||`
count as a single action).

Failure to follow these rules — calling no tool, calling a tool other than
`bash`, or omitting the THOUGHT — will cause your response to be rejected.
"""

INSTANCE_TEMPLATE = """\
Please solve this task:

{{task}}

You can execute bash commands and edit files (with `sed`, `cat > file << 'EOF'`,
etc.) to implement the necessary changes.

## Recommended Workflow

This workflow should be done step-by-step so that you can iterate on your
changes and any possible problems.

1. Analyze the codebase / environment by finding and reading relevant files.
2. If applicable, create a script to reproduce the issue or expected behaviour.
3. Implement the change(s) by editing the source code or environment state.
4. Verify your fix works by running your script (or relevant test) again.
5. Test edge cases to ensure your fix is robust.
6. Submit your changes and finish your work by issuing the following command:
   `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
   Do not combine it with any other command. After this command, you cannot
   continue working on this task.

## Important Rules

1. Every response must contain exactly one tool call to `bash`.
2. Directory and environment-variable changes ARE persistent across calls
   in this harness — you can `cd` and `export` and subsequent commands will
   see the change. (This differs from upstream mini-swe-agent's subshell
   model; treat the shell as a long-running login shell.)
3. Long-running commands: wrap with `timeout`, e.g. `timeout 30 <command>`.
4. Interactive commands are not possible. Use `yes`/`no` piping or
   non-interactive flags as appropriate.
5. Output may be truncated. Use `head`, `tail`, `grep`, `sed -n 'A,Bp'`,
   etc. to filter large outputs.

## Useful command examples

### Create a new file:
`cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF`

### Edit files with sed:
`sed -i 's/old_string/new_string/g' filename.py`        # all occurrences
`sed -i '1s/old_string/new_string/' filename.py`         # first on line 1
`sed -i '1,10s/old_string/new_string/g' filename.py`     # lines 1-10

### View file content:
`nl -ba filename.py | sed -n '10,20p'`
"""

FORMAT_ERROR_TEMPLATE = """\
Format error: {{error}}

Please always provide EXACTLY ONE call to the `bash` tool. If you want to
end the task, please issue the command `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
via the `bash` tool, with no other content in the command.
"""

OBS_MAX_CHARS = 10000
OBS_HEAD_CHARS = 5000
OBS_TAIL_CHARS = 5000
OBS_TOO_LONG_HINT = """\
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a
smaller number of lines selectively. If you're using grep or find and it
produced too much output, you can use a more selective search pattern.
If you really need to see something from the full command's output, you
can redirect output to a file and then search in that file.
"""

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a bash command in a persistent shell. "
            "Working directory and environment variables are preserved between calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute."}},
            "required": ["command"],
        },
    },
}

# Per-command timeout used in TMax training (Table 13: "Bash tool timeout 120 s").
COMMAND_TIMEOUT_S = 120
# "Max tool/env steps 64" in TMax training.
MAX_STEPS = 64

# The persistent shell is emulated, as in TMax, by a wrapper that restores cwd and
# exported variables before each command and saves them afterwards.
WRAPPER_NAME = ".mit_bash_wrapper.sh"
CWD_NAME = ".mit_cwd"
ENV_NAME = ".mit_env"


def wrapper_script(state_dir: str, default_cwd: str) -> str:
    cwd_file = shlex.quote(f"{state_dir}/{CWD_NAME}")
    env_file = shlex.quote(f"{state_dir}/{ENV_NAME}")
    return f"""#!/bin/bash
set -a
source {env_file} 2>/dev/null || true
set +a
_cwd="$(cat {cwd_file} 2>/dev/null || echo {shlex.quote(default_cwd)})"
cd "$_cwd" 2>/dev/null || cd {shlex.quote(default_cwd)} || exit 1
eval "$1"
_exit_code=$?
export -p > {env_file}
pwd > {cwd_file}
exit $_exit_code
"""


def render_instance(task: str) -> str:
    return INSTANCE_TEMPLATE.replace("{{task}}", task)


def format_error_message(error: str) -> str:
    return FORMAT_ERROR_TEMPLATE.replace("{{error}}", error)


def truncate_observation(output: str) -> str:
    """mini-swe-agent's head/tail truncation, as applied by the TMax environment."""
    if len(output) <= OBS_MAX_CHARS:
        return output
    elided = len(output) - OBS_HEAD_CHARS - OBS_TAIL_CHARS
    return (
        f"{OBS_TOO_LONG_HINT}\n\n"
        f"---- HEAD ({OBS_HEAD_CHARS} chars) ----\n"
        f"{output[:OBS_HEAD_CHARS]}\n"
        f"---- {elided} chars elided ----\n"
        f"---- TAIL ({OBS_TAIL_CHARS} chars) ----\n"
        f"{output[-OBS_TAIL_CHARS:]}"
    )


def format_observation(stdout: str, stderr: str, exit_code: int) -> str:
    output = stdout or ""
    if stderr:
        output += f"\n{stderr}" if output else stderr
    truncated = truncate_observation(output) if output else "(no output)"
    return f"{truncated}\n\n(exit_code={exit_code})"


def parse_bash_call(tool_calls: list[dict] | None) -> tuple[str | None, str | None]:
    """Return ``(command, None)`` for a valid action, or ``(None, error)`` otherwise.

    ``tool_calls`` is the OpenAI-format list a vLLM server returns. Anything other
    than exactly one ``bash`` call with a non-empty ``command`` is a format error.
    """
    if not tool_calls:
        return None, "Your last response did not include a valid `bash` tool call."
    if len(tool_calls) > 1:
        return None, f"Your last response included {len(tool_calls)} tool calls; exactly one is allowed."
    fn = tool_calls[0].get("function") or {}
    if fn.get("name") != "bash":
        return None, f"Unknown tool '{fn.get('name')}'. The only available tool is `bash`."
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None, "The `bash` tool call arguments were not valid JSON."
    command = args.get("command") if isinstance(args, dict) else None
    if not isinstance(command, str) or not command:
        return None, "'command' parameter is required."
    return command, None
