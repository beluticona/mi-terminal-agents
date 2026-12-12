import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# A cut-down Qwen-style chat template: system + tools, tool calls in Qwen's XML
# format, tool responses wrapped in a user turn. It only has to exercise the
# same structure as the real one; the real one is checked on the cluster.
CHAT_TEMPLATE = (
    "{%- if tools %}<|im_start|>system\n{{ messages[0].content }}\n# Tools\n"
    "{%- for t in tools %}{{ t.function.name }}{%- endfor %}<|im_end|>\n"
    "{%- endif %}"
    "{%- for m in messages %}"
    "{%- if m.role == 'user' %}<|im_start|>user\n{{ m.content }}<|im_end|>\n"
    "{%- elif m.role == 'assistant' %}<|im_start|>assistant\n"
    "{%- if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{%- endif %}"
    "{{ m.content }}"
    "{%- for tc in m.tool_calls or [] %}\n<tool_call>\n<function={{ tc.function.name }}>\n"
    "{%- for k, v in tc.function.arguments|items %}\n<parameter={{ k }}>\n{{ v }}\n</parameter>{%- endfor %}"
    "\n</function>\n</tool_call>{%- endfor %}<|im_end|>\n"
    "{%- elif m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n</tool_response><|im_end|>\n"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
)


@pytest.fixture(scope="session")
def tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from tokenizers import models, pre_tokenizers, trainers, decoders

    tok = tokenizers.Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    special = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    corpus = ["cat result.txt ls -la echo hello world false true exit code tool_call function parameter "
              "command bash THOUGHT I will check the file assistant user system tool_response think"] * 50
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=special,
                                                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>",
                                                pad_token="<|endoftext|>")
    fast.chat_template = CHAT_TEMPLATE
    return fast


def make_episode(commands_and_codes, task_id="task_a", episode_id="ep1", reasoning=False):
    from mi_terminal import harness

    messages = [{"role": "system", "content": harness.SYSTEM_PROMPT},
                {"role": "user", "content": "Please solve this task: do it"}]
    steps = []
    for i, (cmd, code) in enumerate(commands_and_codes):
        a = {"role": "assistant", "content": f"THOUGHT: step {i}",
             "tool_calls": [{"id": f"c{i}", "type": "function",
                             "function": {"name": "bash", "arguments": '{"command": %s}' % _json(cmd)}}]}
        if reasoning:
            a["reasoning_content"] = f"thinking about {i}"
        messages.append(a)
        steps.append({"msg_index": len(messages) - 1, "command": cmd, "exit_code": code, "timed_out": False,
                      "stderr_nonempty": code != 0, "output_chars": 3, "submit": False, "format_error": False})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"out\n\n(exit_code={code})"})
    return {"episode_id": episode_id, "task_id": task_id, "image": "x", "messages": messages,
            "steps": steps, "reward": 0.0, "finish_reason": "max_steps"}


def _json(s):
    import json

    return json.dumps(s)
