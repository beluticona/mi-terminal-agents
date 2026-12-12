import json

import numpy as np
import pytest

from tests.conftest import make_episode
from tests.test_positions_extract_probe import tiny_model_dir  # noqa: F401  (fixture)


def test_spans_cover_tool_content_and_actions(tokenizer):
    from mi_terminal import env_ce

    ep = make_episode([("cat result.txt", 1), ("ls -la", 0)])
    ids, spans, stats = env_ce.render_spans(tokenizer, ep)
    assert stats == {"unaligned": 0, "truncated": 0, "cut_malformed": 0}
    env = [s for s in spans if s["kind"] == "env"]
    act = [s for s in spans if s["kind"] == "action"]
    assert [s["step"] for s in env] == [0, 1] and [s["step"] for s in act] == [0, 1]
    for s, code in zip(env, (1, 0)):
        text = tokenizer.decode(ids[s["first"] : s["last"] + 1])
        assert text == f"out\n\n(exit_code={code})"
    for s in act:
        text = tokenizer.decode(ids[s["first"] : s["last"] + 1])
        assert text.endswith("</tool_call>") and "<|im_end|>" not in text and "tool_response" not in text


def test_env_parts_label_output_wrapper_and_exit_value(tokenizer):
    from mi_terminal import env_ce

    assert env_ce.env_parts("Your last response did not include a valid `bash` tool call.") == [(0, "feedback")]
    assert [p for _, p in env_ce.env_parts("(no output)\n\n(exit_code=0)")] == \
        ["no_output", "exit_wrap", "exit_value", "exit_wrap"]
    ep = make_episode([("cat result.txt", 1), ("ls -la", 0)])
    ids, spans, _ = env_ce.render_spans(tokenizer, ep)
    for s, code in zip([s for s in spans if s["kind"] == "env"], (1, 0)):
        assert len(s["parts"]) == s["last"] - s["first"] + 1
        text = {}
        for t, part in zip(range(s["first"], s["last"] + 1), s["parts"]):
            text[part] = text.get(part, "") + tokenizer.decode([ids[t]])
        assert text["output"] == "out" and text["exit_value"] == str(code)
        assert text["exit_wrap"] == "\n\n(exit_code=)"
    assert all("parts" not in s for s in spans if s["kind"] == "action")


def test_malformed_tool_call_cuts_the_episode(tokenizer):
    from mi_terminal import env_ce

    ep = make_episode([("cat result.txt", 1), ("ls -la", 0)])
    ep["messages"][4]["tool_calls"][0]["function"]["arguments"] = '{"command": "ls -la'  # not JSON
    ids, spans, stats = env_ce.render_spans(tokenizer, ep)
    assert stats["cut_malformed"] == 1
    assert [(s["kind"], s["step"]) for s in spans] == [("action", 0), ("env", 0)]


def test_scores_match_full_logits(tmp_path, tiny_model_dir):  # noqa: F811
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mi_terminal import env_ce

    eps = [make_episode([("cat result.txt", 1), ("ls -la", 0)], episode_id="e1", task_id="t1"),
           make_episode([("echo hello", 0), ("false", 1)], episode_id="e2", task_id="t2")]
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text("".join(json.dumps(e) + "\n" for e in eps))
    out = tmp_path / "ce"
    env_ce.main(["run", "--rollouts", str(rollouts), "--model", tiny_model_dir, "--tokenizer", tiny_model_dir,
                 "--out", str(out), "--dtype", "float32", "--device", "cpu"])
    rows = [json.loads(line) for line in open(out / "spans.jsonl")]
    assert len(rows) == 8

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32).eval()
    ids, spans, _ = env_ce.render_spans(tok, eps[0])
    with torch.no_grad():
        logp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0], -1)
    for s, r in zip(spans, rows[:4]):
        t = torch.arange(s["first"], s["last"] + 1)
        assert r["ce_sum"] == pytest.approx(float(-logp[t - 1, torch.tensor(ids)[t]].sum()), rel=1e-4)

    for r in rows:
        if r["kind"] == "env":
            assert sum(v[1] for v in r["parts"].values()) == r["tokens"]
            assert sum(v[0] for v in r["parts"].values()) == pytest.approx(r["ce_sum"], rel=1e-5)

    # A copy of the same run differs from it by exactly zero.
    import shutil

    shutil.copytree(out, tmp_path / "ce2")
    res = env_ce.compare([str(out), str(tmp_path / "ce2")], base="ce2", boot=50)
    assert {r["subset"] for r in res} >= {"env", "action", "env_exit0", "env_exit_nonzero", "env:output",
                                          "env:exit_value", "env:exit_wrap"}
    assert all(np.isclose(r["diff_vs_base"], 0) and np.isclose(r["ci_lo"], 0) for r in res)
