import json
import os

import numpy as np
import pytest

from mi_terminal import positions as P

from .conftest import make_episode


@pytest.mark.parametrize("reasoning", [False, True])
def test_positions_point_at_the_end_of_each_action(tokenizer, reasoning):
    ep = make_episode([("cat result.txt", 1), ("ls -la", 0), ("echo hello", 0)], reasoning=reasoning)
    ids, steps, stats = P.render_episode(tokenizer, ep)
    assert stats == {"unaligned": 0, "truncated": 0} and len(steps) == 3
    for sp in steps:
        cmd = ep["steps"][sp.step]["command"]
        # action_end is the last token of the tool call; the next token ends the turn.
        assert tokenizer.decode(ids[: sp.action_end + 1]).endswith("</tool_call>")
        assert tokenizer.convert_ids_to_tokens(ids[sp.action_end + 1]) == "<|im_end|>"
        assert tokenizer.decode(ids[: sp.command_end + 1]).endswith(cmd)
        # Nothing from this step's observation is visible at either position.
        assert "(exit_code=" not in tokenizer.decode(ids[ep_obs_start(tokenizer, ids, sp) :sp.action_end + 1])


def ep_obs_start(tokenizer, ids, sp):
    """Start of the current assistant turn."""
    toks = tokenizer.convert_ids_to_tokens(ids[: sp.action_end + 1])
    return max(i for i, t in enumerate(toks) if t == "<|im_start|>")


def test_truncation_drops_late_steps(tokenizer):
    ep = make_episode([("cat result.txt", 1), ("ls -la", 0)])
    ids, steps, _ = P.render_episode(tokenizer, ep)
    cut = steps[0].action_end + 1
    ids2, steps2, stats = P.render_episode(tokenizer, ep, max_tokens=cut)
    assert [s.step for s in steps2] == [0] and stats["truncated"] == 1 and len(ids2) == cut


def test_submit_and_format_error_steps_are_not_labelled(tokenizer):
    ep = make_episode([("cat result.txt", 1), ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", 0)])
    ep["steps"][1]["submit"] = True
    assert P.labelled_steps(ep) == [0]


def test_action_only_context(tokenizer):
    ep = make_episode([("cat result.txt", 1), ("ls -la", 0)])
    ids, sp = P.render_action_only(tokenizer, ep, 1)
    text = tokenizer.decode(ids)
    assert text.startswith("<|im_start|>assistant") and "cat result.txt" not in text
    assert tokenizer.decode(ids[: sp.action_end + 1]).endswith("</tool_call>")
    assert tokenizer.decode(ids[: sp.command_end + 1]).endswith("ls -la")


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory, tokenizer):
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    d = tmp_path_factory.mktemp("tiny")
    Qwen3ForCausalLM(cfg).save_pretrained(d)
    tokenizer.save_pretrained(d)
    return str(d)


def test_extract_matches_output_hidden_states(tmp_path, tiny_model_dir):
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mi_terminal import extract

    eps = [make_episode([("cat result.txt", 1), ("ls -la", 0)], episode_id="e1", task_id="t1"),
           make_episode([("echo hello", 0), ("false", 1), ("true", 0)], episode_id="e2", task_id="t2")]
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text("".join(json.dumps(e) + "\n" for e in eps))
    out = tmp_path / "acts"
    extract.main(["--rollouts", str(rollouts), "--model", tiny_model_dir, "--tokenizer", tiny_model_dir,
                  "--out", str(out), "--dtype", "float32", "--device", "cpu"])

    acts = np.load(out / "acts.npy")
    index = [json.loads(line) for line in open(out / "index.jsonl")]
    meta = json.load(open(out / "meta.json"))
    assert acts.shape == (5, 4, 32) and meta["num_layers"] == 3
    assert [(r["episode_id"], r["step"], r["exit_code"]) for r in index] == [
        ("e1", 0, 1), ("e1", 1, 0), ("e2", 0, 0), ("e2", 1, 1), ("e2", 2, 0)]

    # Hooked capture must equal HF's own hidden states at the same positions
    # (the last entry of hidden_states has the final norm applied, so compare 0..L-1).
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32).eval()
    row = 0
    for ep in eps:
        ids, steps, _ = P.render_episode(tok, ep)
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
        for sp in steps:
            for layer in range(3):
                np.testing.assert_allclose(acts[row, layer], hs[layer][0, sp.action_end].numpy(), atol=2e-3)
            row += 1


def test_probe_finds_the_informative_layer(tmp_path):
    pytest.importorskip("sklearn")
    from mi_terminal import probe

    rng = np.random.default_rng(0)
    n, layers, d = 600, 4, 16
    y = rng.integers(0, 2, n)
    cmds = rng.choice(["cat a", "ls", "grep x f", "python s.py"], n)
    acts = rng.normal(size=(n, layers, d)).astype(np.float16)
    acts[:, 2, 0] += (y * 2 - 1) * 2.0  # layer 2 encodes the outcome linearly

    def write(name, a, order):
        dd = tmp_path / name
        dd.mkdir()
        np.save(dd / "acts.npy", a[order])
        with open(dd / "index.jsonl", "w") as f:
            for i in map(int, order):
                f.write(json.dumps({"episode_id": f"e{i // 5}", "step": i % 5, "task_id": f"t{i // 10}",
                                    "command": str(cmds[i]), "exit_code": int(y[i]), "timed_out": False,
                                    "stderr_nonempty": bool(y[i])}) + "\n")
        (dd / "meta.json").write_text(json.dumps({"label": name}))
        return str(dd)

    a = write("model_a", acts, np.arange(n))
    noise = rng.normal(size=acts.shape).astype(np.float16)
    b = write("model_b", noise, rng.permutation(n))  # rows in a different order: alignment must fix it
    out = tmp_path / "probe"
    probe.main(["--acts", a, b, "--out", str(out), "--folds", "3", "--C", "1.0"])

    rows = list(__import__("csv").DictReader(open(out / "layers.csv")))
    acc = {(r["run"], int(r["layer"])): float(r["acc"]) for r in rows}
    assert acc[("model_a", 2)] > 0.9
    assert all(0.35 < acc[("model_a", l)] < 0.65 for l in (0, 1, 3))
    assert all(0.35 < acc[("model_b", l)] < 0.65 for l in range(layers))
    sel = {int(r["layer"]): float(r["selectivity_shuffled"]) for r in rows if r["run"] == "model_a"}
    assert sel[2] > 0.3
    summary = json.load(open(out / "summary.json"))
    assert summary["n"] == 2 * min(y.sum(), n - y.sum())


def test_command_name():
    from mi_terminal.probe import command_name

    assert command_name("FOO=1 sudo -E /usr/bin/python3 x.py") == "python3"
    assert command_name("timeout 30 make test") == "make"
    assert command_name("cat result.txt") == "cat"
