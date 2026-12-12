import io
import json
import os
import subprocess
import tarfile

from mi_terminal import harness, prepull, rollout, tasks
from mi_terminal.sandbox import LocalSandbox, tar_directory


def test_observation_format_and_truncation():
    assert harness.format_observation("", "", 0) == "(no output)\n\n(exit_code=0)"
    assert harness.format_observation("a", "b", 2) == "a\nb\n\n(exit_code=2)"
    long = "x" * (harness.OBS_MAX_CHARS + 10)
    t = harness.truncate_observation(long)
    assert t.startswith(harness.OBS_TOO_LONG_HINT) and "10 chars elided" in t


def test_parse_bash_call():
    call = lambda name, args: {"function": {"name": name, "arguments": args}}
    assert harness.parse_bash_call([call("bash", '{"command": "ls"}')]) == ("ls", None)
    assert harness.parse_bash_call([call("bash", {"command": "ls"})]) == ("ls", None)
    for bad in (None, [], [call("python", '{"command": "ls"}')], [call("bash", "{")],
                [call("bash", '{"command": ""}')], [call("bash", '{"command": "a"}')] * 2):
        cmd, err = harness.parse_bash_call(bad)
        assert cmd is None and err


def test_persistent_shell_and_exit_codes():
    sb = LocalSandbox()
    sb.start()
    try:
        sb.prepare_shell()
        assert sb.run_agent_command("mkdir -p sub && cd sub && export FOO=bar").exit_code == 0
        r = sb.run_agent_command("basename $(pwd); echo $FOO")
        assert r.stdout.split() == ["sub", "bar"]
        assert sb.run_agent_command("cat missing.txt").exit_code == 1
        assert sb.run_agent_command("exit 3").exit_code == 3
        assert sb.run_agent_command("sleep 5", timeout=1).timed_out
    finally:
        sb.close()


class ScriptedClient:
    """Stands in for the vLLM server: replays assistant messages in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages):
        self.seen.append(len(messages))
        return {"message": self.replies.pop(0), "finish_reason": "tool_calls"}


def bash(cmd):
    return {"role": "assistant", "content": "THOUGHT: go",
            "tool_calls": [{"id": "x", "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]}


def make_task(tmp_path):
    task_dir = tmp_path / "task_1"
    (task_dir / "environment" / "seeds").mkdir(parents=True)
    (task_dir / "environment" / "seeds" / "data.csv").write_text("a,b\n1,2\n")
    (task_dir / "tests").mkdir()
    # Container paths are re-rooted by LocalSandbox; the test runs with cwd = sandbox root.
    (task_dir / "tests" / "test.sh").write_text(
        "mkdir -p logs/verifier\n"
        "if [ -f workspace/result.txt ]; then echo 1 > logs/verifier/reward.txt; "
        "else echo 0 > logs/verifier/reward.txt; fi\n")
    (task_dir / "instruction.md").write_text("Write column 2 of data.csv to result.txt")
    return {"task_id": "task_1", "image": "local", "task_dir": str(task_dir), "has_seeds": True}


def test_uploads_are_owned_by_root(tmp_path):
    # The host uid is unmapped inside the sandbox, so tar there cannot chown to it.
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test.sh").write_text("exit 0\n")
    data = tar_directory(str(tmp_path / "tests"), "/tests")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = tar.getmembers()
    assert sorted(m.name for m in members) == ["tests", "tests/test.sh"]
    assert all((m.uid, m.gid, m.uname, m.gname) == (0, 0, "root", "root") for m in members)


def test_episode_records_outcomes_and_reward(tmp_path):
    task = make_task(tmp_path)
    client = ScriptedClient([
        bash("cat result.txt"),                         # fails: not there yet
        {"role": "assistant", "content": "no tool call"},  # format error
        bash("cut -d, -f2 data.csv > result.txt"),       # succeeds (seeds are in the cwd)
        bash("cat result.txt"),                         # now succeeds
        bash(f"echo {harness.SUBMIT_MARKER}"),
    ])
    ep = rollout.Episode(task, tasks.load_instruction(task))
    rollout.run_episode(client, LocalSandbox(), ep)

    assert ep.finish_reason == "submitted" and ep.reward == 1.0
    assert ep.verifier_output.startswith("(exit_code=0)")
    codes = [(s["command"], s["exit_code"], s["format_error"], s["submit"]) for s in ep.steps]
    assert codes == [("cat result.txt", 1, False, False), (None, None, True, False),
                     ("cut -d, -f2 data.csv > result.txt", 0, False, False),
                     ("cat result.txt", 0, False, False),
                     (f"echo {harness.SUBMIT_MARKER}", 0, False, True)]
    # Each step's msg_index points at its assistant message, and observations follow it.
    for s in ep.steps:
        assert ep.messages[s["msg_index"]]["role"] == "assistant"
    assert ep.messages[ep.steps[0]["msg_index"] + 1]["content"].endswith("(exit_code=1)")
    assert "Format error" in ep.messages[ep.steps[1]["msg_index"] + 1]["content"]
    assert ep.messages[0]["content"] == harness.SYSTEM_PROMPT
    assert "Write column 2" in ep.messages[1]["content"]


def test_index_build_and_resume(tmp_path):
    import pytest

    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = tmp_path / "ds"
    for tid, with_image_txt in (("task_a", False), ("task_b", True), ("task_c", False)):
        d = root / "task-data" / tid
        (d / "tests").mkdir(parents=True)
        (d / "tests" / "test.sh").write_text("true")
        (d / "instruction.md").write_text("do " + tid)
        if with_image_txt:
            (d / "image.txt").write_text("org/img:b\n")
    (root / "data").mkdir()
    pq.write_table(pa.table({"env_config": [json.dumps({"task_id": "task_a", "image": "org/img:a"})]}),
                   root / "data" / "train.parquet")
    entries, report = tasks.build_index(str(root))
    assert {e["task_id"]: e["image"] for e in entries} == {"task_a": "org/img:a", "task_b": "org/img:b"}
    assert report["skipped_no_image"] == 1

    out = tmp_path / "r.jsonl"
    out.write_text(
        json.dumps({"task_id": "task_a"}) + "\n"
        # a failed episode is not a collected one, so a resume must run task_b again
        + json.dumps({"task_id": "task_b", "error": "Traceback ..."}) + "\n"
        + '{"task_id": "trunc'
    )
    assert rollout._done_task_ids(str(out)) == ({"task_a": 1}, 1)


def test_chat_client_against_a_fake_server():
    import http.server
    import threading

    import pytest

    bodies = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            if len(body["messages"]) > 2:
                payload, code = b'{"error": "maximum context length is 32768 tokens"}', 400
            else:
                payload, code = json.dumps({"choices": [{"message": bash("ls"), "finish_reason": "tool_calls"}]}).encode(), 200
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = rollout.ChatClient(f"http://127.0.0.1:{server.server_port}", "tmax-4b", retries=0)
        reply = client.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        assert harness.parse_bash_call(reply["message"]["tool_calls"])[0] == "ls"
        assert bodies[0]["tools"] == [harness.BASH_TOOL] and bodies[0]["model"] == "tmax-4b"
        with pytest.raises(rollout.ContextExceeded):
            client.complete([{"role": "user", "content": "u"}] * 3)
    finally:
        server.shutdown()


def test_task_list_and_nested_samples(tmp_path):
    index = tmp_path / "index.jsonl"
    index.write_text("".join(json.dumps({"task_id": f"t{i}", "image": f"img{i % 3}"}) + "\n" for i in range(30)))
    small = [e["task_id"] for e in tasks.load_index(str(index), 5, seed=1)]
    large = [e["task_id"] for e in tasks.load_index(str(index), 12, seed=1)]
    assert large[:5] == small

    chosen = tmp_path / "chosen.txt"
    chosen.write_text("# pilot\nt7\nt2  # second\n\nt20\n")
    assert [e["task_id"] for e in tasks.load_index(str(index), task_list=str(chosen))] == ["t7", "t2", "t20"]
    assert [e["task_id"] for e in tasks.load_index(str(index), 2, task_list=str(chosen))] == ["t7", "t2"]
    chosen.write_text("t7\nnope\n")
    try:
        tasks.load_index(str(index), task_list=str(chosen))
        raise AssertionError("an unknown id must be refused")
    except SystemExit as exc:
        assert "nope" in str(exc)


def test_prepull_shards_cover_each_image_once():
    entries = [{"image": f"img{i % 7}"} for i in range(20)]
    shards = [prepull.select_images(entries, k, 3) for k in range(3)]
    assert sorted(sum(shards, [])) == sorted({e["image"] for e in entries})


def test_infra_errors_are_told_apart_from_failing_commands():
    sb = LocalSandbox()
    sb.start()
    try:
        sb.prepare_shell()
        ok = sb.run_agent_command("echo out; echo err >&2")
        assert (ok.exit_code, ok.infra_error, ok.stdout, ok.stderr) == (0, False, "out\n", "err\n")
        failed = sb.run_agent_command("exit 3")
        assert (failed.exit_code, failed.infra_error, failed.stderr) == (3, False, "")
        assert "__MIT_DONE__" not in sb.run_agent_command("ls /nope").stderr

        # The sandbox dies before the command runs: same kind of exit code, but
        # no completion marker.
        broken = LocalSandbox(sb.root)
        broken._exec = lambda argv, stdin=None, timeout=None: subprocess.CompletedProcess(
            argv, 255, b"", b"FATAL: instance not found\n")
        dead = broken.run_agent_command("ls")
        assert (dead.exit_code, dead.infra_error) == (255, True)
    finally:
        sb.close()


def test_processor_files_are_added_only_when_missing(tmp_path):
    from mi_terminal import download

    src, dest = tmp_path / "base", tmp_path / "tmax"
    src.mkdir()
    dest.mkdir()
    for name in download.PROCESSOR_FILES:
        (src / name).write_text("{}")
    (dest / "video_preprocessor_config.json").write_text('{"own": 1}')
    assert download.add_processor_files(str(dest), str(src)) == ["preprocessor_config.json"]
    assert (dest / "video_preprocessor_config.json").read_text() == '{"own": 1}'
    assert download.add_processor_files(str(dest), str(src)) == []


def test_a_second_rollout_on_the_same_output_leaves(tmp_path, capsys):
    import fcntl

    index = tmp_path / "idx.jsonl"
    index.write_text(json.dumps({"task_id": "a", "image": "i", "task_dir": "/x"}) + "\n")
    out = tmp_path / "out.jsonl"
    with open(str(out) + ".lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rollout.main(["--index", str(index), "--out", str(out), "--model", "m", "--plan-only"])
    assert "todo=0" in capsys.readouterr().out
    rollout.main(["--index", str(index), "--out", str(out), "--model", "m", "--plan-only"])
    assert "todo=1" in capsys.readouterr().out


def test_prepull_start_converts_only_what_a_larger_run_adds(tmp_path, monkeypatch, capsys):
    index = tmp_path / "idx.jsonl"
    index.write_text("".join(json.dumps({"task_id": f"t{i}", "image": f"img{i}"}) + "\n" for i in range(40)))
    seen = []
    def fake_convert(image, sif_dir, *rest):
        seen.append(image)
        open(prepull.image_sif_path(image, sif_dir), "w").write("sif")

    monkeypatch.setattr(prepull, "convert", fake_convert)
    prepull.main(["--index", str(index), "--num-tasks", "20", "--start", "10", "--sif-dir", str(tmp_path),
                  "--shard", "0", "--num-shards", "1"])
    first10 = {e["image"] for e in tasks.load_index(str(index), 10, 0)}
    assert len(seen) == 10 and not first10 & set(seen)
    assert set(seen) == {e["image"] for e in tasks.load_index(str(index), 20, 0)} - first10


def test_sandboxes_ignore_the_clusters_bind_list(monkeypatch):
    from mi_terminal import sandbox

    monkeypatch.setenv("APPTAINER_BIND", "/home, /scratch, /projects, /groups")
    monkeypatch.setenv("SINGULARITY_BIND", "/home")
    monkeypatch.setenv("APPTAINER_CACHEDIR", "/scratch/cache")
    env = sandbox.apptainer_env()
    assert "APPTAINER_BIND" not in env and "SINGULARITY_BIND" not in env
    assert env["APPTAINER_CACHEDIR"] == "/scratch/cache"

    calls = []
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: calls.append(k) or
                        subprocess.CompletedProcess(a[0], 0, b"", b""))
    sb = sandbox.ApptainerSandbox("img", "/nonexistent")
    sb.name = "x"
    sb._exec(["true"])
    sb.close()
    assert calls and all("APPTAINER_BIND" not in k["env"] for k in calls)


def test_background_process_does_not_hang_a_step(tmp_path, monkeypatch):
    # A command that leaves a process holding stdout used to block forever.
    import time
    from mi_terminal import sandbox as sb
    monkeypatch.setattr(sb, "BACKSTOP_S", 1)
    box = sb.LocalSandbox(str(tmp_path))
    start = time.time()
    res = box.run("sleep 30 & echo started", timeout=1)
    assert time.time() - start < 15
    assert res.exit_code == 124
