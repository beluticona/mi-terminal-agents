"""Serve the task sandboxes over HTTP, so a trainer inside a container can use them.

Training runs inside the SkyRL image, and starting task containers from
inside it needs nested Apptainer (missing ``unsquashfs`` in the image, then fakeroot
inside a container). This runs on the host instead, in the same Slurm job, and
exposes the same harness the rollouts use: ``ApptainerSandbox``
(the bind fix, timeouts with a backstop, the command wrapper that keeps cwd and
environment between commands) and ``run_verifier``. The trainer talks to it on
localhost with ``echo_rl.terminal_agent.tmax_environment``.

JSON over POST, one sandbox per episode:

    /start   {"image": ..., "task_dir": ...}            -> {"id": ...}
    /exec    {"id": ..., "command": ..., "timeout": s}  -> {"stdout", "stderr", "exit_code", "timed_out", "infra_error"}
    /verify  {"id": ...}                                -> {"reward": float, "output": str}
    /close   {"id": ...}                                -> {}
    /health  (GET)                                      -> {"open": n}

    python -m mi_terminal.sandbox_server --port 8765 --sif-dir images/tasks
    python -m mi_terminal.sandbox_server --port 8765 --local    # tests, no containers
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import harness
from .rollout import run_verifier
from .sandbox import ApptainerSandbox, LocalSandbox


class Sandboxes:
    def __init__(self, sif_dir: str, local: bool = False):
        self.sif_dir, self.local = sif_dir, local
        self.open: dict[str, tuple[object, str]] = {}
        self.lock = threading.Lock()

    def start(self, image: str, task_dir: str) -> str:
        box = LocalSandbox() if self.local else ApptainerSandbox(image, self.sif_dir)
        box.start()
        try:
            box.prepare_shell()
            seeds = os.path.join(task_dir, "environment", "seeds")
            if os.path.isdir(seeds):
                box.put_directory(seeds, "/workspace")
        except Exception:
            box.close()
            raise
        sid = uuid.uuid4().hex
        with self.lock:
            self.open[sid] = (box, task_dir)
        return sid

    def get(self, sid: str):
        with self.lock:
            if sid not in self.open:
                raise KeyError(f"no open sandbox {sid}")
            return self.open[sid]

    def exec(self, sid: str, command: str, timeout: float | None) -> dict:
        box, _ = self.get(sid)
        r = box.run_agent_command(command, timeout=int(timeout or harness.COMMAND_TIMEOUT_S))
        return {"stdout": r.stdout, "stderr": r.stderr, "exit_code": r.exit_code,
                "timed_out": r.timed_out, "infra_error": r.infra_error}

    def verify(self, sid: str) -> dict:
        box, task_dir = self.get(sid)
        reward, output = run_verifier(box, task_dir)
        return {"reward": reward, "output": output}

    def close(self, sid: str) -> None:
        with self.lock:
            box, _ = self.open.pop(sid, (None, None))
        if box is not None:
            box.close()


def make_handler(boxes: Sandboxes):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # one line per request is too much at 64 episodes a step
            return

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"open": len(boxes.open)})
            self._send(404, {"error": "unknown path"})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/start":
                    out = {"id": boxes.start(body["image"], body["task_dir"])}
                elif self.path == "/exec":
                    out = boxes.exec(body["id"], body["command"], body.get("timeout"))
                elif self.path == "/verify":
                    out = boxes.verify(body["id"])
                elif self.path == "/close":
                    boxes.close(body["id"])
                    out = {}
                else:
                    return self._send(404, {"error": "unknown path"})
                self._send(200, out)
            except Exception as exc:  # the client turns this into an environment error for the episode
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--sif-dir", default="images/tasks")
    p.add_argument("--local", action="store_true", help="LocalSandbox instead of Apptainer (tests)")
    args = p.parse_args(argv)
    boxes = Sandboxes(args.sif_dir, local=args.local)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(boxes))
    server.daemon_threads = True
    print(f"sandbox server on http://{args.host}:{args.port} ({'local' if args.local else 'apptainer'})", flush=True)
    try:
        server.serve_forever()
    finally:
        for sid in list(boxes.open):
            boxes.close(sid)


if __name__ == "__main__":
    main()
