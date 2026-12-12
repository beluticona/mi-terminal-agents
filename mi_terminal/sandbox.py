"""Task sandboxes: Apptainer instances on a cluster, a plain subprocess for tests.

The Apptainer flags follow TMax's ``ApptainerBackend`` (fakeroot, writable tmpfs,
containall, no home, clean env) plus ``--no-mount bind-paths``. The last one is
our addition: our cluster's apptainer.conf binds ``/groups`` into every container,
which broke the Endless Terminals task build. Override the whole set
with ``MIT_APPTAINER_FLAGS`` if the cluster needs something else.

Standard library only (see harness.py).
"""

from __future__ import annotations

import fcntl
import io
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import uuid
from dataclasses import dataclass

from . import harness

DEFAULT_APPTAINER_FLAGS = (
    "--fakeroot",
    "--writable-tmpfs",
    "--containall",
    "--no-home",
    "--cleanenv",
    "--no-mount",
    "bind-paths",
)

_MAX_OUTPUT_BYTES = 1_000_000

# Appended to stderr after the agent's command and stripped before anyone sees
# it. Its absence means the command never finished inside the sandbox, so the
# exit code is the sandbox's failure, not the command's.
_DONE_MARKER = b"__MIT_DONE__"


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int
    infra_error: bool = False

    @property
    def timed_out(self) -> bool:
        return self.exit_code == 124


def _decode(data: bytes) -> str:
    return data[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")


def _as_root(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    return info


def tar_directory(host_dir: str, container_dir: str) -> bytes:
    """Pack ``host_dir`` so that extracting at ``/`` recreates it at ``container_dir``.

    Entries are owned by root: the host uid is not mapped in
    the sandbox's user namespace, and tar running as root there refused to chown
    to it.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(host_dir, arcname=container_dir.lstrip("/"), filter=_as_root)
    return buf.getvalue()


# Seconds past the command timeout before the host stops reading its output.
BACKSTOP_S = 20


class Sandbox:
    """One task's environment. Subclasses provide ``_exec`` and lifecycle."""

    state_dir = "/tmp"
    workdir = "/workspace"
    # GNU timeout, under the name it has inside the sandbox. A subclass whose
    # host lacks it sets this to None and enforces the limit in ``_exec``.
    timeout_bin: str | None = "timeout"
    # TMax starts the agent in /app, symlinked to /workspace when the image has none.
    default_cwd = "/app"

    def start(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def _exec(
        self, argv: list[str], stdin: bytes | None = None, timeout: int | None = None
    ) -> subprocess.CompletedProcess:
        raise NotImplementedError

    def run(self, command: str, timeout: int = harness.COMMAND_TIMEOUT_S) -> ExecResult:
        proc = self._run_raw(command, timeout)
        return self._result(proc.stdout, proc.stderr, proc.returncode, timeout)

    def _run_raw(self, command: str, timeout: int) -> subprocess.CompletedProcess:
        if self.timeout_bin:
            wrapped = f"{self.timeout_bin} --signal=TERM --kill-after=10 {int(timeout)} bash -c {shlex.quote(command)}"
            # GNU timeout ends the command, but a process it left in the
            # background (`server &`) keeps our pipes open and the read never
            # ends (one episode waited 75 min). The
            # backstop gives up as mini-swe-agent's timeout does, reporting 124.
            return self._exec(["bash", "-c", wrapped], timeout=int(timeout) + BACKSTOP_S)
        return self._exec(["bash", "-c", command], timeout=timeout)

    @staticmethod
    def _result(stdout: bytes, stderr: bytes, exit_code: int, timeout: int, infra_error: bool = False) -> ExecResult:
        text = _decode(stderr)
        if exit_code == 124:
            text = f"Command timed out after {timeout}s.\n" + text
        return ExecResult(_decode(stdout), text, exit_code, infra_error)

    def write_file(self, path: str, content: str) -> None:
        sh = f"mkdir -p {shlex.quote(os.path.dirname(path) or '/')} && cat > {shlex.quote(path)}"
        proc = self._exec(["sh", "-c", sh], stdin=content.encode("utf-8"))
        if proc.returncode != 0:
            raise RuntimeError(f"write_file {path!r} failed: {_decode(proc.stderr).strip()}")

    def put_directory(self, host_dir: str, container_dir: str) -> None:
        proc = self._exec(
            ["tar", "--no-same-owner", "-xf", "-", "-C", self._tar_root()],
            stdin=tar_directory(host_dir, container_dir),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"upload of {host_dir!r} failed: {_decode(proc.stderr).strip()}")

    def _tar_root(self) -> str:
        return "/"

    def resolve(self, container_path: str) -> str:
        """Where a container-absolute path lives as seen by ``run``."""
        return container_path

    # ---- the agent's persistent shell ----------------------------------

    def prepare_shell(self) -> None:
        setup = (
            f"mkdir -p {shlex.quote(self.workdir)} {shlex.quote(self.state_dir)} "
            f"{shlex.quote(self.resolve('/output'))} {shlex.quote(self.resolve('/logs/verifier'))}"
        )
        if self.default_cwd != self.workdir:
            setup += f" && {{ [ -d {self.default_cwd} ] || ln -sfn {shlex.quote(self.workdir)} {self.default_cwd}; }}"
        result = self.run(setup)
        if result.exit_code != 0:
            raise RuntimeError(f"sandbox setup failed: {result.stderr.strip()}")
        self.write_file(self._wrapper_path(), harness.wrapper_script(self.state_dir, self.default_cwd))
        cwd_file = shlex.quote(f"{self.state_dir}/{harness.CWD_NAME}")
        self.run(f"printf '%s\\n' {shlex.quote(self.default_cwd)} > {cwd_file} && : > {shlex.quote(self.state_dir + '/' + harness.ENV_NAME)}")

    def run_agent_command(self, command: str, timeout: int = harness.COMMAND_TIMEOUT_S) -> ExecResult:
        marker = _DONE_MARKER.decode()
        inner = (f"bash {shlex.quote(self._wrapper_path())} {shlex.quote(command)}; _c=$?; "
                 f"printf '\\n{marker}%d' \"$_c\" >&2; exit \"$_c\"")
        proc = self._run_raw(inner, timeout)
        stderr, sep, _ = proc.stderr.rpartition(b"\n" + _DONE_MARKER)
        if not sep:
            stderr = proc.stderr
        infra_error = not sep and proc.returncode != 124
        return self._result(proc.stdout, stderr, proc.returncode, timeout, infra_error)

    def _wrapper_path(self) -> str:
        return f"{self.state_dir}/{harness.WRAPPER_NAME}"


class LocalSandbox(Sandbox):
    """Runs commands directly on the host inside a temp directory. Tests only."""

    def __init__(self, root: str | None = None):
        self._own_root = root is None
        self.root = root or tempfile.mkdtemp(prefix="mit-sandbox-")
        self.state_dir = os.path.join(self.root, "state")
        self.workdir = os.path.join(self.root, "workspace")
        self.default_cwd = self.workdir

    def start(self) -> None:
        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.workdir, exist_ok=True)

    def close(self) -> None:
        if self._own_root:
            shutil.rmtree(self.root, ignore_errors=True)

    # macOS has no GNU timeout; coreutils installs it as gtimeout. With neither,
    # ``_exec`` enforces the limit and reports 124 the way GNU timeout does.
    timeout_bin = shutil.which("timeout") or shutil.which("gtimeout")

    def _exec(
        self, argv: list[str], stdin: bytes | None = None, timeout: int | None = None
    ) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(argv, input=stdin, capture_output=True, cwd=self.root, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(argv, 124, exc.stdout or b"", exc.stderr or b"")

    def resolve(self, container_path: str) -> str:
        if container_path == "/workspace" or container_path.startswith("/workspace/"):
            return self.workdir + container_path[len("/workspace"):]
        return os.path.join(self.root, container_path.lstrip("/"))

    def put_directory(self, host_dir: str, container_dir: str) -> None:
        shutil.copytree(host_dir, self.resolve(container_dir), dirs_exist_ok=True)


def image_sif_path(image: str, sif_dir: str) -> str:
    if image.endswith(".sif") and os.path.isfile(image):
        return image
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", image.split("://", 1)[-1])
    return os.path.join(sif_dir, f"{safe}.sif")


_pull_lock = threading.Lock()


def ensure_sif(image: str, sif_dir: str, apptainer: str = "apptainer") -> str:
    """Convert a Docker image to a local SIF once; concurrent callers wait for it."""
    path = image_sif_path(image, sif_dir)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(sif_dir, exist_ok=True)
    uri = image if "://" in image else f"docker://{image}"
    with _pull_lock, open(path + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (os.path.isfile(path) and os.path.getsize(path) > 0):
            tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
            proc = subprocess.run([apptainer, "pull", "--force", tmp, uri], capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError(f"apptainer pull {uri} failed: {_decode(proc.stderr).strip()}")
            os.replace(tmp, path)
    return path


# Our cluster's apptainer module exports APPTAINER_BIND="/home, /scratch, /projects,
# /groups", which Apptainer applies whatever flags we pass: the cluster's /home
# hid the image's /home/user (every task's starting state)
# and /scratch exposed our dataset, verifiers included, inside every sandbox.
# It is also the "/groups doesn't exist in container" failure. Task sandboxes
# run without any of these.
_BIND_ENV = ("APPTAINER_BIND", "APPTAINER_BINDPATH", "SINGULARITY_BIND", "SINGULARITY_BINDPATH")


def apptainer_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _BIND_ENV}


def apptainer_flags() -> tuple[str, ...]:
    override = os.environ.get("MIT_APPTAINER_FLAGS")
    return tuple(shlex.split(override)) if override is not None else DEFAULT_APPTAINER_FLAGS


class ApptainerSandbox(Sandbox):
    def __init__(self, image: str, sif_dir: str, apptainer: str = "apptainer"):
        self.image = image
        self.sif_dir = sif_dir
        self.apptainer = apptainer
        self.name: str | None = None

    def start(self) -> None:
        sif = ensure_sif(self.image, self.sif_dir, self.apptainer)
        name = f"mit-{os.getpid()}-{uuid.uuid4().hex[:10]}"
        cmd = [self.apptainer, "instance", "start", *apptainer_flags(), sif, name]
        proc = subprocess.run(cmd, capture_output=True, env=apptainer_env())
        if proc.returncode != 0:
            raise RuntimeError(f"apptainer instance start failed ({self.image}): {_decode(proc.stderr).strip()}")
        self.name = name

    def close(self) -> None:
        if self.name is not None:
            subprocess.run([self.apptainer, "instance", "stop", self.name], capture_output=True, timeout=60,
                           env=apptainer_env())
            self.name = None

    def _exec(
        self, argv: list[str], stdin: bytes | None = None, timeout: int | None = None
    ) -> subprocess.CompletedProcess:
        if self.name is None:
            raise RuntimeError("sandbox not started")
        cmd = [self.apptainer, "exec", "--pwd", "/", f"instance://{self.name}", *argv]
        try:
            return subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout, env=apptainer_env())
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(cmd, 124, exc.stdout or b"", exc.stderr or b"")
