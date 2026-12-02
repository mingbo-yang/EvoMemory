"""Preload the trusted interpreter for replay; each invocation gets a fresh sandbox process."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
import select
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

launcher = ContextVar('replay_worker_launcher', default=None)


class _Child:
    """A subprocess-like handle to the fork server's immediate child."""

    def __init__(self, control, pidfd):
        self.control = control
        self.pidfd = pidfd
        self.returncode = None
        self.cpu_seconds = None

    def _status(self, timeout):
        if self.returncode is None and select.select([self.control], [], [], timeout)[0]:
            try:
                status, seconds = json.loads(self.control.recv(128))
                if type(status) is not int or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError('Invalid replay child exit accounting')
                self.returncode, self.cpu_seconds = status, seconds
            except (OSError, TypeError, ValueError) as exc:
                self.kill()
                self.returncode = -signal.SIGKILL
                raise OSError('Lost the trusted replay launcher') from exc
            finally:
                os.close(self.pidfd)
                self.pidfd = None
        return self.returncode

    def poll(self):
        return self._status(0)

    def wait(self, timeout=None):
        status = self._status(timeout)
        if status is None:
            raise subprocess.TimeoutExpired('isolated replay child', timeout)
        return status

    def kill(self):
        if self.pidfd is not None:
            try:
                signal.pidfd_send_signal(self.pidfd, signal.SIGKILL)
            except ProcessLookupError:
                pass


class _Launcher:
    def __init__(self, worker, workspace):
        self.worker = worker
        self.workspace = workspace
        self.supervisor = None
        self.control = None

    def _open(self):
        self.control, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with peer:
            self.supervisor = subprocess.Popen(
                [sys.executable, '-s', '-S', str(self.worker), '--replay-fork-server', str(peer.fileno())],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                cwd=self.workspace, close_fds=True, pass_fds=(peer.fileno(),), start_new_session=True,
                env={'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8', 'PYTHONHASHSEED': '0'},
            )
        self.control.settimeout(30.)

    def start(self, inp, out, err, ready):
        if self.supervisor is None:
            self._open()
        socket.send_fds(self.control, [b'E'], [inp.fileno(), out.fileno(), err.fileno(), ready])
        message, descriptors, flags, _ = socket.recv_fds(self.control, 1, 1)
        if message != b'P' or len(descriptors) != 1 or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
            for fd in descriptors:
                os.close(fd)
            raise RuntimeError('Replay launcher did not return a child process')
        return _Child(self.control, descriptors[0])

    def close(self):
        if self.control is not None:
            self.control.close()
        if self.supervisor is not None:
            try:
                self.supervisor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.supervisor.kill()
                self.supervisor.wait()


@contextmanager
def preload_replay_worker(worker):
    """Scope preloading to historical replay and its pressure checks."""
    try:
        os.close(os.pidfd_open(os.getpid()))
    except (AttributeError, OSError):
        # Older Linux kernels can still use the existing per-event isolation.
        yield
        return
    with TemporaryDirectory(prefix='evomem-replay-') as workspace:
        instance = _Launcher(worker, workspace)
        token = launcher.set(instance)
        try:
            yield
        finally:
            launcher.reset(token)
            instance.close()
