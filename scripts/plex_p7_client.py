"""Standard-library client for the private P7 JSONL worker."""
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from pathlib import Path

MAX_FRAME = 1024 * 1024


def worker_command(adapter_checkpoint=None):
    extra = [] if adapter_checkpoint is None else ["--adapter-checkpoint", os.fspath(adapter_checkpoint)]
    if os.name == "nt":
        distro = os.environ.get("PLEX_P7_DISTRO", "Ubuntu")
        root = os.environ.get("PLEX_P7_ROOT", "~/plex-7b")
        # Positional argument, not interpolated shell source.
        return ["wsl.exe", "-d", distro, "--", "bash", "-c",
                'root="$1"; case "$root" in "~/"*) root="$HOME/${root:2}";; esac; '
                'shift; cd -- "$root" && exec .venv-p7/bin/python scripts/plex_p7_worker.py "$@"',
                "plex-p7", root] + extra
    root = Path(os.environ.get("PLEX_P7_ROOT", str(Path(__file__).resolve().parents[1]))).expanduser()
    return [str(root / ".venv-p7/bin/python"), str(root / "scripts/plex_p7_worker.py")] + extra


def safe_text(text):
    return "".join(c for c in str(text) if c in "\n\t" or c.isprintable())


class WorkerError(RuntimeError):
    pass


class RequestError(WorkerError):
    """A terminal worker rejection, not a broken transport."""


class Client:
    """One foreground request at a time; owns only its child process."""
    def __init__(self, command=None, startup_timeout=180, *, adapter_checkpoint=None):
        if command is not None and adapter_checkpoint is not None:
            raise ValueError("Specify either command or adapter_checkpoint, not both")
        self.events = queue.Queue(maxsize=256)
        self.closed = threading.Event()
        self.process = subprocess.Popen(command or worker_command(adapter_checkpoint), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            errors="replace", bufsize=1)
        self.diagnostics = ""
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain, daemon=True).start()
        try:
            event = self._next(time.monotonic() + startup_timeout)
            if event["type"] != "ready" or event["id"] is not None:
                raise WorkerError(safe_text(event["payload"]))
            self.identity = event["payload"]
        except BaseException:
            self.abort()
            raise

    def _put(self, event):
        while not self.closed.is_set():
            try:
                self.events.put(event, timeout=.1)
                return
            except queue.Full:
                pass

    def _read(self):
        try:
            while not self.closed.is_set():
                line = self.process.stdout.readline(MAX_FRAME + 1)
                if not line:
                    raise WorkerError("Worker exited or closed its protocol pipe")
                if len(line) > MAX_FRAME:
                    raise WorkerError("Oversized worker frame")
                event = json.loads(line)
                if (not isinstance(event, dict) or event.get("version") != 1
                    or "id" not in event or not isinstance(event.get("payload"), dict)
                    or event.get("type") not in
                    {"ready", "started", "delta", "result", "error", "cancelled"}):
                    raise WorkerError("Invalid worker event")
                self._put(event)
        except Exception as exc:
            self._put(WorkerError(safe_text(exc)))

    def _drain(self):
        while True:
            chunk = self.process.stderr.read(1024)
            if not chunk:
                return
            self.diagnostics = (self.diagnostics + chunk)[-8192:]

    def _next(self, deadline):
        try:
            event = self.events.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            raise WorkerError("Worker response timed out") from None
        if isinstance(event, Exception):
            raise event
        return event

    def _send(self, kind, payload):
        id_ = uuid.uuid4().hex
        frame = json.dumps({"version": 1, "id": id_, "type": kind, "payload": payload})
        if len(frame) + 1 > MAX_FRAME:
            raise ValueError("Request exceeds protocol frame limit")
        self.process.stdin.write(frame + "\n")
        self.process.stdin.flush()
        return id_

    def request(self, kind, payload=None, timeout=120, on_delta=None):
        if self.closed.is_set():
            raise WorkerError("Worker is closed")
        id_ = None
        try:
            id_ = self._send(kind, payload or {})
            deadline = time.monotonic() + timeout
            while True:
                event = self._next(deadline)
                if event["id"] != id_:
                    raise WorkerError("Unexpected response ID")
                kind_ = event["type"]
                if kind_ == "delta":
                    if on_delta:
                        on_delta(safe_text(event["payload"]["text"]))
                elif kind_ == "started":
                    continue
                elif kind_ == "error":
                    raise RequestError(safe_text(event["payload"]))
                elif kind_ in {"result", "cancelled"}:
                    return event["payload"]
                else:
                    raise WorkerError("Unexpected worker event")
        except KeyboardInterrupt:
            if id_ is not None and kind == "generate":
                try:
                    cancel_id = self._send("cancel", {"target_id": id_})
                    deadline = time.monotonic() + 10
                    finished = set()
                    while finished != {id_, cancel_id}:
                        event = self._next(deadline)
                        if event["id"] not in {id_, cancel_id}:
                            raise WorkerError("Unexpected cancellation response")
                        if event["type"] in {"result", "cancelled", "error"}:
                            finished.add(event["id"])
                except BaseException:
                    self.abort()
            else:
                self.abort()
            raise
        except RequestError:
            raise
        except (WorkerError, OSError, ValueError, KeyError):
            self.abort()
            raise

    def generate(self, messages, on_delta=None, max_new_tokens=512):
        return self.request("generate", {"messages": messages,
                            "max_new_tokens": max_new_tokens}, on_delta=on_delta)

    def abort(self):
        self.closed.set()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            pipe.close()

    def close(self):
        if not self.closed.is_set():
            try:
                self.request("shutdown", timeout=10)
                self.process.wait(timeout=5)
            finally:
                self.abort()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
