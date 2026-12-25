"""Bubblewrap transport. Only trusted scripts can occupy /fixture.py."""
import json
import os
import signal
import subprocess
import tempfile
from pathlib import Path

MAX_SOURCE = 65536
MAX_OUTPUT = 16384
READY = b"plex-isolated-v1\n"


def run_fixture(source):
    """Run a trusted fixture. Never pass raw model output to this interface."""
    if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE:
        return {"status": "REJECTED"}
    return _launch(source.encode("utf-8"))


def run_function(source, name, calls):
    """Send data only to the fixed, isolated judge. Never send an answer key."""
    if not isinstance(source, str) or len(source) > MAX_SOURCE:
        return {"status": "REJECTED"}
    data = json.dumps([source, name, calls], ensure_ascii=True, allow_nan=False).encode()
    if len(data) > MAX_SOURCE:
        return {"status": "REJECTED"}
    return _launch(Path(__file__).with_name("plex_p7_judge.py").read_bytes(), data)


def _launch(script, data=None):
    if os.name != "posix" or not all(Path(p).is_file() for p in
            ("/usr/bin/bwrap", "/usr/bin/prlimit", "/usr/bin/python3")):
        return {"status": "SANDBOX_UNAVAILABLE"}
    with tempfile.TemporaryDirectory(prefix="plex-fixture-") as tmp:
        root = Path(tmp)
        fixture = root / "fixture.py"
        fixture.write_bytes(script)
        cmd = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent",
               "--new-session", "--cap-drop", "ALL", "--clearenv",
               "--ro-bind", "/usr", "/usr"]
        for name in ("/lib", "/lib64", "/bin"):
            if Path(name).is_symlink():
                cmd += ["--symlink", os.readlink(name), name]
            elif Path(name).is_dir():
                cmd += ["--ro-bind", name, name]
        if data is not None:
            payload = root / "calls.json"
            payload.write_bytes(data)
            cmd += ["--ro-bind", str(payload), "/calls.json"]
        cmd += ["--dev", "/dev", "--tmpfs", "/tmp",
                "--ro-bind", str(fixture), "/fixture.py",
                "--chdir", "/tmp", "--setenv", "PATH", "/usr/bin",
                "--", "/usr/bin/prlimit", "--cpu=2:2",
                "--as=268435456:268435456", "--fsize=16384:16384",
                "--nofile=32:32", "--nproc=1:1", "--core=0:0",
                "--", "/usr/bin/python3", "-I", "-B", "-S"]
        if data is None:
            cmd += ["-c", "import os,runpy; os.write(2, " + repr(READY) +
                    "); runpy.run_path('/fixture.py', run_name='__main__')"]
        else:
            # The judge signals readiness itself, only after installing seccomp.
            cmd += ["/fixture.py"]
        try:
            with (root / "stdout").open("w+b") as out, (root / "stderr").open("w+b") as err:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=err, close_fds=True,
                    start_new_session=True, env={"PATH": "/usr/bin"})
                try:
                    code = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    err.seek(0)
                    return {"status": "TIMEOUT" if err.read(len(READY)) == READY
                            else "SANDBOX_UNAVAILABLE"}
                out.seek(0)
                err.seek(0)
                stdout = out.read(MAX_OUTPUT + 1)
                stderr = err.read(MAX_OUTPUT + 1)
                if not stderr.startswith(READY):
                    return {"status": "SANDBOX_UNAVAILABLE"}
                if len(stdout) + len(stderr) >= MAX_OUTPUT:
                    return {"status": "OUTPUT_LIMIT"}
                return {"status": "EXIT_OK" if code == 0 else "EXECUTION_ERROR",
                        "returncode": code, "stdout": stdout.decode("utf-8", "replace"),
                        "stderr": stderr[len(READY):].decode("utf-8", "replace")}
        except OSError:
            return {"status": "SANDBOX_UNAVAILABLE"}

def probe():
    result = run_fixture("import os\nassert not os.path.exists('/home')\nassert not os.path.exists('/mnt')\nprint('plex-fixture-ok')\n")
    return result.get("status") == "EXIT_OK" and result.get("stdout") == "plex-fixture-ok\n"
