"""Linux sandbox transport for trusted fixtures only; not a candidate evaluator."""
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

MAX_SOURCE = 65536
MAX_OUTPUT = 16384

def run_fixture(source):
    """Run a trusted fixture. Never pass raw model output to this interface."""
    if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE:
        return {"status": "REJECTED"}
    if os.name != "posix" or not all(Path(p).is_file() for p in
            ("/usr/bin/bwrap", "/usr/bin/prlimit", "/usr/bin/python3")):
        return {"status": "SANDBOX_UNAVAILABLE"}
    with tempfile.TemporaryDirectory(prefix="plex-fixture-") as tmp:
        root = Path(tmp)
        fixture = root / "fixture.py"
        fixture.write_text(source, encoding="utf-8")
        cmd = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent",
               "--new-session", "--cap-drop", "ALL", "--clearenv",
               "--ro-bind", "/usr", "/usr"]
        for name in ("/lib", "/lib64", "/bin"):
            if Path(name).is_symlink():
                cmd += ["--symlink", os.readlink(name), name]
            elif Path(name).is_dir():
                cmd += ["--ro-bind", name, name]
        cmd += ["--dev", "/dev", "--tmpfs", "/tmp",
                "--ro-bind", str(fixture), "/fixture.py",
                "--chdir", "/tmp", "--setenv", "PATH", "/usr/bin",
                "--", "/usr/bin/prlimit", "--cpu=2:2",
                "--as=268435456:268435456", "--fsize=16384:16384",
                "--nofile=32:32", "--nproc=1:1", "--core=0:0",
                "--", "/usr/bin/python3", "-I", "-B", "/fixture.py"]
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
                    return {"status": "TIMEOUT"}
                out.seek(0)
                err.seek(0)
                stdout = out.read(MAX_OUTPUT + 1)
                stderr = err.read(MAX_OUTPUT + 1)
                if len(stdout) >= MAX_OUTPUT or len(stderr) >= MAX_OUTPUT:
                    return {"status": "OUTPUT_LIMIT"}
                return {"status": "EXIT_OK" if code == 0 else "EXECUTION_ERROR",
                        "returncode": code, "stdout": stdout.decode("utf-8", "replace"),
                        "stderr": stderr.decode("utf-8", "replace")}
        except OSError:
            return {"status": "SANDBOX_UNAVAILABLE"}

def probe():
    result = run_fixture("import os\nassert not os.path.exists('/home')\nassert not os.path.exists('/mnt')\nprint('plex-fixture-ok')\n")
    return result.get("status") == "EXIT_OK" and result.get("stdout") == "plex-fixture-ok\n"
