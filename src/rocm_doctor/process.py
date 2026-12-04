"""Bounded capture for Linux target subprocesses."""
import os
import selectors
import signal
import subprocess
import time


def run_bounded(executable, *args, timeout=8, limit=256 * 1024, diagnostics_only=False, env=None, label=None):
    """Capture combined output with hard time and byte limits, including descendants."""
    deadline = time.monotonic() + timeout
    stdout = subprocess.DEVNULL if diagnostics_only else subprocess.PIPE
    stderr = subprocess.PIPE if diagnostics_only else subprocess.STDOUT
    label = label or (args[-1] if args else executable)
    with subprocess.Popen([executable, *args], stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                          env=env, start_new_session=True) as proc:
        stream = proc.stderr if diagnostics_only else proc.stdout
        try:
            output = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(stream, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError(f"{label} exceeded {timeout}s")
                    chunk = os.read(stream.fileno(), 65536)
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > limit:
                        raise ValueError(f"{label} exceeded {limit} output bytes")
            code = proc.wait(timeout=max(0, deadline - time.monotonic()))
            return code, output.decode(errors="replace")
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
