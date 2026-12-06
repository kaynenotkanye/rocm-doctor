"""Exercise the Droplet helpers with miniature release archives and a loopback server."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SERVER = """#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print("ollama version is 0.40.21")
    sys.exit()
assert sys.argv[1:] == ["serve"]
assert os.environ["OLLAMA_NO_CLOUD"] == "1"
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/version":
            result = {"version":"0.40.21"}
        else:
            assert self.path in ("/api/tags", "/api/ps")
            store = Path(os.environ["OLLAMA_MODELS"])
            result = {"models":[{"name":p.name,"digest":"abc","size":100,"size_vram":100} for p in store.iterdir()]}
        self.reply(result)
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            self.reply({"model_info":{"format":"gguf"}})
        else:
            assert self.path == "/api/generate"
            self.reply({"done":True,"eval_count":8,"done_reason":"unload" if data["keep_alive"] == 0 else "stop"})
    def reply(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
HTTPServer(("127.0.0.1", int(os.environ["OLLAMA_HOST"].split(":")[1])), Handler).serve_forever()
"""


class HelperTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prefix = self.root / "prefix with space"
        self.env = dict(os.environ)
        self.models = self.root / "models"
        self.models.mkdir()
        self.env["OLLAMA_MODELS"] = str(self.models)

    def make_installer(self):
        source = (ROOT / "scripts/ollama/install.sh").read_text()
        for suffix, path, data, digest in [
            ("", "bin/ollama", SERVER.encode(), "cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b"),
            ("-rocm", "lib/ollama/rocm_v7/libamdhip64.so.7", b"hip", "84e990b5d562ae4dee488353e5fa3de92e8a4e7ab9da92380b3211598e83c304"),
        ]:
            archive = self.root / f"ollama-linux-amd64{suffix}.tar.zst"
            with tarfile.open(archive, "w") as tar:
                item = tarfile.TarInfo(path)
                item.size, item.mode = len(data), 0o755
                tar.addfile(item, io.BytesIO(data))
            source = source.replace(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
        # Keep tar extraction and checksum verification real. Stub the network and compression.
        for name, body in {
            "zstd": 'cat "$2"',
            "curl": 'while [ "$1" != "--output" ]; do shift; done\ncp "$ASSETS/${3##*/}" "$2"',
        }.items():
            exe = self.root / name
            exe.write_text("#!/bin/sh\nset -eu\n" + body)
            exe.chmod(0o755)
        self.env.update(ASSETS=str(self.root), PATH=f"{self.root}:{self.env['PATH']}")
        script = self.root / "install.sh"
        script.write_text(source)
        return script

    def invoke(self, script, *args):
        return subprocess.run(["bash", script, *args], capture_output=True, text=True, env=self.env, timeout=20)

    def test_install_recovery_and_reuse(self):
        script = self.make_installer()
        archive = self.root / "ollama-linux-amd64-rocm.tar.zst"
        saved = archive.read_bytes()
        archive.unlink()
        self.assertNotEqual(self.invoke(script, self.prefix).returncode, 0)
        archive.write_bytes(b"truncated download")
        self.assertNotEqual(self.invoke(script, self.prefix).returncode, 0)
        self.assertFalse(self.prefix.exists())
        self.assertFalse(list(self.root.glob(".ollama-install.*")))
        archive.write_bytes(saved)
        result = self.invoke(script, self.prefix)
        self.assertEqual(result.returncode, 0, result.stderr)
        archive.unlink()
        self.assertEqual(self.invoke(script, self.prefix).returncode, 0)
        (self.prefix / "bin/ollama").unlink()
        self.assertNotEqual(self.invoke(script, self.prefix).returncode, 0)

    def make_session(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        script = self.root / "scripts/droplet/mvp8-session.sh"
        script.parent.mkdir(parents=True)
        script.write_text((ROOT / "scripts/droplet/mvp8-session.sh").read_text().replace("11434", str(self.port)))
        package = self.root / "src/rocm_doctor"
        shutil.copytree(ROOT / "src/rocm_doctor", package, ignore=shutil.ignore_patterns("__pycache__"))
        worker = package / "ollama_worker.py"
        worker.write_text(worker.read_text().replace("11434", str(self.port)))
        (package / "__main__.py").write_text(
            'from . import cli\ncli.diagnose = lambda: {"findings": []}\nraise SystemExit(cli.main())\n'
        )
        exe = self.prefix / "bin/ollama"
        exe.parent.mkdir(parents=True)
        exe.write_text(SERVER)
        exe.chmod(0o755)
        lib = self.prefix / "lib/ollama/rocm_v7/libamdhip64.so.7"
        lib.parent.mkdir(parents=True)
        lib.touch()
        return script

    def session(self, script, *args, expected=0):
        result = self.invoke(script, "--prefix", self.prefix, *args)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        archive = Path(result.stdout.split("Session archive: ")[1].strip())
        self.assertTrue(archive.is_file())
        logs = Path(str(archive).removesuffix(".tar.gz"))
        self.assertIn(f"session exit {expected}", (logs / "summary.txt").read_text())
        return logs

    def test_session_default_missing_and_staged_model(self):
        script = self.make_session()
        logs = self.session(script)
        self.assertFalse((logs / "deep.json").exists())
        logs = self.session(script, "--deep", expected=1)
        self.assertIn("absent", (logs / "deep.json").read_text())
        (self.models / "custom:tiny").touch()
        logs = self.session(script, "--deep", "--model", "custom:tiny")
        report = json.loads((logs / "deep.json").read_text())
        self.assertIn("ollama.unload", [f["id"] for f in report["findings"] if f["status"] == "PASS"])

    def test_occupied_port_and_timeout(self):
        script = self.make_session()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", self.port))
            sock.listen()
            logs = self.session(script, expected=1)
            self.assertIn("unavailable", (logs / "summary.txt").read_text())
        script.write_text(script.read_text().replace("SECONDS + 30", "SECONDS + 1"))
        (self.prefix / "bin/ollama").write_text('#!/bin/sh\nexec sleep 20\n')
        logs = self.session(script, expected=1)
        self.assertIn("timed out", (logs / "summary.txt").read_text())

    def test_interrupted_session_stops_its_child_and_archives_logs(self):
        script = self.make_session()
        exe = self.prefix / "bin/ollama"
        exe.write_text('#!/bin/sh\necho $$ > "$OLLAMA_MODELS/pid"\nexec sleep 20\n')
        with subprocess.Popen(["bash", script, "--prefix", self.prefix], env=self.env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as session:
            try:
                pid_file = self.models / "pid"
                deadline = time.monotonic() + 5
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(pid_file.exists())
            finally:
                session.terminate()
                stdout, stderr = session.communicate(timeout=10)
        self.assertEqual(session.returncode, 143, stderr)
        self.assertIn("Session archive:", stdout)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
