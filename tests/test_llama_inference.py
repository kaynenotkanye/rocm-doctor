import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rocm_doctor import cli
from rocm_doctor.llama_inference import check_inference
from rocm_doctor.llama_cpp import run_probe

OPTIONS = ("--offline --model --device --gpu-layers --ctx-size --predict --single-turn "
           "--simple-io --no-warmup --verbose --prompt")
STAMP = "0.08.931.425"
LOAD = f"{STAMP} I srv  server_run_i: model loaded\n"
ASSIGN = f"{STAMP} D load_tensors: layer  0 assigned to device ROCm0, is_swa = 0\n"
SUMMARY = f"{STAMP} I load_tensors: offloaded 1/1 layers to GPU\n"
TOKENS = f"{STAMP} I slot print_timing: id  0 | task 0 |       eval time = 48.38 ms / 4 tokens\n"
SUCCESS = ASSIGN + SUMMARY + LOAD + TOKENS


class Inference(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="doctor inference ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "local model.gguf"
        self.model.write_bytes(b"GGUF")
        self.cli = self.root / "llama-cli"

    def checks(self, log=SUCCESS, code=0, error=None, help_text=OPTIONS):
        statuses = {}
        def add(key, status, *_):
            statuses[key] = status
        def probe(*args, **kwargs):
            if error:
                raise error
            return code, log
        check_inference(str(self.cli), "ROCm0", help_text, self.model, add, probe)
        return list(statuses.values())

    def test_generation_evidence(self):
        for tail, expected in [(TOKENS, "PASS"), (TOKENS.replace("4 tokens", "0 tokens"), "FAIL"),
                               (TOKENS.replace("eval time", "prompt eval time"), "ERROR"),
                               ("Write the number four.\n4", "ERROR")]:
            self.assertEqual(self.checks(ASSIGN + SUMMARY + LOAD + tail), ["PASS", "PASS", expected])
        self.assertEqual(self.checks(code=1), ["PASS", "PASS", "ERROR"])

    def test_layer_placement(self):
        for log, expected in [
            (SUCCESS.replace("1/1", "1/4"), "PASS"),
            (SUCCESS.replace("ROCm0", "Vulkan0"), "ERROR"),
            (SUCCESS.replace(ASSIGN, "").replace("1/1", "0/1"), "FAIL"),
            (ASSIGN + SUMMARY + SUMMARY + LOAD + TOKENS, "ERROR"),
            (LOAD + TOKENS, "ERROR"),
        ]:
            self.assertEqual(self.checks(log), ["PASS", expected, "PASS"])

    def test_failed_and_incomplete_load(self):
        self.assertEqual(self.checks("hipMalloc failed: out of memory", 1), ["FAIL", "SKIP", "SKIP"])
        self.assertEqual(self.checks(error=TimeoutError()), ["ERROR", "SKIP", "SKIP"])
        self.assertEqual(self.checks(help_text=""), ["ERROR", "SKIP", "SKIP"])
        with patch.object(Path, "open", side_effect=PermissionError):
            self.assertEqual(self.checks(), ["FAIL", "SKIP", "SKIP"])
        self.model.unlink()
        self.assertEqual(self.checks(), ["FAIL", "SKIP", "SKIP"])

    def install(self, name):
        path = self.root / name
        path.write_text(
            "#!/usr/bin/env python3\nimport sys\n"
            "arg = sys.argv[1]\n"
            "if arg == '--version': print('version: test revision')\n"
            f"elif arg == '--help': print('--list-devices\\n' + {OPTIONS!r})\n"
            "elif arg == '--list-devices': print('Available devices:\\n  ROCm0: test AMD GPU')\n"
            f"elif arg == '--offline':\n"
            f" assert sys.argv[sys.argv.index('--model') + 1] == {str(self.model)!r}\n"
            f" print({SUCCESS!r}, file=sys.stderr)\n"
            "else: sys.exit(2)\n")
        path.chmod(0o755)

    def invoke(self, deep):
        report = {"findings": [{"id": "core.runtime.enumeration", "status": "PASS"}],
                  "verification_level": "configuration-and-enumeration"}
        args = ["--target", "llama.cpp", "--target-path", str(self.root), "--json"]
        if deep:
            args += ["--deep", "--model", str(self.model)]
        with patch.object(cli, "diagnose", return_value=report), contextlib.redirect_stdout(io.StringIO()) as out:
            code = cli.main(args)
        return code, json.loads(out.getvalue())

    def test_deep_cli_flow(self):
        self.install("llama-server")
        self.assertEqual(self.invoke(True)[0], 3)
        self.install("llama-cli")
        code, report = self.invoke(True)
        self.assertEqual(code, 0)
        self.assertEqual(report["verification_level"], "functional-inference")
        self.assertEqual(report["findings"][-1]["status"], "PASS")
        self.model.unlink()
        code, report = self.invoke(False)
        self.assertEqual(code, 0)
        self.assertFalse(any(".deep." in f["id"] for f in report["findings"]))

    def test_inference_probe_discards_stdout(self):
        self.cli.write_text("#!/bin/sh\necho 'prompt and generated text'\necho diagnostic >&2\n")
        self.cli.chmod(0o755)
        self.assertEqual(run_probe(str(self.cli), diagnostics_only=True), (0, "diagnostic\n"))

    def test_invalid_combinations(self):
        for args in [["--model", "test.gguf"], ["--deep"], ["--deep", "--target", "llama.cpp"],
                     ["--list-targets", "--deep", "--model", "test.gguf"]]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(args)
            self.assertEqual(error.exception.code, 2)
