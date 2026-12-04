import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rocm_doctor import checks, cli


class Diagnostics(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pci = self.root / "bus/pci/devices"
        self.pci.mkdir(parents=True)
        self.address = "0000:83:00.0"
        self.utility = patch.object(checks, "runtime_layout", return_value=({"hipcc": None, "rocminfo": "/fixture/rocminfo"}, {}, ["hip"]))
        self.utility.start()
        self.addCleanup(self.utility.stop)

    def gpu(self, address):
        node = self.pci / address
        (node / "drm/renderD129").mkdir(parents=True)
        (node / "driver").symlink_to("/drivers/amdgpu")
        (node / "vendor").write_text("0x1002")
        (node / "class").write_text("0x120000")

    def run_fixture(self, devices=(), access="PASS"):
        def probe(libs, mode):
            return {"library": "hip", "status": 0, "devices": devices}
        with patch.object(checks, "check_node", return_value=(access, "fixture open result")):
            return checks.diagnose(self.root, self.root, probe)

    def test_multiple_gpu_visibility(self):
        self.gpu(self.address)
        second = "0000:84:00.0"
        self.gpu(second)
        self.assertEqual(self.run_fixture([self.address])["exit_code"], 1)
        report = self.run_fixture([self.address, second])
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["environment"]["installation"], "runtime-only")

    def test_denied_access_blocks_enumeration(self):
        self.gpu(self.address)
        report = self.run_fixture(access="FAIL")
        self.assertEqual(report["exit_code"], 1)
        self.assertEqual(report["summary"]["skip"], 1)

    def test_absent_and_uninspectable(self):
        self.assertEqual(self.run_fixture()["exit_code"], 1)
        self.pci.rmdir()
        self.assertEqual(self.run_fixture()["exit_code"], 3)

    def test_no_devices_and_missing_library(self):
        self.gpu(self.address)
        self.assertEqual(self.run_fixture()["exit_code"], 1)
        report = checks.diagnose(self.root, self.root, lambda *_: {"errors": ["missing library"]})
        self.assertEqual(report["exit_code"], 1)

    def test_timeout_precedes_failure(self):
        def timeout(*args):
            raise subprocess.TimeoutExpired("probe", 8)
        self.assertEqual(checks.diagnose(self.root, self.root, timeout)["exit_code"], 3)

    def test_informational_flags_never_probe(self):
        with patch.object(cli, "diagnose", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            for flag, code in [("--help", 0), ("--version", 0), ("--invalid", 2)]:
                with self.assertRaises(SystemExit) as raised:
                    cli.main([flag])
                self.assertEqual(raised.exception.code, code)

    def test_json_process(self):
        result = subprocess.run([sys.executable, "-m", "rocm_doctor", "--json"], capture_output=True, timeout=25)
        report = json.loads(result.stdout)
        self.assertEqual(result.returncode, report["exit_code"])
        self.assertEqual(sum(report["summary"].values()), len(report["findings"]))

    def test_nonroot_current_identity(self):
        self.gpu(self.address)
        with patch.object(checks.os, "geteuid", return_value=1001):
            ready = self.run_fixture([self.address])
            denied = self.run_fixture(access="FAIL")
        self.assertEqual(ready["execution"], {"effective_uid": 1001, "permission_scope": "current-user"})
        self.assertEqual(ready["exit_code"], 0)
        self.assertEqual(denied["exit_code"], 1)

    def test_unbound_display_driver(self):
        self.gpu(self.address)
        (self.pci / self.address / "class").write_text("0x030000")
        (self.pci / self.address / "driver").unlink()
        report = self.run_fixture()
        self.assertEqual(report["summary"]["fail"], 1)
        self.assertEqual(report["summary"]["skip"], 2)

    def test_cpu_only_and_incomplete_inventory(self):
        props = self.root / "class/kfd/kfd/topology/nodes/0/properties"
        props.parent.mkdir(parents=True)
        props.write_text("cpu_cores_count 32\nsimd_count 0\n")
        self.assertEqual(self.run_fixture()["environment"]["gpus"], [])
        self.gpu(self.address)
        (self.pci / "0000:77:00.0").mkdir()
        report = self.run_fixture([self.address])
        self.assertEqual(report["exit_code"], 3)
        self.assertEqual(report["environment"]["gpus"][0]["pci"], self.address)

    def test_malformed_probes(self):
        self.gpu(self.address)
        with patch.object(checks, "check_node", return_value=("PASS", "opened")):
            for invalid in [None, [], {}, {"library": 3}, {"errors": [4]}]:
                with self.subTest(load=invalid):
                    report = checks.diagnose(self.root, self.root, lambda *_: invalid)
                    self.assertEqual(report["exit_code"], 3)
            for invalid in [{}, {"status": 0}, {"status": 0, "devices": "invalid"}, {"status": 3}]:
                with self.subTest(enumeration=invalid):
                    def probe(libs, mode):
                        return {"library": "hip"} if mode == "load" else invalid
                    report = checks.diagnose(self.root, self.root, probe)
                    self.assertEqual(report["exit_code"], 3)


class RuntimeDiscovery(unittest.TestCase):
    def test_prefix_and_conflicting_versions(self):
        with tempfile.TemporaryDirectory() as temp:
            # Resolve symlinked temp roots, such as /var -> /private/var on macOS, to match the reported library paths.
            opt = Path(temp).resolve()
            custom = opt / "custom prefix"
            system = opt / "rocm"
            for prefix, version in ((custom, "6.4"), (system, "7.0")):
                (prefix / ".info").mkdir(parents=True)
                (prefix / ".info/version").write_text(version)
            (custom / "lib64").mkdir()
            lib = custom / "lib64/libamdhip64.so.6"
            lib.touch()
            with patch.dict(checks.os.environ, {"PATH": "", "ROCM_PATH": str(custom)}, clear=True):
                utilities, versions, libs = checks.runtime_layout(opt)
            self.assertFalse(any(utilities.values()))
            self.assertEqual(set(versions.values()), {"6.4", "7.0"})
            self.assertIn(str(lib), libs)

    def test_device_permission_evidence(self):
        with patch.object(checks.os, "open", side_effect=PermissionError(13, "Permission denied")):
            status, evidence = checks.check_node(Path("/dev/null"))
        self.assertEqual(status, "FAIL")
        self.assertIn("Permission denied", evidence)

    def test_hung_worker_is_terminated(self):
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "worker.py").write_text("import time\ntime.sleep(30)")
            with patch.object(checks, "files", return_value=Path(temp)):
                with self.assertRaises(subprocess.TimeoutExpired):
                    checks.run_hip([], "load", timeout=0.15)

    def test_absent_runtime_and_missing_dependency(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bus/pci/devices").mkdir(parents=True)
            with patch.object(checks, "runtime_layout", return_value=({}, {}, ["libamdhip64.so"])):
                for missing, expected in [("libamdhip64.so", "absent from searched locations"),
                                          ("libhsa-runtime64.so.1", "runtime unavailable")]:
                    error = f"{missing}: cannot open shared object file: No such file or directory"
                    report = checks.diagnose(root, root, lambda *_: {"errors": [error]})
                    self.assertEqual(report["environment"]["installation"], expected)
                    self.assertEqual(report["exit_code"], 1)
