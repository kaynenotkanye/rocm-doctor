# ROCm Doctor — Packaging and Installation Specification

## 1. Purpose

ROCm Doctor shall be distributed as an easily installable Python CLI. Users shall be able to invoke `rocm-doctor` directly from their shell without explicitly invoking Python or locating the source files.

This specification supplements `SPECS.md`, `MVP-1.md`, and `MVP-2.md`. It captures the proposed Python packaging contract; it does not prescribe diagnostic implementation details.

## 2. Technology decisions

| Area | Requirement |
|---|---|
| Language | Python 3.12 or newer |
| Runtime dependencies | Python standard library only; zero third-party Python packages |
| Packaging configuration | `pyproject.toml` (PEP 517/621) |
| Build backend | Setuptools |
| CLI entry point | `[project.scripts]` |
| Argument parsing | `argparse` |
| Testing | `unittest` |
| Build automation | Justfile |
| Primary distribution | Universal Python wheel via PyPI, subject to package-name availability |
| Secondary distribution | Executable Python zipapp |
| Legacy packaging | No `setup.py` or runtime `requirements.txt` required |

Build and publishing tools may be third-party packages; they are not runtime dependencies. External diagnostic tools such as `rocminfo` are optional environment capabilities to inspect, not Python packaging dependencies.

## 3. Naming conventions

- Distribution/package name: `rocm-doctor`
- Importable Python package: `rocm_doctor`
- Executable command: `rocm-doctor`
- Python module invocation: `python3 -m rocm_doctor`
- Console entry point: `rocm_doctor.cli:main`

The package name on PyPI must be checked before publication. No existing package ownership is assumed.

## 4. Repository structure

```text
rocm-doctor/
├── pyproject.toml
├── README.md
├── LICENSE
├── Justfile
├── SPECS.md
├── ROADMAP.md
├── MVP-1.md
├── MVP-2.md
├── MVP-3.md
├── MVP-4.md
├── MVP-5.md
├── MVP-6.md
├── MVP-6.5.md
├── MVP-7.md
├── BACKLOG.md
├── PACKAGING.md
├── src/
│   └── rocm_doctor/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── core/
│       ├── checks/
│       ├── targets/
│       └── reporting/
└── tests/
```

The target directory may initially be empty until MVP-2. The license remains a separate project decision.

## 5. Packaging configuration

Illustrative initial `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "rocm-doctor"
version = "0.1.0"
description = "A lightweight diagnostic utility for AMD ROCm environments"
readme = "README.md"
requires-python = ">=3.12"
dependencies = []

[project.scripts]
rocm-doctor = "rocm_doctor.cli:main"

[tool.setuptools.packages.find]
where = ["src"]
```

`[project.scripts]` instructs the installer to generate an executable wrapper that invokes `rocm_doctor.cli.main()`. The wrapper is installed into the selected Python environment's scripts directory. That directory must be on the user's `PATH` for direct shell invocation.

The initial version is proposed as `0.1.0` for MVP-1. `dependencies = []` is a mandatory runtime constraint.

## 6. CLI entry points

Illustrative MVP-1 skeleton, `src/rocm_doctor/cli.py`:

```python
import argparse


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="rocm-doctor",
        description="AMD ROCm environment diagnostics",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    # Placeholder: dispatch diagnostics and return the actual exit code.
    raise NotImplementedError("Diagnostic implementation pending")
```

MVP-2 adds `--target llama.cpp` according to its milestone specification. The skeleton is illustrative and intentionally does not report successful diagnostics before implementation.

`src/rocm_doctor/__main__.py`:

```python
from rocm_doctor.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
```

All invocation methods shall use the same entry point and preserve diagnostic exit codes, arguments and output.

## 7. Installation methods

### 7.1 PyPI (after publication)

Within an activated virtual environment or other pip-managed environment:

```bash
python3 -m pip install rocm-doctor
rocm-doctor --help
rocm-doctor
```

The `pip install` operation installs the package and generates the executable automatically. No manually created symlinks or wrappers are required.

### 7.2 Ubuntu and externally managed Python environments

Ubuntu 24.04 system Python is generally protected by PEP 668. Running pip against the system environment may fail, including when running as root. Do not require users to disable this protection or use `--break-system-packages`.

For public CLI installation, recommend either pipx or uv (if already installed):

```bash
pipx install rocm-doctor
# Alternatively:
uv tool install rocm-doctor
```

For pipx, `pipx ensurepath` may be necessary, followed by opening a new shell. These tools isolate the CLI in its own environment; they are optional installation tools, not dependencies of ROCm Doctor.

### 7.3 Local source installation (before publication)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
rocm-doctor --help
```

For development, use an editable installation instead:

```bash
python -m pip install -e .
```

Ubuntu may require the `python3-venv` OS package to create virtual environments. Installing that system package is a provisioning operation outside ROCm Doctor.

### 7.4 Other installation methods

```bash
# From a Git repository (replace OWNER with the actual owner):
python -m pip install git+https://github.com/OWNER/rocm-doctor.git

# From a locally built wheel:
python -m pip install dist/rocm_doctor-0.1.0-py3-none-any.whl
```

Use an appropriate virtual environment for these commands. Git installation additionally requires Git and connectivity to the repository.

## 8. Portable executable distribution (zipapp)

A second distribution format shall be supported using Python's standard-library `zipapp` module. This allows users to download one executable archive without pip, setuptools, or an isolated environment. Python must still be installed on the host.

From the repository root on Linux:

```bash
mkdir -p dist
python3 -m zipapp src \
    --python '/usr/bin/env python3' \
    --output dist/rocm-doctor \
    --compress
chmod +x dist/rocm-doctor
./dist/rocm-doctor --help
```

Package the `src` directory, not the `rocm_doctor` directory itself, to preserve the importable package layout. Keep unrelated files out of `src` when producing the archive.

End-user usage:

```bash
chmod +x rocm-doctor
./rocm-doctor
./rocm-doctor --target llama.cpp  # MVP-2 onward
```

Users may optionally place the archive in a directory on their `PATH`, such as `~/.local/bin`. No system-wide installation or root access is required.

## 9. Justfile integration

Suggested recipes for Linux development and packaging:

```makefile
venv:
    python3 -m venv .venv

install: venv
    .venv/bin/python -m pip install -e .

test:
    PYTHONPATH=src python3 -m unittest discover -s tests -v

run *args:
    PYTHONPATH=src python3 -m rocm_doctor {{args}}

build: venv
    .venv/bin/python -m pip install build
    .venv/bin/python -m build

zipapp:
    mkdir -p dist
    python3 -m zipapp src --python '/usr/bin/env python3' --output dist/rocm-doctor --compress
    chmod +x dist/rocm-doctor

clean:
    rm -rf build dist src/*.egg-info
```

The `build` recipe installs a development-only tool into `.venv`, not system Python. Building a wheel or source distribution may require downloading build dependencies unless already cached. Building and running the zipapp does not require those dependencies.

Typical workflow:

```bash
just test
just run --help
just install
just build
just zipapp
```

## 10. Release artifacts and publication

A release should provide:

- Universal wheel (expected tag: `py3-none-any`).
- Source distribution (`.tar.gz`).
- Executable zipapp (`rocm-doctor`) for direct download.
- Release notes and installation instructions.

The universal wheel tag describes the Python package itself, not universal operating system support. Initial diagnostic support remains Linux/Ubuntu as defined in the project specifications.

PyPI publication requires an available distribution name, an authorized publishing account, and a deliberate release process. Automated publishing, signing, checksums and trusted publishing may be added later. No credentials shall be committed to the repository or bundled with artifacts.

## 11. Packaging acceptance criteria

| ID | Acceptance criterion |
|---|---|
| PKG-001 | A wheel builds successfully from a clean source checkout. |
| PKG-002 | Installing the wheel in a clean virtual environment creates the `rocm-doctor` executable. |
| PKG-003 | `rocm-doctor --help` succeeds after installation with no ROCm or GPU present. |
| PKG-004 | Installed CLI and `python -m rocm_doctor` expose equivalent behavior and exit codes. |
| PKG-005 | Package metadata declares no third-party runtime dependencies. |
| PKG-006 | Executable zipapp builds with the standard library and runs without package installation. |
| PKG-007 | Both distribution formats can operate as root or a regular user without privilege escalation. |
| PKG-008 | Installed CLI runs offline; absent external diagnostic utilities are handled gracefully. |
| PKG-009 | Installation documentation addresses Ubuntu's externally managed Python environments. |
| PKG-010 | MVP-2 supports `rocm-doctor --target llama.cpp` identically across distribution formats. |
| PKG-011 | The package supports the declared minimum Python version, verified by tests. |
| PKG-012 | Installation and uninstallation through pip do not alter ROCm or system configuration. |

Test installation from the built wheel rather than relying exclusively on editable installs. Packaging smoke tests should run without an AMD GPU; functional GPU verification remains governed by the MVP specifications.

## 12. Scope and non-goals

- No bundled ROCm drivers, runtime libraries, Python interpreter, or model weights.
- No automatic system package installation or modification.
- No dependency on PyTorch merely to run ROCm Doctor. Future target diagnostics may inspect PyTorch using the target environment's interpreter in a subprocess.
- No mandatory internet access during diagnostic execution.
- No Rust rewrite or native executable bundling required for the initial milestones.

The project's primary goal remains a lightweight, extensible diagnostic CLI that is simple to install and safe to execute in ephemeral development machines and regular developer environments alike.
