#!/usr/bin/env bash
# Install the ROCm PyTorch build used to validate MVP-4.
set -euo pipefail

torch_version='2.14.1+rocm7.2'
torch_index='https://download.pytorch.org/whl/rocm7.2'
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
default_venv="$repo_dir/.venv-pytorch"

usage() {
    printf 'Usage: %s [venv-directory]\n' "${0##*/}"
    printf 'Default: .venv-pytorch in the repository root. Set PYTHON_BIN to select the base interpreter (default: python3.12).\n'
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# > 1 )) || [[ $# == 1 && -z $1 ]]; then
    usage >&2
    exit 2
fi

venv_dir=${1:-$default_venv}
# Turn relative paths into absolute paths before passing them to Python.
[[ $venv_dir == /* ]] || venv_dir="$PWD/$venv_dir"
if [[ ! -f "$venv_dir/pyvenv.cfg" ]]; then
    if [[ -e "$venv_dir" || -L "$venv_dir" ]]; then
        printf 'Choose a new directory or an existing virtual environment: %s\n' "$venv_dir" >&2
        exit 1
    fi
    "${PYTHON_BIN:-python3.12}" -m venv "$venv_dir"
fi

venv_python="$venv_dir/bin/python"
if ! "$venv_python" -I -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)'; then
    printf 'Expected a working virtual environment at %s\n' "$venv_dir" >&2
    exit 1
fi
if ! "$venv_python" -I -m pip --version >/dev/null 2>&1; then
    "$venv_python" -I -m ensurepip --upgrade
fi
"$venv_python" -I -m pip install --index-url "$torch_index" --no-cache-dir "torch==$torch_version"
"$venv_python" -I - "$torch_version" <<'PY'
import sys

import torch

if torch.__version__ != sys.argv[1] or not torch.version.hip:
    sys.exit(f"Expected torch {sys.argv[1]} with HIP, got {torch.__version__} (HIP {torch.version.hip}).")
print(f"PyTorch {torch.__version__} | HIP {torch.version.hip}")
print(f"Interpreter: {sys.executable}")
PY
