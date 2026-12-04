#!/usr/bin/env bash
# Add the bitsandbytes 4-bit backend to the PEFT environment for MVP-6.5 (QLoRA).
# Prerequisites: scripts/pytorch/install.sh, then scripts/peft/install.sh, in the same environment.
#
# PROVISIONAL: which bitsandbytes build to use is an open decision (see MVP-6.5.md). By default pip installs the
# latest release from PyPI. Set BITSANDBYTES_SPEC to try another build, for example a pinned release
# ("bitsandbytes==X.Y.Z") or a wheel URL, without editing this script.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
default_venv="$repo_dir/.venv-pytorch"
bitsandbytes_spec=${BITSANDBYTES_SPEC:-bitsandbytes}

usage() {
    printf 'Usage: %s [venv-directory]\n' "${0##*/}"
    printf 'Default: .venv-pytorch in the repository root. The environment must already contain a ROCm build of PyTorch,\n'
    printf 'Transformers and PEFT (run scripts/pytorch/install.sh, then scripts/peft/install.sh).\n'
    printf 'Optional: BITSANDBYTES_SPEC selects the bitsandbytes build (default: bitsandbytes).\n'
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
[[ $venv_dir == /* ]] || venv_dir="$PWD/$venv_dir"
venv_python="$venv_dir/bin/python"
if [[ ! -x $venv_python ]] || ! "$venv_python" -I -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)'; then
    printf 'Expected an existing virtual environment at %s\n' "$venv_dir" >&2
    exit 1
fi

# Require the earlier layers, and record torch so pip cannot replace the ROCm build.
torch_version=$("$venv_python" -I -c '
import importlib.util
import sys
try:
    import torch
except ImportError:
    sys.exit("torch is not installed in this environment. Run scripts/pytorch/install.sh first.")
if not torch.version.hip:
    sys.exit(f"torch {torch.__version__} has no HIP support. Install a ROCm build first.")
missing = [name for name in ("transformers", "peft") if importlib.util.find_spec(name) is None]
if missing:
    sys.exit("Missing " + " and ".join(missing) + ". Run scripts/peft/install.sh first.")
print(torch.__version__)
')

constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
printf 'torch==%s\n' "$torch_version" > "$constraints"
"$venv_python" -I -m pip install --no-cache-dir --constraint "$constraints" "$bitsandbytes_spec"

"$venv_python" -I - "$torch_version" <<'PY'
import sys

import torch

if torch.__version__ != sys.argv[1] or not torch.version.hip:
    sys.exit(f"torch changed to {torch.__version__} (HIP {torch.version.hip}); expected {sys.argv[1]}.")
import bitsandbytes

print(f"PyTorch {torch.__version__} | HIP {torch.version.hip}")
print(f"bitsandbytes {bitsandbytes.__version__}")
print(f"Interpreter: {sys.executable}")
PY
