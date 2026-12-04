#!/usr/bin/env bash
# Add Transformers and PEFT to a virtual environment that already has a ROCm build of PyTorch.
# Version pins are an open decision for MVP-6. Set TRANSFORMERS_VERSION and PEFT_VERSION to pin them.
# Otherwise pip picks the latest compatible releases, and the script prints what it installed.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
default_venv="$repo_dir/.venv-pytorch"

usage() {
    printf 'Usage: %s [venv-directory]\n' "${0##*/}"
    printf 'Default: .venv-pytorch in the repository root. The environment must already contain a ROCm build of PyTorch\n'
    printf '(see scripts/pytorch/install.sh). Optional pins: TRANSFORMERS_VERSION, PEFT_VERSION.\n'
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

# Record the installed torch so pip cannot replace the ROCm build with a CUDA or CPU wheel from PyPI.
torch_version=$("$venv_python" -I -c '
import sys
try:
    import torch
except ImportError:
    sys.exit("torch is not installed in this environment. Run scripts/pytorch/install.sh first.")
if not torch.version.hip:
    sys.exit(f"torch {torch.__version__} has no HIP support. Install a ROCm build first.")
print(torch.__version__)
')

constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
printf 'torch==%s\n' "$torch_version" > "$constraints"

transformers_spec="transformers${TRANSFORMERS_VERSION:+==$TRANSFORMERS_VERSION}"
peft_spec="peft${PEFT_VERSION:+==$PEFT_VERSION}"
"$venv_python" -I -m pip install --no-cache-dir --constraint "$constraints" "$transformers_spec" "$peft_spec"

"$venv_python" -I - "$torch_version" <<'PY'
import sys

import peft
import torch
import transformers

if torch.__version__ != sys.argv[1] or not torch.version.hip:
    sys.exit(f"torch changed to {torch.__version__} (HIP {torch.version.hip}); expected {sys.argv[1]}.")
print(f"PyTorch {torch.__version__} | HIP {torch.version.hip}")
print(f"Transformers {transformers.__version__} | PEFT {peft.__version__}")
print(f"Interpreter: {sys.executable}")
PY
