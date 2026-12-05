#!/usr/bin/env bash
# Add Diffusers to an existing ROCm PyTorch virtual environment.
set -euo pipefail

usage() {
    printf 'Usage: %s <venv-directory> <diffusers-version>\n' "${0##*/}"
    printf 'The environment must already contain ROCm PyTorch (see scripts/pytorch/install.sh).\n'
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# != 2 || -z $1 || ! $2 =~ ^[0-9][0-9A-Za-z._+!-]*$ ]]; then
    usage >&2
    exit 2
fi

venv_dir=$1
diffusers_version=$2
[[ $venv_dir == /* ]] || venv_dir="$PWD/$venv_dir"
venv_python="$venv_dir/bin/python"
if [[ ! -x $venv_python ]]; then
    printf 'Expected an existing virtual environment at %s\n' "$venv_dir" >&2
    exit 1
fi

torch_version=$("$venv_python" -I - <<'PY'
import sys

if sys.prefix == sys.base_prefix:
    sys.exit(f"Expected a virtual environment at {sys.executable}.")
try:
    import torch
except ImportError as exc:
    sys.exit(f"Cannot import PyTorch: {exc}. See scripts/pytorch/install.sh.")
if not torch.version.hip:
    sys.exit(f"PyTorch {torch.__version__} has no HIP support. Install a ROCm build first.")
print(torch.__version__)
PY
)

constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
# Keep the installed ROCm wheel when resolving Diffusers and Transformers.
printf 'torch==%s\n' "$torch_version" > "$constraints"
"$venv_python" -I -m pip install --constraint "$constraints" "diffusers==$diffusers_version" transformers

"$venv_python" -I - "$torch_version" <<'PY'
import sys

import torch

if torch.__version__ != sys.argv[1] or not torch.version.hip:
    sys.exit(f"PyTorch changed to {torch.__version__} (HIP {torch.version.hip}); expected {sys.argv[1]} with HIP.")

import diffusers
import transformers
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline

if not torch.cuda.is_available():
    sys.exit(f"PyTorch {torch.__version__} with HIP {torch.version.hip} cannot see a GPU.")

print(f"PyTorch {torch.__version__} | HIP {torch.version.hip}")
print(f"Diffusers {diffusers.__version__} | Transformers {transformers.__version__}")
print(f"Pipeline: {StableDiffusionPipeline.__name__} | GPU: {torch.cuda.get_device_name(0)}")
print(f"Interpreter: {sys.executable}")
PY
