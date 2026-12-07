#!/usr/bin/env bash
# Install ComfyUI at a chosen revision into its own virtual environment on top of ROCm PyTorch.
# PROVISIONAL, delegated to the droplet agent: this layout and install order. The droplet agent also picks the
# revision. See MVP-5.md.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
# The upstream repository. github.com/comfyanonymous/ComfyUI redirects here.
comfyui_url=${COMFYUI_URL:-https://github.com/Comfy-Org/ComfyUI.git}
torch_index='https://download.pytorch.org/whl/rocm7.2'

usage() {
    printf 'Usage: %s <new-comfyui-directory> <git-tag-or-commit>\n' "${0##*/}"
    printf 'Creates <directory>/.venv with ROCm PyTorch (scripts/pytorch/install.sh), torchvision and torchaudio\n'
    printf 'from the ROCm index, then ComfyUI requirements.txt without replacing those builds.\n'
    printf 'Rerunning with the same directory reuses it only if this script created it.\n'
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# != 2 || -z $1 || ! $2 =~ ^[0-9A-Za-z][0-9A-Za-z._/-]*$ ]]; then
    usage >&2
    exit 2
fi

comfyui_dir=$1
ref=$2
[[ $comfyui_dir == /* ]] || comfyui_dir="$PWD/$comfyui_dir"
marker="$comfyui_dir/.rocm-doctor-comfyui"
venv_dir="$comfyui_dir/.venv"
venv_python="$venv_dir/bin/python"

if [[ -e $comfyui_dir || -L $comfyui_dir ]]; then
    if [[ ! -f $marker ]]; then
        printf 'Choose a new directory. %s exists and was not created by this script.\n' "$comfyui_dir" >&2
        exit 1
    fi
    git -C "$comfyui_dir" fetch --tags --quiet origin
else
    mkdir -p "$(dirname -- "$comfyui_dir")"
    git clone --quiet "$comfyui_url" "$comfyui_dir"
    # Keep the marker out of `git status` so the checkout still looks unmodified.
    printf '/.rocm-doctor-comfyui\n/.venv/\n' >> "$comfyui_dir/.git/info/exclude"
    touch "$marker"
fi
git -C "$comfyui_dir" -c advice.detachedHead=false checkout --quiet --detach "$ref"

"$repo_dir/scripts/pytorch/install.sh" "$venv_dir"
torch_version=$("$venv_python" -I -c 'import torch; print(torch.__version__)')

constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
printf 'torch==%s\n' "$torch_version" > "$constraints"
# Install the vision and audio builds that match the ROCm torch wheel. Plain PyPI wheels could replace it.
"$venv_python" -I -m pip install --index-url "$torch_index" --constraint "$constraints" torchvision torchaudio
"$venv_python" -I - >> "$constraints" <<'PY'
from importlib.metadata import version

for name in ("torchvision", "torchaudio"):
    print(f"{name}=={version(name)}")
PY
"$venv_python" -I -m pip install --constraint "$constraints" -r "$comfyui_dir/requirements.txt"
"$venv_python" -I -m pip check || printf 'pip check reported problems (recorded above).\n' >&2

"$venv_python" -I - "$torch_version" <<'PY'
import sys

import torch

if torch.__version__ != sys.argv[1] or not torch.version.hip:
    sys.exit(f"PyTorch changed to {torch.__version__} (HIP {torch.version.hip}); expected {sys.argv[1]} with HIP.")
import torchaudio
import torchvision

print(f"PyTorch {torch.__version__} | HIP {torch.version.hip}")
print(f"torchvision {torchvision.__version__} | torchaudio {torchaudio.__version__}")
print(f"Interpreter: {sys.executable}")
PY
printf 'ComfyUI %s at %s (commit %s)\n' "$ref" "$comfyui_dir" "$(git -C "$comfyui_dir" rev-parse HEAD)"
printf 'Check: rocm-doctor --target comfyui --target-path %q --python %q --deep\n' "$comfyui_dir" "$venv_python"
