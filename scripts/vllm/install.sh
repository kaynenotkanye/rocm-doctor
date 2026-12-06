#!/usr/bin/env bash
# PROVISIONAL wheel and dedicated environment for MVP-9. See MVP-9.md.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
usage() { echo "Usage: ${0##*/} [NEW_VENV_DIRECTORY] (default: $repo/.venv-vllm; PYTHON_BIN selects Python 3.12)"; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# > 1 )) || [[ $# == 1 && -z $1 ]]; then usage >&2; exit 2; fi
venv=${1:-"$repo/.venv-vllm"}
[[ $venv == /* ]] || venv="$PWD/$venv"
python=${PYTHON_BIN:-python3.12}
marker="$venv/.rocm-doctor-vllm"
if [[ -e $venv || -L $venv ]]; then
    [[ -f $marker ]] || { echo "Choose a new directory for the vLLM environment: $venv" >&2; exit 1; }
fi
if [[ -x "$venv/bin/python" ]]; then python="$venv/bin/python"; fi
"$python" -I - <<'PY'
import platform
import sys

if (sys.implementation.name, sys.version_info[:2], sys.platform, platform.machine()) != (
    "cpython", (3, 12), "linux", "x86_64"
):
    sys.exit("This ROCm wheel requires Linux x86_64 and CPython 3.12.")
PY
if [[ ! -f $marker ]]; then
    mkdir -p "$(dirname "$venv")"
    mkdir "$venv"
    touch "$marker"
fi
if [[ ! -x "$venv/bin/pip" ]]; then
    "$python" -m venv "$venv" || { echo "On Ubuntu, install python3.12-venv and retry." >&2; exit 1; }
fi
python="$venv/bin/python"
"$python" -I -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)'
if [[ ! -x "$venv/bin/uv" ]]; then
    "$python" -I -m pip install uv
fi
index=https://wheels.vllm.ai/rocm/0.34.0/rocm100/
"$venv/bin/uv" pip install --python "$python" --index "$index" --index-strategy first-index \
    --only-binary vllm 'vllm==0.34.0+rocm100'
"$venv/bin/uv" pip check --python "$python"
printf 'Installed CLI: %s/bin/vllm\nVerify: %q %q\n' "$venv" "$repo/scripts/vllm/verify.sh" "$venv"
