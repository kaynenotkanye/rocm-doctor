#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
usage() { echo "Usage: ${0##*/} [VENV_DIRECTORY]"; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# > 1 )) || [[ $# == 1 && -z $1 ]]; then usage >&2; exit 2; fi
python="${1:-"$here/../../.venv-vllm"}/bin/python"
[[ -x $python ]] || { echo "Missing environment interpreter: $python" >&2; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec "$python" -I -B "$here/verify_worker.py"
