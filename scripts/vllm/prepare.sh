#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/stack.sh"
usage() { echo "Usage: ${0##*/} [--wheelhouse DIRECTORY]"; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# )) && ! [[ $# == 2 && $1 == --wheelhouse && -n ${2:-} ]]; then usage >&2; exit 2; fi
command -v uv >/dev/null || { echo "Install uv and put it on PATH." >&2; exit 1; }
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
printf '%s\n' "$requirement" > "$temp/requirements.in"
# AMD publishes this small Python metapackage as source so its build can
# select device dependencies. Target the MI300X explicitly on a GPU-less Mac.
rocm_url=https://stable.repo.amd.com/rocm/whl-next/rocm/rocm-10.0.0.tar.gz
rocm_sha256=65b5982249612a310135f5e061b9f28909e8ad718a1ddb3f1abba92298b7216b
ROCM_SDK_TARGET_FAMILY=gfx942 SOURCE_DATE_EPOCH=315532800 python3 -m pip --isolated wheel \
    --no-cache-dir --no-deps --wheel-dir "$temp" "$rocm_url#sha256=$rocm_sha256" >&2
args=(--find-links "$temp" --python-version 3.12 --python-platform x86_64-manylinux_2_39 --only-binary :all:
      --index "$index" --index-strategy first-index --no-python-downloads --no-config)
if (( $# == 0 )); then
    uv pip compile "${args[@]}" --no-annotate "$temp/requirements.in"
else
    uv pip compile "${args[@]}" --generate-hashes "$temp/requirements.in" -o "$temp/pylock.toml" > /dev/null
    python3 "$here/wheelhouse.py" prepare "$2" "$temp/pylock.toml"
fi
