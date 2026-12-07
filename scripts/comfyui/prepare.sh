#!/usr/bin/env bash
# Install the Ubuntu packages that scripts/comfyui/install.sh and scripts/droplet/mvp5-session.sh need,
# and check that ROCm can see the GPU. Nothing here is specific to a ComfyUI revision.
set -euo pipefail

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    printf 'Usage: %s\nInstalls python3.12-venv, git, curl, util-linux (unshare), and iproute2 (ip) with apt-get.\n' "${0##*/}"
    printf 'Runs sudo -n when not root, so it fails instead of waiting for a password.\n'
    exit 0
fi
if (( $# )); then
    printf 'Usage: %s\n' "${0##*/}" >&2
    exit 2
fi

apt=(env DEBIAN_FRONTEND=noninteractive apt-get)
if (( EUID != 0 )); then
    apt=(sudo -n "${apt[@]}")
fi
"${apt[@]}" update
"${apt[@]}" install -y ca-certificates curl git iproute2 python3 python3.12-venv util-linux

missing=0
for tool in git curl unshare ip python3 python3.12; do
    if ! command -v "$tool" >/dev/null; then
        printf 'Missing %s after installation.\n' "$tool" >&2
        missing=1
    fi
done
if ! python3.12 -c 'import ensurepip, venv' 2>/dev/null; then
    printf 'python3.12 cannot create virtual environments. Check the python3.12-venv package.\n' >&2
    missing=1
fi
(( missing == 0 )) || exit 1

export PATH="${ROCM_PATH:-/opt/rocm}/bin:$PATH"
if ! command -v rocminfo >/dev/null; then
    printf 'Missing rocminfo. Install ROCm or set ROCM_PATH.\n' >&2
    exit 1
fi
if ! rocminfo | grep -E '^[[:space:]]*Name:[[:space:]]+gfx[[:alnum:]]+'; then
    printf 'rocminfo did not report an AMD GPU architecture. Check GPU access on this host.\n' >&2
    exit 1
fi
python3.12 --version
git --version
