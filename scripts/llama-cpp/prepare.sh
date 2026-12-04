#!/usr/bin/env bash
# Install Ubuntu build tools and check the existing ROCm development environment.
set -euo pipefail

apt=(apt-get)
if (( EUID != 0 )); then
    apt=(sudo apt-get)
fi
"${apt[@]}" update
"${apt[@]}" install -y build-essential ca-certificates cmake curl git python3 libssl-dev

export PATH="${ROCM_PATH:-/opt/rocm}/bin:$PATH"
for tool in hipconfig hipcc rocminfo; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. Install the development tools for your ROCm release or set ROCM_PATH." >&2
        exit 1
    fi
done
hipconfig -R
hipcc --version
agents=$(rocminfo)
if ! grep -E '^[[:space:]]*Name:[[:space:]]+gfx[[:alnum:]]+' <<< "$agents"; then
    echo "rocminfo did not report an AMD GPU architecture. Check GPU access on this host." >&2
    exit 1
fi
