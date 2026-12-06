#!/usr/bin/env bash
# Install the two upstream release archives used in MVP-8.
set -euo pipefail
version=v0.40.21
usage() { echo "Usage: ${0##*/} [PREFIX] (default: ~/.local/ollama-$version)"; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# > 1 )) || [[ $# == 1 && -z $1 ]]; then usage >&2; exit 2; fi
prefix=${1:-"$HOME/.local/ollama-$version"}
[[ $prefix == /* ]] || prefix="$PWD/$prefix"

has_runtime() {
    [[ -f "$1/bin/ollama" && -x "$1/bin/ollama" ]] || return 1
    local library
    for library in "$1"/lib/ollama/rocm*/libamdhip64.so*; do
        if [[ -s $library && -f $library ]]; then return 0; fi
    done
    return 1
}

if [[ -e $prefix || -L $prefix ]]; then
    if [[ -f "$prefix/.rocm-doctor-release" && $(cat "$prefix/.rocm-doctor-release") == "$version" ]] && has_runtime "$prefix"; then
        echo "Reusing Ollama $version at $prefix"
        exit 0
    fi
    echo "Existing prefix is incomplete or belongs to another installation: $prefix" >&2
    exit 1
fi

for tool in curl tar zstd sha256sum python3; do
    command -v "$tool" >/dev/null || { echo "Missing required command: $tool" >&2; exit 1; }
done
mkdir -p "$(dirname "$prefix")"
stage=$(mktemp -d "$(dirname "$prefix")/.ollama-install.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$stage/root"
fetch() {
    local name=$1 digest=$2
    echo "Downloading $name"
    curl --fail --location --retry 3 --silent --show-error --output "$stage/archive" \
        "https://github.com/ollama/ollama/releases/download/$version/$name"
    (cd "$stage" && printf '%s  archive\n' "$digest" | sha256sum -c -)
    zstd -dc "$stage/archive" | tar -xf - -C "$stage/root"
    rm "$stage/archive"
}
fetch ollama-linux-amd64.tar.zst cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b
fetch ollama-linux-amd64-rocm.tar.zst 84e990b5d562ae4dee488353e5fa3de92e8a4e7ab9da92380b3211598e83c304
has_runtime "$stage/root" || { echo "Archives lack the expected executable or ROCm library" >&2; exit 1; }
echo "$version" > "$stage/root/.rocm-doctor-release"
python3 -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$stage/root" "$prefix"
echo "Installed Ollama $version at $prefix"
