#!/usr/bin/env bash
# Stage the MVP-6.5 reference model, Qwen/Qwen2.5-0.5B-Instruct, at a pinned revision with verified checksums.
# Only the files needed to load the model are fetched (about 1 GB). The QLoRA probe uses synthetic token IDs, so
# no tokenizer files are needed. Files that already match their checksum are not downloaded again.
#
# PROVISIONAL: the default destination is an open decision (persistent storage is not settled; see MVP-6.5.md).
set -euo pipefail

repository="Qwen/Qwen2.5-0.5B-Instruct"
revision="7ae557604adf67be50417f59c2c2f167def9a775"
default_dest="$HOME/models/Qwen2.5-0.5B-Instruct"
# SHA-256 checksums at the pinned revision, recorded on 2026-12-04.
files=(
    "config.json 18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
    "generation_config.json e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6"
    "LICENSE 832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"
    "model.safetensors fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
)

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    printf 'Usage: %s [destination-directory]\nDefault: %s\n' "${0##*/}" "$default_dest"
    exit 0
fi
if (( $# > 1 )) || [[ $# == 1 && -z $1 ]]; then
    printf 'Usage: %s [destination-directory]\n' "${0##*/}" >&2
    exit 2
fi
dest=${1:-$default_dest}

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

mkdir -p "$dest"
for entry in "${files[@]}"; do
    read -r name expected <<< "$entry"
    target="$dest/$name"
    if [[ -f $target && $(sha256 "$target") == "$expected" ]]; then
        printf 'ok        %s (already present)\n' "$name"
        continue
    fi
    url="https://huggingface.co/$repository/resolve/$revision/$name"
    curl --fail --location --retry 3 --silent --show-error --output "$target.part" "$url"
    actual=$(sha256 "$target.part")
    if [[ $actual != "$expected" ]]; then
        rm -f "$target.part"
        printf 'Checksum mismatch for %s: expected %s, got %s\n' "$name" "$expected" "$actual" >&2
        exit 1
    fi
    mv "$target.part" "$target"
    printf 'fetched   %s\n' "$name"
done

printf 'Model:    %s\nRevision: %s\nPath:     %s\n' "$repository" "$revision" "$(cd -- "$dest" && pwd -P)"
for entry in "${files[@]}"; do
    read -r name expected <<< "$entry"
    printf 'sha256    %s  %s\n' "$expected" "$name"
done
