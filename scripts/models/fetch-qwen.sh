#!/usr/bin/env bash
# Stage the MVP-6.5 reference model, Qwen/Qwen2.5-0.5B-Instruct, at a pinned revision with verified checksums.
# Only the files needed to load the model are fetched (about 1 GB). The QLoRA probe uses synthetic token IDs, so
# the tokenizer is opt-in for offline text inference. Files that already match their checksum are not downloaded again.
#
# Models on the droplet live under /models/, which must be writable by the user running this script.
set -euo pipefail

repository="Qwen/Qwen2.5-0.5B-Instruct"
revision="7ae557604adf67be50417f59c2c2f167def9a775"
default_dest="/models/Qwen2.5-0.5B-Instruct"
# SHA-256 checksums at the pinned revision, recorded on 2026-12-04.
files=(
    "config.json 18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
    "generation_config.json e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6"
    "LICENSE 832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"
    "model.safetensors fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
)

usage() {
    printf 'Usage: %s [--check-only] [--with-tokenizer] [destination-directory]\nDefault: %s\n' "${0##*/}" "$default_dest"
}
check_only=false
with_tokenizer=false
while (( $# )); do
    case "$1" in
        --check-only) check_only=true ;;
        --with-tokenizer) with_tokenizer=true ;;
        -h|--help) usage; exit 0 ;;
        *) break ;;
    esac
    shift
done
if "$with_tokenizer"; then
    files+=(
        "tokenizer.json c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
        "tokenizer_config.json 5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
        "vocab.json ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
        "merges.txt 599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
    )
fi
if (( $# > 1 )) || [[ $# == 1 && ( -z $1 || $1 == -* ) ]]; then
    usage >&2
    exit 2
fi
dest=${1:-$default_dest}

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

if ! "$check_only"; then mkdir -p "$dest"; fi
failed=false
for entry in "${files[@]}"; do
    read -r name expected <<< "$entry"
    target="$dest/$name"
    if [[ -f $target && $(sha256 "$target") == "$expected" ]]; then
        printf 'ok        %s (already present)\n' "$name"
        continue
    fi
    if "$check_only"; then
        printf 'Missing or damaged model file: %s\n' "$target" >&2
        failed=true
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

if "$failed"; then exit 1; fi

printf 'Model:    %s\nRevision: %s\nPath:     %s\n' "$repository" "$revision" "$(cd -- "$dest" && pwd -P)"
for entry in "${files[@]}"; do
    read -r name expected <<< "$entry"
    printf 'sha256    %s  %s\n' "$expected" "$name"
done
