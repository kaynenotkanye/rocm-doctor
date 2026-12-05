#!/usr/bin/env bash
# Stage the MVP-7 reference pipeline (about 1.5 GB) at a pinned revision.
set -euo pipefail

repository="nota-ai/bk-sdm-v2-tiny"
revision="68277af553777858cd47e133f92e4db47321bc74"
files=(
    "model_index.json 5d3fa2ab730f365513a6f9818959cdafec05ae2fdd74712bb22190de28e87200"
    "feature_extractor/preprocessor_config.json 4db495644e3e5bd8fcac52f70e7fc0b413c911086021acf73ac30e5911166e95"
    "scheduler/scheduler_config.json 11a31766f87f038929b0a9f902025dce58588fb5b837578727d4f3b77276a64e"
    "text_encoder/config.json 246e460c44d4668e8c1315a6b7812e9c1aa5631431e416fc2e6204183abfc960"
    "tokenizer/merges.txt 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"
    "tokenizer/special_tokens_map.json f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6"
    "tokenizer/tokenizer_config.json fdd524218f0554acb77cdecf36807c01f4d1ad2574fd6345d0bdef48873c3d14"
    "tokenizer/vocab.json e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"
    "unet/config.json 5457a38409592c645288d796e955151c83bab1a9998fa5042346821146c5672a"
    "vae/config.json c95174319cb1814f06578897b138dce55c22dc8d17ff771d47f96f10934ca8b5"
    "text_encoder/model.fp16.safetensors 681c555376658c81dc273f2d737a2aeb23ddb6d1d8e5b3a7064636d359a22668"
    "unet/diffusion_pytorch_model.fp16.safetensors 23a70270f3ee099bd42647944a2c9ad5e4eecc09eb4b9e193b0fac8898389591"
    "vae/diffusion_pytorch_model.fp16.safetensors c8b011e5a18c53888d51a81aa28223ddec87b450c14dc9650d9c3ebbcd17624e"
)

usage() {
    printf 'Usage: %s <destination-directory>\n' "${0##*/}"
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# != 1 || -z $1 ]]; then
    usage >&2
    exit 2
fi
dest=$1
[[ $dest == /* ]] || dest="$PWD/$dest"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | cut -d' ' -f1
}

partial=
trap 'if [[ -n $partial ]]; then rm -f "$partial"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for entry in "${files[@]}"; do
    read -r name expected <<< "$entry"
    target="$dest/$name"
    if [[ -d $target ]]; then
        printf 'Expected a file at %s, found a directory\n' "$target" >&2
        exit 1
    fi
    if [[ -f $target && $(sha256 "$target") == "$expected" ]]; then
        printf 'ok        %s (already present)\n' "$name"
        continue
    fi

    mkdir -p "${target%/*}"
    partial=$(mktemp "$target.part.XXXXXX")
    url="https://huggingface.co/$repository/resolve/$revision/$name"
    printf 'Downloading %s\n' "$name"
    curl --fail --location --retry 3 --silent --show-error --output "$partial" "$url"
    actual=$(sha256 "$partial")
    if [[ $actual != "$expected" ]]; then
        printf 'Checksum mismatch for %s: expected %s, got %s\n' "$name" "$expected" "$actual" >&2
        exit 1
    fi
    mv -f "$partial" "$target"
    partial=
    printf 'fetched   %s\n' "$name"
done

printf 'Model:    %s\nRevision: %s\nPath:     %s\n' "$repository" "$revision" "$(cd -- "$dest" && pwd -P)"
