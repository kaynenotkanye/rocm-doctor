#!/usr/bin/env bash
# Build the latest published release, or pin a tag with LLAMA_CPP_TAG.
set -euo pipefail

export PATH="${ROCM_PATH:-/opt/rocm}/bin:$PATH"
tag=${LLAMA_CPP_TAG:-}
if [[ -z $tag ]]; then
    tag=$(curl -fsSL --retry 3 https://api.github.com/repos/ggml-org/llama.cpp/releases/latest |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])')
fi
if [[ ! $tag =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
    echo "Unexpected release tag: $tag" >&2
    exit 1
fi

root=${LLAMA_CPP_ROOT:-$HOME/src/llama.cpp-releases}
src=$root/$tag
mkdir -p -- "$root"
if [[ ! -e $src ]]; then
    git clone --branch "$tag" --depth 1 https://github.com/ggml-org/llama.cpp.git "$src"
elif [[ ! -d $src/.git ]] ||
     [[ $(git -C "$src" remote get-url origin) != https://github.com/ggml-org/llama.cpp.git ]] ||
     [[ $(git -C "$src" rev-parse HEAD) != "$(git -C "$src" rev-parse --verify "refs/tags/$tag^{commit}")" ]] ||
     [[ -n $(git -C "$src" status --porcelain --untracked-files=normal) ]]; then
    echo "Expected a clean upstream $tag checkout at $src. Set LLAMA_CPP_ROOT to use another directory." >&2
    exit 1
fi

llvm_dir=$(hipconfig -l)
hip_path=$(hipconfig -R)
HIPCXX="$llvm_dir/clang" HIP_PATH="$hip_path" cmake -S "$src" -B "$src/build" \
    -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$src/build" --config Release --target llama-cli llama-server --parallel "${BUILD_JOBS:-4}"
printf 'Built %s (%s)\n' "$tag" "$(git -C "$src" rev-parse HEAD)"
printf 'Executable directory: %s\n' "$src/build/bin"
