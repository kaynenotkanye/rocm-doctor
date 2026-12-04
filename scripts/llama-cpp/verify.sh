#!/usr/bin/env bash
# Capture version and device evidence without starting inference or a server.
set -euo pipefail

if (( $# != 1 )) || [[ ! -d $1 ]]; then
    echo "Usage: $0 <llama.cpp build/bin directory>" >&2
    exit 2
fi
bin=$(cd -- "$1" && pwd -P)
evidence=$(mktemp -d "${TMPDIR:-/tmp}/llama-cpp-evidence.XXXXXXXX")
printf 'Evidence directory: %s\n' "$evidence"
if [[ -d $bin/../../.git ]] && git -C "$bin/../.." rev-parse --verify HEAD >/dev/null 2>/dev/null; then
    git -C "$bin/../.." rev-parse HEAD > "$evidence/commit.txt"
fi
status=0
for tool in llama-cli llama-server; do
    for probe in version list-devices; do
        rc=0
        timeout 30s "$bin/$tool" "--$probe" > "$evidence/$tool-$probe.log" 2>&1 || rc=$?
        printf '%s --%s exited %s\n' "$tool" "$probe" "$rc" | tee -a "$evidence/status.txt"
        cat "$evidence/$tool-$probe.log"
        if (( rc != 0 )); then status=1; fi
    done
done
echo "Inspect both device lists for your AMD GPU and HIP/ROCm backend evidence."
exit "$status"
