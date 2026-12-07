#!/usr/bin/env bash
# One scripted droplet session for MVP-5 (ComfyUI).
# Installs ComfyUI at a chosen revision, runs ROCm Doctor, and collects the measurements listed under
# "Droplet scouting run" in MVP-5.md. Every step's output goes to a log directory plus a .tar.gz for copying back.
# Steps keep going after a failure so one session collects as much evidence as possible.
#
# Usage: scripts/droplet/mvp5-session.sh [git-tag-or-commit]
# The revision defaults to the newest v* release tag upstream, recorded in the logs. The maintainer has left the
# choice to the agent running the session: record which revision was used and why in MVP-5.md.
# Environment: COMFYUI_DIR selects the installation (default: ~/ComfyUI-rocm-doctor, created by
#              scripts/comfyui/install.sh with its own .venv).
# Run from any directory on an Ubuntu AMD GPU droplet, as the user who runs GPU workloads.
# Step 00 runs scripts/comfyui/prepare.sh, which needs root or passwordless sudo for apt-get.
set -uo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
comfyui_dir=${COMFYUI_DIR:-$HOME/ComfyUI-rocm-doctor}
comfyui_url=${COMFYUI_URL:-https://github.com/Comfy-Org/ComfyUI.git}
venv_python="$comfyui_dir/.venv/bin/python"
log_dir="$repo_dir/session-logs/mvp5-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$log_dir"
summary="$log_dir/summary.txt"
doctor=(env PYTHONPATH="$repo_dir/src" python3 -m rocm_doctor)
target=(--target comfyui --target-path "$comfyui_dir" --python "$venv_python")

run() {
    local name=$1
    shift
    local started=$SECONDS rc=0
    printf '==> %-28s ' "$name"
    "$@" > "$log_dir/$name.log" 2>&1 || rc=$?
    local seconds=$((SECONDS - started))
    printf 'exit %-3s %5ss\n' "$rc" "$seconds"
    printf '%-28s exit %-3s %5ss\n' "$name" "$rc" "$seconds" >> "$summary"
    if (( rc != 0 )) && [[ $name != *doctor* ]]; then
        tail -n 15 "$log_dir/$name.log" | sed 's/^/    /'
    fi
    return 0
}

# Report a ROCm Doctor JSON log as one verdict line plus every ComfyUI finding and any FAIL or ERROR.
show_findings() {
    python3 - "$1" <<'PY' | sed 's/^/    /'
import json
import sys

try:
    report = json.load(open(sys.argv[1], encoding="utf-8"))
except (OSError, ValueError) as exc:
    sys.exit(f"no JSON report: {exc}")
print(f"verdict {report['verdict']} | {report['verification_level']} | {report['summary']}")
for finding in report["findings"]:
    if finding["status"] in ("FAIL", "ERROR") or finding["id"].startswith("comfyui."):
        print(f"[{finding['status']}] {finding['id']}: {finding['message']}")
        if finding["status"] in ("FAIL", "ERROR", "WARN"):
            for line in finding["evidence"][:5]:
                print(f"    {line[:300]}")
PY
}

doctor_step() {
    local name=$1
    shift
    run "$name" "${doctor[@]}" "$@" --json
    show_findings "$log_dir/$name.log"
}

no_gpu() {
    HIP_VISIBLE_DEVICES=-1 "$@"
}

# Run a command without network access, with only the loopback interface up.
offline() {
    local unshare_flags=-rn
    (( EUID == 0 )) && unshare_flags=-n
    unshare "$unshare_flags" sh -c 'ip link set lo up && exec "$@"' offline "$@"
}

# Hardware and software identity. Deliberately omits the hostname.
system_info() {
    date -u
    uname -srm
    grep -E '^(NAME|VERSION)=' /etc/os-release
    python3 --version
    echo "CPUs: $(nproc)"
    free -g
    df -h "$repo_dir" "$HOME"
    cat /opt/rocm/.info/version
    rocminfo | grep -E 'Marketing Name|gfx' | sort -u
    git -C "$repo_dir" rev-parse HEAD
    return 0
}

comfyui_ref() {
    if [[ -n ${COMFYUI_REF:-} ]]; then
        printf 'ComfyUI ref: %s (passed in)\n' "$COMFYUI_REF"
        return 0
    fi
    git ls-remote --tags --refs "$comfyui_url" 'v*' | sed 's|.*refs/tags/||' > "$log_dir/upstream-tags.txt" || return 1
    COMFYUI_REF=$(grep -E '^v[0-9]+(\.[0-9]+)*$' "$log_dir/upstream-tags.txt" | sort -V | tail -n 1)
    [[ -n $COMFYUI_REF ]] || return 1
    printf 'ComfyUI ref: %s (newest release tag)\n' "$COMFYUI_REF"
}

# Files in the installation outside .venv and .git, to detect writes by the doctor.
tree_listing() {
    (cd "$comfyui_dir" && find . -path ./.venv -prune -o -path ./.git -prune -o -type f -printf '%P %s %T@\n' | sort)
}

# Launch flags the doctor uses. A missing flag makes ComfyUI exit with a usage error.
comfyui_help() {
    local help flag missing=0
    help=$(cd "$comfyui_dir" && "$venv_python" -B main.py --help) || return 1
    printf '%s\n' "$help"
    for flag in --listen --port --disable-all-custom-nodes --user-directory --input-directory --output-directory \
                --temp-directory --base-directory --cpu; do
        if grep -q -- "$flag" <<< "$help"; then
            printf 'FLAG present: %s\n' "$flag"
        else
            printf 'FLAG missing: %s\n' "$flag"
            missing=1
        fi
    done
    return "$missing"
}

# Import ComfyUI's device management outside main.py, with a bogus argument that argparse would reject.
# Exit 0 and a device line mean the import leaves argument parsing off, which the doctor relies on.
import_probe() {
    local scratch
    scratch=$(mktemp -d)
    (cd "$scratch" && "$venv_python" -B - "$comfyui_dir" --rocm-doctor-bogus-flag <<'PY'
import sys
import time

sys.path.insert(0, sys.argv[1])
started = time.monotonic()
import comfy.model_management as mm

device = mm.get_torch_device()
print(f"import seconds: {time.monotonic() - started:.1f}")
print(f"device: {device} | type {device.type} | index {device.index}")
print(f"name: {mm.get_torch_device_name(device)}")
print(f"total memory: {mm.get_total_memory(device)}")
print(f"vram_state: {mm.vram_state.name} | cpu_state: {mm.cpu_state.name} | is_amd: {mm.is_amd()}")
PY
    )
    local rc=$?
    printf 'scratch contents after import: %s\n' "$(find "$scratch" -mindepth 1 | head -n 20 | tr '\n' ' ')"
    rm -rf "$scratch"
    return "$rc"
}

# Start ComfyUI the way the doctor does and save the raw /system_stats response and startup time.
raw_server() {
    local name=$1 scratch port pid started rc=1
    scratch=$(mktemp -d)
    mkdir -p "$scratch"/{user,input,output,temp}
    port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    started=$(date +%s%N)
    (cd "$scratch" && exec setsid "$venv_python" "$comfyui_dir/main.py" --listen 127.0.0.1 --port "$port" \
        --disable-all-custom-nodes --user-directory "$scratch/user" --input-directory "$scratch/input" \
        --output-directory "$scratch/output" --temp-directory "$scratch/temp") > "$log_dir/$name-server.log" 2>&1 &
    pid=$!
    for ((i = 0; i < 600; i++)); do
        if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/system_stats" \
                -o "$log_dir/$name-system_stats.json" 2>/dev/null; then
            printf 'ready after %s ms\n' "$(( ($(date +%s%N) - started) / 1000000 ))"
            rc=0
            break
        fi
        kill -0 "$pid" 2>/dev/null || { echo "server exited"; break; }
        sleep 0.5
    done
    kill -TERM -- "-$pid" 2>/dev/null
    for ((i = 0; i < 100; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -KILL -- "-$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    python3 -m json.tool "$log_dir/$name-system_stats.json" 2>/dev/null
    printf 'scratch contents: %s\n' "$(cd "$scratch" && find . -mindepth 1 | head -n 40 | tr '\n' ' ')"
    rm -rf "$scratch"
    return "$rc"
}

printf 'Logs: %s\n' "$log_dir"
run 00-prepare             "$repo_dir/scripts/comfyui/prepare.sh"
if ! grep -q 'exit 0 ' <(tail -n 1 "$summary"); then
    printf 'Preparation failed. Run scripts/comfyui/prepare.sh as root or with sudo, then rerun this session.\n'
fi
run 01-system-info          system_info
run 02-comfyui-ref          comfyui_ref
COMFYUI_REF=$(sed -n 's/^ComfyUI ref: \([^ ]*\).*/\1/p' "$log_dir/02-comfyui-ref.log")
run 03-comfyui-install      "$repo_dir/scripts/comfyui/install.sh" "$comfyui_dir" "${COMFYUI_REF:-missing-ref}"
run 04-comfyui-help         comfyui_help
grep '^FLAG' "$log_dir/04-comfyui-help.log" | sed 's/^/    /'
tree_listing > "$log_dir/tree-before.txt"
run 05-import-probe         import_probe
doctor_step 06-doctor-core
doctor_step 07-doctor-comfyui-env    "${target[@]}"
doctor_step 08-doctor-comfyui-deep   "${target[@]}" --deep
# A second deep run shows how much of the first run's time was one-time cost (file cache and GPU kernel setup).
doctor_step 09-doctor-deep-repeat    "${target[@]}" --deep
# Expected failures: each should exit 1 with a clear finding instead of crashing or hanging.
run 10-doctor-no-gpu        no_gpu "${doctor[@]}" "${target[@]}" --deep --json
show_findings "$log_dir/10-doctor-no-gpu.log"
doctor_step 11-doctor-bad-path       --target comfyui --target-path "$log_dir/no-such-comfyui" \
    --python "$venv_python" --deep
# Startup must not need the network.
run 12-doctor-offline       offline "${doctor[@]}" "${target[@]}" --deep --json
show_findings "$log_dir/12-doctor-offline.log"
tree_listing > "$log_dir/tree-after.txt"
run 13-tree-unchanged       diff "$log_dir/tree-before.txt" "$log_dir/tree-after.txt"
# Raw server responses for the test fixtures, with the GPU visible and with it hidden.
run 14-raw-server           raw_server 14-raw
run 15-raw-server-no-gpu    no_gpu raw_server 15-raw-no-gpu
run 16-pip-freeze           "$venv_python" -I -m pip freeze
run 17-comfyui-revision     git -C "$comfyui_dir" log -1 --format='%H %cI %s' --decorate

tar -czf "$log_dir.tar.gz" -C "$(dirname -- "$log_dir")" "$(basename -- "$log_dir")"
printf '\nSummary:\n'
cat "$summary"
printf '\nCopy back: %s\n' "$log_dir.tar.gz"
