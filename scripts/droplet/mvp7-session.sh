#!/usr/bin/env bash
# One scripted droplet session for MVP-7 (Diffusers).
# Installs the environment in layers, stages the reference model, runs ROCm Doctor and the measurements for the open
# decisions in MVP-7.md, and saves every step's output to a log directory plus a .tar.gz for copying back.
# Steps keep going after a failure so one session collects as much evidence as possible.
#
# Usage: scripts/droplet/mvp7-session.sh [model-directory]
# Environment: DIFFUSERS_VERSION pins Diffusers (default: the latest release on PyPI, recorded in the logs).
#              VENV_DIR selects the virtual environment (default: .venv-pytorch in the repository, shared with
#              PyTorch and PEFT).
# The model defaults to /models/bk-sdm-v2-tiny, so /models must be writable by the user running the session.
# Run from any directory on an Ubuntu AMD GPU droplet, as the user who runs GPU workloads.
set -uo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
venv_dir=${VENV_DIR:-$repo_dir/.venv-pytorch}
model_dir=${1:-/models/bk-sdm-v2-tiny}
log_dir="$repo_dir/session-logs/mvp7-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$log_dir"
summary="$log_dir/summary.txt"
doctor=(env PYTHONPATH="$repo_dir/src" python3 -m rocm_doctor)

run() {
    local name=$1
    shift
    local started=$SECONDS rc=0
    printf '==> %-26s ' "$name"
    "$@" > "$log_dir/$name.log" 2>&1 || rc=$?
    local seconds=$((SECONDS - started))
    printf 'exit %-3s %5ss\n' "$rc" "$seconds"
    printf '%-26s exit %-3s %5ss\n' "$name" "$rc" "$seconds" >> "$summary"
    if (( rc != 0 )) && [[ $name != *doctor* ]]; then
        tail -n 15 "$log_dir/$name.log" | sed 's/^/    /'
    fi
    return 0
}

# Report a ROCm Doctor JSON log as one verdict line plus any FAIL or ERROR findings.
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
    if finding["status"] in ("FAIL", "ERROR"):
        print(f"[{finding['status']}] {finding['id']}: {finding['message']}")
        for line in finding["evidence"][:3]:
            print(f"    {line[:300]}")
PY
}

doctor_step() {
    local name=$1
    shift
    run "$name" "${doctor[@]}" "$@" --json
    show_findings "$log_dir/$name.log"
}

# Run ROCm Doctor with every HIP device hidden.
no_gpu_doctor() {
    HIP_VISIBLE_DEVICES=-1 "${doctor[@]}" "$@"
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

diffusers_version() {
    if [[ -z ${DIFFUSERS_VERSION:-} ]]; then
        DIFFUSERS_VERSION=$(python3 -I -c 'import json, urllib.request
with urllib.request.urlopen("https://pypi.org/pypi/diffusers/json", timeout=30) as response:
    print(json.load(response)["info"]["version"])') || return 1
    fi
    printf 'Diffusers version: %s\n' "$DIFFUSERS_VERSION"
}

printf 'Logs: %s\n' "$log_dir"
run 01-system-info          system_info
run 02-diffusers-version    diffusers_version
DIFFUSERS_VERSION=$(sed -n 's/^Diffusers version: //p' "$log_dir/02-diffusers-version.log")
run 03-pytorch-install      "$repo_dir/scripts/pytorch/install.sh" "$venv_dir"
run 04-diffusers-install    "$repo_dir/scripts/diffusers/install.sh" "$venv_dir" "$DIFFUSERS_VERSION"
run 05-fetch-model          "$repo_dir/scripts/models/fetch-bk-sdm.sh" "$model_dir"
doctor_step 06-doctor-core
doctor_step 07-doctor-diffusers-env  --target diffusers --python "$venv_dir/bin/python"
doctor_step 08-doctor-diffusers-deep --target diffusers --python "$venv_dir/bin/python" --deep --model "$model_dir"
# A second deep run shows how much of the first run's time was one-time cost (file cache and GPU kernel setup).
doctor_step 09-doctor-deep-repeat    --target diffusers --python "$venv_dir/bin/python" --deep --model "$model_dir"
# Expected failures: each should exit 1 with a clear finding instead of crashing or hanging.
doctor_step 10-doctor-missing-model  --target diffusers --python "$venv_dir/bin/python" --deep \
    --model "$log_dir/no-such-model"
run 11-doctor-no-gpu        no_gpu_doctor --target diffusers --python "$venv_dir/bin/python" --deep \
    --model "$model_dir" --json
show_findings "$log_dir/11-doctor-no-gpu.log"
# The environment is shared with PEFT, so check that adding Diffusers kept the MVP-6 LoRA probe working.
doctor_step 12-doctor-lora-regression --target peft --python "$venv_dir/bin/python" --deep --mode lora
run 13-measure              "$repo_dir/scripts/diffusers/measure.sh" "$model_dir" "$venv_dir"
grep -E '^(PASS|FAIL) ' "$log_dir/13-measure.log" | cut -c1-200 | sed 's/^/    /'
run 14-pip-freeze           "$venv_dir/bin/python" -I -m pip freeze

tar -czf "$log_dir.tar.gz" -C "$(dirname -- "$log_dir")" "$(basename -- "$log_dir")"
printf '\nSummary:\n'
cat "$summary"
printf '\nCopy back: %s\n' "$log_dir.tar.gz"
