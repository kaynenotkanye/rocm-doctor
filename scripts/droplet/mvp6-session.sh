#!/usr/bin/env bash
# One scripted droplet session for MVP-6 (LoRA) and MVP-6.5 (QLoRA).
# Installs the environment in layers, stages the reference model, runs ROCm Doctor and the bitsandbytes feasibility
# check, and saves every step's output to a log directory plus a .tar.gz for copying back.
# Steps keep going after a failure so one session collects as much evidence as possible.
#
# Usage: scripts/droplet/mvp6-session.sh [model-directory]
# Run from any directory on an Ubuntu AMD GPU droplet, as the user who runs GPU workloads.
set -uo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
venv_dir="$repo_dir/.venv-pytorch"
model_dir=${1:-$HOME/models/Qwen2.5-0.5B-Instruct}
log_dir="$repo_dir/session-logs/mvp6-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$log_dir"
summary="$log_dir/summary.txt"
doctor=(env PYTHONPATH="$repo_dir/src" python3 -m rocm_doctor)

run() {
    local name=$1
    shift
    local started=$SECONDS rc=0
    printf '==> %-18s ' "$name"
    "$@" > "$log_dir/$name.log" 2>&1 || rc=$?
    local seconds=$((SECONDS - started))
    printf 'exit %-3s %5ss\n' "$rc" "$seconds"
    printf '%-18s exit %-3s %5ss\n' "$name" "$rc" "$seconds" >> "$summary"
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

printf 'Logs: %s\n' "$log_dir"
run 01-system-info       system_info
run 02-pytorch-install   "$repo_dir/scripts/pytorch/install.sh" "$venv_dir"
run 03-peft-install      "$repo_dir/scripts/peft/install.sh" "$venv_dir"
run 04-qlora-install     "$repo_dir/scripts/qlora/install.sh" "$venv_dir"
run 05-fetch-model       "$repo_dir/scripts/models/fetch-qwen.sh" "$model_dir"
doctor_step 06-doctor-core
doctor_step 07-doctor-peft-env --target peft --python "$venv_dir/bin/python" --mode qlora
doctor_step 08-doctor-lora     --target peft --python "$venv_dir/bin/python" --deep --mode lora
run 09-feasibility       "$repo_dir/scripts/qlora/feasibility.sh" "$model_dir" "$venv_dir"
doctor_step 10-doctor-qlora    --target peft --python "$venv_dir/bin/python" --deep --mode qlora --model "$model_dir"
run 11-pip-freeze        "$venv_dir/bin/python" -I -m pip freeze

tar -czf "$log_dir.tar.gz" -C "$(dirname -- "$log_dir")" "$(basename -- "$log_dir")"
printf '\nSummary:\n'
cat "$summary"
printf '\nCopy back: %s\n' "$log_dir.tar.gz"
