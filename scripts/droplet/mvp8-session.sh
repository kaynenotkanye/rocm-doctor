#!/usr/bin/env bash
# Run the Ollama checks against a session-owned loopback server.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
prefix="$HOME/.local/ollama-v0.40.21"
deep=false
model=
usage() { echo "Usage: ${0##*/} [--prefix DIR] [--deep [--model NAME]]"; }
while (( $# )); do
    case $1 in
        --help) usage; exit 0 ;;
        --deep) deep=true; shift ;;
        --prefix|--model)
            if [[ -z ${2:-} || $2 == --* ]]; then usage >&2; exit 2; fi
            if [[ $1 == --prefix ]]; then prefix=$2; else model=$2; fi
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -n $model && $deep == false ]]; then usage >&2; exit 2; fi
export OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1
mkdir -p "$repo/session-logs"
logs=$(mktemp -d "$repo/session-logs/mvp8-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
server_pid=
finish() {
    local status=$?
    trap - EXIT
    trap '' INT TERM
    if [[ -n $server_pid ]]; then
        kill "$server_pid" 2>/dev/null || true
        for ((i=0; i<50; i++)); do
            kill -0 "$server_pid" 2>/dev/null || break
            sleep 0.1
        done
        kill -KILL "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    echo "session exit $status" >> "$logs/summary.txt"
    tar -czf "$logs.tar.gz" -C "$(dirname "$logs")" "$(basename "$logs")"
    echo "Session archive: $logs.tar.gz"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
fail() { echo "$*" | tee -a "$logs/summary.txt" >&2; exit 1; }

[[ -x "$prefix/bin/ollama" ]] || fail "Missing $prefix/bin/ollama. Run scripts/ollama/install.sh first."
python3 - <<'PY' || fail "Local port 11434 is unavailable. Stop the existing service before running a session."
import socket
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 11434))
PY
"$prefix/bin/ollama" serve >"$logs/server.log" 2>&1 &
server_pid=$!
deadline=$((SECONDS + 30))
until curl --noproxy '*' -fsS --max-time 1 "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; do
    kill -0 "$server_pid" 2>/dev/null || fail "Ollama exited during startup. See server.log."
    (( SECONDS < deadline )) || fail "Ollama startup timed out. See server.log."
    sleep 0.2
done
run_check() {
    local name=$1 status=0
    shift
    kill -0 "$server_pid" 2>/dev/null || fail "Session server exited. See server.log."
    PYTHONPATH="$repo/src" python3 -m rocm_doctor --target ollama --target-path "$prefix/bin" --json "$@" \
        >"$logs/$name.json" 2>"$logs/$name.stderr" || status=$?
    echo "$name exit $status" | tee -a "$logs/summary.txt"
    return "$status"
}
run_check environment
if [[ $deep == true ]]; then run_check deep --deep --model "${model:-qwen2.5:0.5b}"; fi
