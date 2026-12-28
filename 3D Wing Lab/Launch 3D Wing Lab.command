#!/bin/sh
# Double-click on macOS to start the local website, API and XFOIL worker.
set -u
cd "$(dirname "$0")" || exit 1

fail() {
    printf '\n%s\n' "$1" >&2
    printf 'Press Return to close this window.\n' >&2
    read -r _answer
    exit 1
}

[ -x .venv/bin/python ] || fail "Python setup is missing. See docs/website.md."
[ -x .tools/Xfoil/bin/xfoil ] || fail "The local XFOIL executable is missing. See docs/website.md."
[ -f web/node_modules/next/dist/bin/next ] || fail "Website packages are missing. Install them with: cd web && pnpm install --frozen-lockfile"

NODE_BIN="$(command -v node 2>/dev/null || true)"
if [ -z "$NODE_BIN" ]; then
    NODE_BIN="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node"
fi
[ -x "$NODE_BIN" ] || fail "Node.js is missing. Install Node.js 20.9 or newer, then run this launcher again."

if lsof -nP -iTCP:3001 -iTCP:8001 -sTCP:LISTEN 2>/dev/null | grep -q LISTEN; then
    fail "Port 3001 or 8001 is already in use. Stop the existing website/API before launching another copy."
fi

LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/airfoil-website.XXXXXX")" || fail "Could not create a log folder."
umask 077
export XFOIL_BIN="$PWD/.tools/Xfoil/bin/xfoil"
export SITE_DATA_DIR="$PWD/site-data"
export SITE_ENV=development
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/.mplconfig"
export OPENMDAO_REPORTS=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=1
export API_INTERNAL_URL=http://127.0.0.1:8001
export PATH="$(dirname "$NODE_BIN"):$PATH"

api_pid=''
worker_pid=''
web_pid=''
cleanup() {
    trap - EXIT INT TERM
    for pid in "$web_pid" "$worker_pid" "$api_pid"; do
        [ -z "$pid" ] || kill "$pid" 2>/dev/null || true
    done
    for pid in "$web_pid" "$worker_pid" "$api_pid"; do
        [ -z "$pid" ] || wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT
trap 'cleanup; exit 0' INT TERM

.venv/bin/python -m uvicorn website.api:app --host 127.0.0.1 --port 8001 >"$LOG_DIR/api.log" 2>&1 &
api_pid=$!
.venv/bin/python -m website.worker >"$LOG_DIR/worker.log" 2>&1 &
worker_pid=$!
(cd web && "$NODE_BIN" node_modules/next/dist/bin/next dev --hostname 127.0.0.1 --port 3001) >"$LOG_DIR/web.log" 2>&1 &
web_pid=$!

ready=0
tries=0
while [ "$tries" -lt 45 ]; do
    if ! kill -0 "$api_pid" 2>/dev/null || ! kill -0 "$worker_pid" 2>/dev/null || ! kill -0 "$web_pid" 2>/dev/null; then
        printf '\nA service stopped during startup. Logs: %s\n' "$LOG_DIR" >&2
        tail -n 12 "$LOG_DIR/api.log" "$LOG_DIR/worker.log" "$LOG_DIR/web.log" >&2
        fail "The website could not start."
    fi
    if curl -fsS --max-time 2 http://127.0.0.1:8001/api/v1/health >/dev/null 2>&1 && \
       curl -fsS --max-time 2 http://127.0.0.1:3001/wing >/dev/null 2>&1; then
        ready=1
        break
    fi
    tries=$((tries + 1))
    sleep 1
done
[ "$ready" -eq 1 ] || fail "Startup timed out. Logs: $LOG_DIR"

printf '\n3D Wing Lab is ready: http://127.0.0.1:3001/wing\n'
printf 'This is available only on this Mac. Press Ctrl+C here to stop it.\n'
printf 'Service logs: %s\n\n' "$LOG_DIR"
if [ "${AIRFOIL_OPEN_BROWSER:-1}" = 1 ]; then
    open http://127.0.0.1:3001/wing
fi

while kill -0 "$api_pid" 2>/dev/null && kill -0 "$worker_pid" 2>/dev/null && kill -0 "$web_pid" 2>/dev/null; do
    sleep 2
done
printf '\nA service stopped. Logs: %s\n' "$LOG_DIR" >&2
tail -n 12 "$LOG_DIR/api.log" "$LOG_DIR/worker.log" "$LOG_DIR/web.log" >&2
exit 1
