#!/usr/bin/env bash
# XCcv Inference Service - systemd registration (Linux).
#
# Purpose: register the inference service as a systemd unit so it starts on
# boot and restarts on crash. Windows keeps install_service.bat (NSSM).
#
# Usage (target machine):
#   sudo bash xccv/service/install_service.sh
#   sudo bash xccv/service/install_service.sh --user svc_xccv --port 8600
#   bash xccv/service/install_service.sh --print      # render the unit only
#
# Least privilege: run as a dedicated user (--user NAME) when possible; the
# account needs read access to the repo/weights and write access to
# platform_data (logs, service config).
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TEMPLATE="$SCRIPT_DIR/xccv-inference.service"
UNIT_NAME="xccv-inference.service"
UNIT_DIR="/etc/systemd/system"

HOST="127.0.0.1"
PORT="8600"
RUN_USER="${SUDO_USER:-$(id -un)}"
PRINT_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --print) PRINT_ONLY=1 ;;
    --user) shift; RUN_USER="${1:-}" ;;
    --host) shift; HOST="${1:-}" ;;
    --port) shift; PORT="${1:-}" ;;
    -h|--help)
      echo "Usage: sudo bash xccv/service/install_service.sh [--user NAME] [--host ADDR] [--port PORT] [--print]"
      exit 0
      ;;
    *) echo "[XCcv] Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

PY="${XCCV_PY:-$ROOT/venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || true)"
fi
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  echo "[XCcv] No usable Python interpreter found (expected $ROOT/venv/bin/python)." >&2
  echo "       Run bash install.sh first, or set XCCV_PY to a Python 3.11 interpreter." >&2
  exit 1
fi
if [ ! -f "$ROOT/xccv/service/main.py" ]; then
  echo "[XCcv] Service sources not found under $ROOT" >&2
  exit 1
fi
if [ -z "$RUN_USER" ] || ! id -u "$RUN_USER" >/dev/null 2>&1; then
  echo "[XCcv] Unknown service user: '$RUN_USER'; pass an existing --user NAME." >&2
  exit 1
fi
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
  echo "[XCcv] Invalid --port '$PORT' (expected 1..65535)." >&2
  exit 2
fi
if [ -z "$HOST" ] || [[ "$HOST" =~ [[:space:]] ]]; then
  echo "[XCcv] Invalid --host '$HOST' (must be non-empty without whitespace)." >&2
  exit 2
fi

sed_escape() {
  printf '%s' "$1" | sed -e 's/[\\&|]/\\&/g'
}

render() {
  local r p u h po
  r="$(sed_escape "$ROOT")"
  p="$(sed_escape "$PY")"
  u="$(sed_escape "$RUN_USER")"
  h="$(sed_escape "$HOST")"
  po="$(sed_escape "$PORT")"
  sed \
    -e "s|__XCCV_ROOT__|$r|g" \
    -e "s|__XCCV_PY__|$p|g" \
    -e "s|__XCCV_USER__|$u|g" \
    -e "s|__XCCV_HOST__|$h|g" \
    -e "s|__XCCV_PORT__|$po|g" \
    "$TEMPLATE"
}

if [ "$PRINT_ONLY" = "1" ]; then
  render
  exit 0
fi

if [ "$(id -u)" != "0" ]; then
  echo "[XCcv] Installing a systemd unit requires root: run with sudo." >&2
  echo "       Preview the unit with: bash xccv/service/install_service.sh --print" >&2
  exit 1
fi

if ! command -v systemctl >/dev/null 2>&1; then
  echo "[XCcv] systemctl not found; this script targets systemd-based Linux distributions." >&2
  exit 1
fi

# Create/repair the runtime data dirs as the service user (root-created dirs
# would make the unprivileged service fail with PermissionError in a restart
# loop). No "|| true": failure here must abort before reporting success.
RUN_GROUP="$(id -gn "$RUN_USER")"
install -d -m 0755 -o "$RUN_USER" -g "$RUN_GROUP" "$ROOT/platform_data" \
  "$ROOT/platform_data/logs"
chown "$RUN_USER:$RUN_GROUP" "$ROOT/platform_data" "$ROOT/platform_data/logs"
if [ "$(stat -c %U "$ROOT/platform_data")" != "$RUN_USER" ] \
    || [ "$(stat -c %U "$ROOT/platform_data/logs")" != "$RUN_USER" ]; then
  echo "[XCcv] Cannot hand platform_data to $RUN_USER; check directory permissions." >&2
  exit 1
fi

render > "$UNIT_DIR/$UNIT_NAME"
chmod 0644 "$UNIT_DIR/$UNIT_NAME"
systemctl daemon-reload
systemctl enable --now "$UNIT_NAME"
echo "[XCcv] Installed and started $UNIT_NAME (user=$RUN_USER, $HOST:$PORT)."
echo "       Status: systemctl status $UNIT_NAME"
echo "       Logs:   journalctl -u $UNIT_NAME -f  (also $ROOT/platform_data/logs/service.log)"
