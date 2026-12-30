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
if [ -z "$RUN_USER" ]; then
  echo "[XCcv] Could not determine the service user; pass --user NAME." >&2
  exit 1
fi

render() {
  sed \
    -e "s|__XCCV_ROOT__|$ROOT|g" \
    -e "s|__XCCV_PY__|$PY|g" \
    -e "s|__XCCV_USER__|$RUN_USER|g" \
    -e "s|__XCCV_HOST__|$HOST|g" \
    -e "s|__XCCV_PORT__|$PORT|g" \
    "$TEMPLATE"
}

mkdir -p "$ROOT/platform_data/logs" 2>/dev/null || true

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

render > "$UNIT_DIR/$UNIT_NAME"
chmod 0644 "$UNIT_DIR/$UNIT_NAME"
systemctl daemon-reload
systemctl enable --now "$UNIT_NAME"
echo "[XCcv] Installed and started $UNIT_NAME (user=$RUN_USER, $HOST:$PORT)."
echo "       Status: systemctl status $UNIT_NAME"
echo "       Logs:   journalctl -u $UNIT_NAME -f  (also $ROOT/platform_data/logs/)"
