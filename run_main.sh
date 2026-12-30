#!/usr/bin/env bash
# XCcv launcher: thin forward to the unified launcher script (interpreter
# probing lives there). Any nonzero launcher exit prints the guidance from
# run.py; details are also written to platform_data/logs/launcher_last_error.log.
set -u
cd "$(dirname "$0")" || exit 1

BOOT=""
if [ -n "${XCCV_PY:-}" ] && "$XCCV_PY" -c "print(1)" >/dev/null 2>&1; then
  BOOT="$XCCV_PY"
fi
if [ -z "$BOOT" ] && command -v python3 >/dev/null 2>&1; then
  BOOT="python3"
fi
if [ -z "$BOOT" ] && command -v python >/dev/null 2>&1; then
  BOOT="python"
fi
if [ -z "$BOOT" ] && [ -x "venv/bin/python" ]; then
  BOOT="venv/bin/python"
fi
if [ -z "$BOOT" ] && [ -x ".venv/bin/python" ]; then
  BOOT=".venv/bin/python"
fi
if [ -z "$BOOT" ]; then
  echo "[XCcv] No bootstrap python found to start run.py."
  echo "       Install Python 3.11 or run: bash install.sh in the repo root first."
  exit 1
fi

exec "$BOOT" run.py main "$@"
