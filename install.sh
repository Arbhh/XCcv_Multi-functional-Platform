#!/usr/bin/env bash
# XCcv one-click environment installer (Linux).
#
# Thin entry: locate a system Python 3.11 and hand over to tools/setup_env.py,
# which performs GPU detection, torch index selection (cu128/cu126/cpu),
# single-venv creation (venv with the full dependency set), dependency
# installation, python_path.txt and the final env check.
#
# System prerequisites (Ubuntu/Debian):
#   Ubuntu 22.04/24.04 official repos do not ship a usable python3.11
#   (22.04 is rc1, 24.04 ships 3.12 only): add the deadsnakes PPA first.
#   sudo apt-get install -y software-properties-common
#   sudo add-apt-repository -y ppa:deadsnakes/ppa && sudo apt-get update
#   sudo apt-get install -y python3.11 python3.11-venv \
#     libgl1 libglib2.0-0 fonts-noto-cjk
# Desktop shell build from source additionally needs:
#   build-essential pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev \
#   libayatana-appindicator3-dev librsvg2-dev libssl-dev libxdo-dev patchelf \
#   plus Node.js (auto-downloaded when missing) and the Rust toolchain (asked).
# Release packages ship prebuilt shell binaries; no Node/Rust is needed there.
# When shells must be built from source and build dependencies are missing,
# this script lists them and offers a y/N apt-get install prompt.
set -u
cd "$(dirname "$0")" || exit 1

SKIP_BUILD=0
for arg in "$@"; do
  case "$arg" in
    --skip-web|--offline) SKIP_BUILD=1 ;;
  esac
done
if [ -f "xccv/webapp/src-tauri/target/release/XCcv" ]; then
  SKIP_BUILD=1
fi

APT_PKGS="build-essential pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev libxdo-dev patchelf"

run_apt() {
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update && sudo apt-get install -y $APT_PKGS
  else
    apt-get update && apt-get install -y $APT_PKGS
  fi
}

if [ "$SKIP_BUILD" = "0" ]; then
  MISSING=""
  HAVE_CC=0
  for c in cc gcc clang; do
    if command -v "$c" >/dev/null 2>&1; then
      HAVE_CC=1
    fi
  done
  if [ "$HAVE_CC" = "0" ]; then
    MISSING="$MISSING build-essential"
  fi
  if command -v pkg-config >/dev/null 2>&1; then
    pkg-config --exists webkit2gtk-4.1 >/dev/null 2>&1 || MISSING="$MISSING libwebkit2gtk-4.1-dev"
    pkg-config --exists gtk+-3.0 >/dev/null 2>&1 || MISSING="$MISSING libgtk-3-dev"
    if ! pkg-config --exists ayatana-appindicator3-0.1 >/dev/null 2>&1 \
        && ! pkg-config --exists appindicator3-0.1 >/dev/null 2>&1; then
      MISSING="$MISSING libayatana-appindicator3-dev"
    fi
    pkg-config --exists librsvg-2.0 >/dev/null 2>&1 || MISSING="$MISSING librsvg2-dev"
    pkg-config --exists openssl >/dev/null 2>&1 || MISSING="$MISSING libssl-dev"
  else
    MISSING="$MISSING pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev"
  fi
  if [ -n "$MISSING" ]; then
    echo "[XCcv] Missing desktop-shell build dependencies:$MISSING"
    echo "       (needed to build the Tauri shells from source; release packages with prebuilt shells skip this)"
    echo "       Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y $APT_PKGS"
    if command -v apt-get >/dev/null 2>&1 && [ -t 0 ]; then
      printf "Install missing build dependencies with apt-get now? [y/N] "
      read -r ans || ans=""
      case "$ans" in
        y|Y|yes|YES)
          if ! run_apt; then
            echo "[XCcv] apt-get install failed; install the packages above manually and rerun."
            exit 1
          fi
          ;;
        *)
          echo "[XCcv] Skipped; install the packages above and rerun, or use --skip-web for headless only."
          exit 1
          ;;
      esac
    else
      echo "[XCcv] Non-interactive or apt-get unavailable; install the packages above and rerun."
      exit 1
    fi
  fi
fi

PY=""
if [ -n "${XCCV_PY:-}" ] && "$XCCV_PY" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >/dev/null 2>&1; then
  PY="$XCCV_PY"
fi
if [ -z "$PY" ] && command -v python3.11 >/dev/null 2>&1 \
    && python3.11 -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >/dev/null 2>&1; then
  PY="python3.11"
fi
if [ -z "$PY" ] && command -v python3 >/dev/null 2>&1 \
    && python3 -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >/dev/null 2>&1; then
  PY="python3"
fi
if [ -z "$PY" ]; then
  echo "[XCcv] No Python 3.11 found (the dependency matrix is pinned to Python 3.11)."
  echo "       Ubuntu/Debian (22.04/24.04):"
  echo "         sudo apt-get install -y software-properties-common"
  echo "         sudo add-apt-repository -y ppa:deadsnakes/ppa && sudo apt-get update"
  echo "         sudo apt-get install -y python3.11 python3.11-venv"
  echo "       (or install 3.11 with uv/pyenv and set XCCV_PY to that interpreter)."
  exit 1
fi

echo "Using interpreter: $PY"
"$PY" tools/setup_env.py "$@"
rc=$?
if [ "$rc" -eq 0 ]; then
  # Git clones may lose the executable bit on shell scripts (100644); make
  # direct ./run_main.sh usage work after a successful install as well.
  chmod +x run_main.sh scripts/run_*.sh xccv/service/install_service.sh 2>/dev/null || true
fi
exit "$rc"
