#!/bin/bash
# Build the Python environment (Python 3.13 + CUDA 13 wheels: torch 2.15, warp-lang 1.19, mujoco-warp 4.0.1,
# mujoco 4.0.1) from deps/supermimic/uv.lock, with mjlab + supermimic installed from deps/ (editable).
# Needs uv >= 0.9 (tested 0.13.12). If pypi.org / files.pythonhosted.org are not reachable, set
#   UV_MIRROR=http://<pypi-mirror>/pypi/packages/
# to rewrite the lock's download URLs for this install (package hashes in the lock are still verified).
# The venv goes to deps/supermimic/.venv unless UV_PROJECT_ENVIRONMENT is set.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/deps/supermimic"
if [ -n "${UV_MIRROR:-}" ]; then
  cp uv.lock "/tmp/uv.lock.orig.$$"
  sed -i "s#https://files.pythonhosted.org/packages/#${UV_MIRROR}#g" uv.lock
  trap 'cp "/tmp/uv.lock.orig.$$" "$ROOT/deps/supermimic/uv.lock"' EXIT
fi
uv sync --frozen
echo "environment ready: PY=${UV_PROJECT_ENVIRONMENT:-$ROOT/deps/supermimic/.venv}/bin/python"
