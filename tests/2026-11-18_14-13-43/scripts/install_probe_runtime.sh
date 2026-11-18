#!/usr/bin/env bash
set -e
run="$1"
export PIP_CACHE_DIR="$run/build/pip-cache"
exec python -m pip install --target "$run/build/python" --disable-pip-version-check --retries 2 --timeout 25 \
    --index-url https://download.pytorch.org/whl/cu121 'torch==2.5.1+cu121'
