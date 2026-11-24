#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$#" -gt 1 ]; then
    echo "usage: sh run.sh [test name or number, e.g. 02]" >&2
    exit 2
fi
export ATOMIC_CASE="${1:-}"
exec "${PYTHON:-python3}" ../v22-eager-tape/run.py test_atomic.py
