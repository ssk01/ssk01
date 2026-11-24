#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec "${PYTHON:-python}" ../v22-eager-tape/run.py demo.py
