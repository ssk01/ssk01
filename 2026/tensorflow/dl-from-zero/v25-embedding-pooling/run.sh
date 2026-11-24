#!/bin/sh
set -eu
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -f "$build/bench"; rmdir "$build"' EXIT
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off demo.cpp -o "$build/bench"
"$build/bench"
