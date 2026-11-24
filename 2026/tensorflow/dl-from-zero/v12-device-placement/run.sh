#!/bin/sh
set -eu
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -f "$build/bench"; rmdir "$build"' EXIT
clang++ -std=c++17 -O3 -fobjc-arc -DACCELERATE_NEW_LAPACK bench.mm -o "$build/bench" -framework Accelerate -framework Foundation -framework Metal -framework MetalPerformanceShaders
"$build/bench"
