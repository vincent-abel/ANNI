#!/usr/bin/env bash
# Build a copy of HEAD in build/hellaswag, for the HellaSwag bench of
# scripts/run555m_checks.py. The binary takes the model shape from the
# checkpoint it loads.
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD=build/hellaswag
CUDA_HOME=${CUDA_HOME:-$(ls -d /usr/local/cuda-13* | tail -1)}

rm -rf "$BUILD"
mkdir -p "$BUILD"
git archive HEAD | tar -x -C "$BUILD"
nice -n 10 make -C "$BUILD" -j3 cuda CUDA_HOME="$CUDA_HOME"
