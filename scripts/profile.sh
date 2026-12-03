#!/usr/bin/env bash
# Profile one kernel with Nsight Compute.
#
#   scripts/profile.sh 01_naive          # size 2048
#   scripts/profile.sh 01_naive 1024
#
# Writes profiles/<kernel>_<size>.ncu-rep. Open it with ncu-ui (on your own
# machine is fine), or print a summary here with:
#   ncu --import profiles/<file>.ncu-rep --page details
set -euo pipefail

kernel=${1:?usage: scripts/profile.sh <kernel> [size]}
size=${2:-2048}

cd "$(dirname "$0")/.."
mkdir -p profiles

ncu --set full --import-source yes \
    -o "profiles/${kernel}_${size}" -f \
    ./build/gemm --profile --kernel "$kernel" --sizes "$size"
