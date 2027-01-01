#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 verify.py
g++ -std=c++20 -O3 defect.cpp -o defect
python3 real.py
lean -j2 LieAlgebraRecords.lean
