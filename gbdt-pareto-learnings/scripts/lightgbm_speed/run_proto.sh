#!/bin/bash
S=/tmp/claude-1000/-home-arthur-scikit-learn-benchmarks/be9bc767-8203-482e-9e53-434e1894d5e3/scratchpad
cd /home/arthur/scikit-learn-benchmarks
export PIXI_ENVIRONMENT_NAME=sklearn-dev PYTHONPATH=/home/arthur/scikit-learn-benchmarks:$S/lgb OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
exec taskset -c 2 $S/proto/venv/bin/python "$@"
