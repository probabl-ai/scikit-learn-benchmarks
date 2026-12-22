#!/bin/bash
P=/tmp/claude-1000/-home-arthur-scikit-learn-benchmarks/be9bc767-8203-482e-9e53-434e1894d5e3/scratchpad/proto
cd $P
T=$P/venv/lib/python3.14/site-packages/sklearn/ensemble/_hist_gradient_boosting/tests
for v in "0 0" "1 1" "sparse 1"; do
  set -- $v
  echo "=== SKLEARN_HGB_ROWWISE=$1 SKLEARN_HGB_USED_BINS=$2"
  SKLEARN_HGB_ROWWISE=$1 SKLEARN_HGB_USED_BINS=$2 OMP_NUM_THREADS=4 $P/venv/bin/python -m pytest -q -p no:cacheprovider $T --ignore=$T/test_compare_lightgbm.py 2>&1 | tail -4
done
