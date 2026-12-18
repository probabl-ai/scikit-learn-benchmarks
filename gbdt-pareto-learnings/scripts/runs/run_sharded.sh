#!/usr/bin/env bash
# Covtype seeds, then the multiclass datasets, each split into 3 processes of
# 4 OpenMP threads with active wait.
set -u
KDD="$(cd "$(dirname "$0")" && pwd)"
WT="$KDD/../wt-gbdt"
cd "$WT"
export OMP_NUM_THREADS=4 GOMP_SPINCOUNT=300000 PYTHONPATH="$WT:$KDD"

pixi run --frozen -e gbdt python "$KDD/covtype_seeds.py" 0 1 2 3 4 5 6 > "$KDD/covtype_seeds_0.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/covtype_seeds.py" 7 8 9 10 11 12 13 > "$KDD/covtype_seeds_7.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/covtype_seeds.py" 14 15 16 17 18 19 > "$KDD/covtype_seeds_14.log" 2>&1 &
wait

pixi run --frozen -e gbdt python "$KDD/multiclass_hessian.py" connect-4 > "$KDD/multiclass_hessian_connect-4.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/multiclass_hessian.py" shuttle satimage > "$KDD/multiclass_hessian_shuttle.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/multiclass_hessian.py" letter pendigits > "$KDD/multiclass_hessian_letter.log" 2>&1 &
wait
echo "all done" > "$KDD/run_sharded.done"
