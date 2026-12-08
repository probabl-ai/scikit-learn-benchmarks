#!/usr/bin/env bash
# Step-cap experiments: covtype collapse prevention, then the cost on the
# OpenML multiclass datasets. 3 processes of 4 OpenMP threads with active wait.
set -u
KDD="$(cd "$(dirname "$0")" && pwd)"
WT="$KDD/../wt-gbdt"
cd "$WT"
export OMP_NUM_THREADS=4 GOMP_SPINCOUNT=300000 PYTHONPATH="$WT:$KDD"

pixi run --frozen -e gbdt python "$KDD/covtype_cap.py" 10 8:hgb_target 14:hgb_target > "$KDD/covtype_cap100_a.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/covtype_cap.py" 0 9:hgb_target > "$KDD/covtype_cap100_b.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/covtype_cap.py" 7 15 > "$KDD/covtype_cap100_c.log" 2>&1 &
wait

pixi run --frozen -e gbdt python "$KDD/multiclass_cap.py" connect-4 > "$KDD/multiclass_cap_connect-4.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/multiclass_cap.py" shuttle satimage > "$KDD/multiclass_cap_shuttle.log" 2>&1 &
pixi run --frozen -e gbdt python "$KDD/multiclass_cap.py" letter pendigits > "$KDD/multiclass_cap_letter.log" 2>&1 &
wait
echo "all done" > "$KDD/run_cap.done"
