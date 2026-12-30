#!/usr/bin/env bash
# Alternates two scikit-learn builds on configs/hgb_split_indices.py.
#
# Usage: scripts/run_hgb_split_indices_ab.sh BASE_CHECKOUT PR_CHECKOUT [ROUNDS]
#
# Each argument is a checkout of this repository with its own sklearn-src/, set up
# with scripts/setup_sklearn_ref.sh. The results go to the results/ of each checkout.
set -uo pipefail

base=$1
pr=$2
rounds=${3:-3}

for round in $(seq 1 "$rounds"); do
    # The order changes at each round, so that heating up doesn't favor a build.
    order=("$base" "$pr")
    [ $((round % 2)) -eq 0 ] && order=("$pr" "$base")
    for group in small medium year_prediction_msd covtype susy; do
        for checkout in "${order[@]}"; do
            echo "=== $(date +%T) round $round $group $checkout load: $(uptime | sed 's/.*average[s]*: //')"
            (cd "$checkout" && HGB_SPLIT_INDICES_GROUP=$group pixi run --frozen -e sklearn-dev \
                python -m sklbench --config configs/hgb_split_indices.py --no-warmup)
            echo "exit code: $?"
        done
    done
done
echo "=== $(date +%T) done"
