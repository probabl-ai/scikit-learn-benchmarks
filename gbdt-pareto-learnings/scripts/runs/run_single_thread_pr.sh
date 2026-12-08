#!/usr/bin/env bash
# HGB from scikit-learn#34935 on the single-thread gbdt_pareto cases, on
# intel-xeon: 72 shards (one case each), each an orchestrator pinned to one
# physical core and its NUMA node's memory. Meant to run under `benchlock all`.
set -u
cd "$(dirname "$0")"
scripts/setup_sklearn_ref.sh --remote https://github.com/cakedev0/scikit-learn.git \
    --ref hgb/active_wait --env sklearn-dev || exit 1
mkdir -p logs

# First 9 physical cores of each of the 8 NUMA nodes.
NODE_FIRST_CPU=(0 22 43 65 86 108 129 151)
N_SHARDS=72
shard=0
for node in 0 1 2 3 4 5 6 7; do
    for offset in $(seq 0 8); do
        cpu=$((NODE_FIRST_CPU[node] + offset))
        GBDT_PARETO_SHARD="$shard/$N_SHARDS" PIXI_ENVIRONMENT_NAME=sklearn-dev \
            numactl --physcpubind="$cpu" --membind="$node" \
            pixi run --frozen -e sklearn-dev python -m sklbench --config configs/gbdt_pareto_single_thread.py \
            > "logs/shard_$shard.log" 2>&1 &
        shard=$((shard + 1))
    done
done
wait
echo "all shards done" > logs/done
