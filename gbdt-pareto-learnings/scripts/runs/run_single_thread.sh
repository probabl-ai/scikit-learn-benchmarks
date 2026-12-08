#!/usr/bin/env bash
# Single-thread gbdt_pareto cases on intel-xeon: 96 shards, each an orchestrator
# pinned to one physical core and its NUMA node's memory. Meant to run under
# `benchlock all`.
set -u
cd "$(dirname "$0")"
pixi install -e gbdt || exit 1
mkdir -p logs

# First 12 physical cores of each of the 8 NUMA nodes (CPUs 0-171 are one
# hyperthread per core).
NODE_FIRST_CPU=(0 22 43 65 86 108 129 151)
N_SHARDS=96
shard=0
for node in 0 1 2 3 4 5 6 7; do
    for offset in $(seq 0 11); do
        cpu=$((NODE_FIRST_CPU[node] + offset))
        GBDT_PARETO_SHARD="$shard/$N_SHARDS" PIXI_ENVIRONMENT_NAME=gbdt \
            numactl --physcpubind="$cpu" --membind="$node" \
            pixi run --frozen -e gbdt python -m sklbench --config configs/gbdt_pareto_single_thread.py \
            > "logs/shard_$shard.log" 2>&1 &
        shard=$((shard + 1))
    done
done
wait
echo "all shards done" > logs/done
