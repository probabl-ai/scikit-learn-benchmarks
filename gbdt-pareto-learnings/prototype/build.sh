#!/bin/bash
set -e
P=/tmp/claude-1000/-home-arthur-scikit-learn-benchmarks/be9bc767-8203-482e-9e53-434e1894d5e3/scratchpad/proto
export PATH=$P/venv/bin:/home/arthur/scikit-learn-benchmarks/.pixi/envs/sklearn-dev/bin:$PATH
cd $P/row
pip install -q --no-build-isolation --no-deps -Cbuild-dir=build . 2>&1 | tail -20
