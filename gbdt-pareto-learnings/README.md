# GBDT Pareto fronts: learnings

Notes from the work on [PR #141](https://github.com/probabl-ai/scikit-learn-benchmarks/pull/141)
(branch `gbdt-pareto`), 2026-10-08 to 2026-10-12. It started as "add XGBoost, LightGBM and
CatBoost on real datasets, with fit time vs score Pareto fronts like @ogrisel's in
scikit-learn#34935", and turned up a categorical preprocessing problem, an HGB divergence bug
worth an upstream issue, and a bug in this repo's linear preprocessing.

- [findings.md](findings.md): what we learned, with the evidence for each point.
- [experiments.md](experiments.md): experiments and their raw results (setup, numbers).
- [traps.md](traps.md): methodology mistakes and pitfalls hit along the way.
- [status.md](status.md): PR, issue draft, leftovers and open questions.
- [issue/](issue/): **unposted** scikit-learn issue draft about HGB diverging
  (`issue.md`) and its reproducer (`reproducer.py`). See status.md before posting.
- [prototype/](prototype/): HGB row-wise / sparse-row / unused-bins histogram prototype
  (finding 10), with its build and test scripts.
- [scripts/](scripts/): experiment and analysis scripts (see "Scripts" below).
- [raw/](raw/): logs of the divergence experiments (covtype seeds, step cap, L2, shuttle/fraud).

## Machines

| name | CPU | cores | dashboard tab |
|---|---|---|---|
| GNR (`ssh intel-xeon`) | Intel Xeon 6787P | 2 x 86 cores, 172 threads used (1 per physical core), 8 NUMA nodes | "High-end Intel Xeon server", "(1 thread)" |
| intel-laptop (`ssh intel-laptop`, a.k.a. o-laptop) | Intel Core Ultra X7 358H | 16 cores, no SMT | "Intel Core Ultra laptop" (active wait forced) and "(no active wait)" |
| local laptop | Intel Core Ultra 5 225H | 14 cores | only ad-hoc experiments, not in the dashboard |

conda-forge's libgomp defaults to passive wait (`GOMP_SPINCOUNT=1`) on the laptops (hybrid
CPUs) and to active wait (300000) on the GNR. That is why the laptop has two tabs.

Since 2026-10-10, runs go through `benchlock` (see `~/.claude/CLAUDE.md`). The runs on 10-08
and 10-09 were taken without the lock, but all of those results were replaced by the L2 = 0.1
rerun of 10-10, which was under `benchlock all`.

## Software

- `gbdt` pixi env (default since 2026-12-18): Python 3.14 and PyPI wheels only, scikit-learn
  1.10.0 (includes scikit-learn#34935), xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10. The
  sklearn and xgboost Linux wheels bundle an old libgomp that always spins; the lightgbm wheel
  loads the env's libgomp 16 (passive on hybrid CPUs). On macOS, the xgboost and lightgbm wheels
  need Homebrew's libomp, which mac-m2 can't install (Homebrew belongs to another account): the
  env adds conda-forge `llvm-openmp` on osx-arm64, which they find through Python's rpath.
- `gbdt-cf` pixi env: the same with conda-forge scikit-learn, xgboost 3.4.2 and lightgbm 4.7.0
  (`cpu_*` builds, sharing the env's libgomp/libomp), catboost from PyPI. Its results were run
  under the env's previous name, `gbdt`, so the dashboard tells the builds apart by the
  scikit-learn package kind, not the env name. CatBoost uses its own thread pool, not OpenMP.
- 2026-12-17: every conda-forge result was rerun on 1.10.0 and the older ones (1.9.1, "HGB (PR)",
  the Apple M4) were removed. 2026-12-18: the PyPI runs on the 5 machines and the GNR single
  thread; the forced active wait and conda-forge single-thread results were removed. The M2 ran
  part of the PyPI CatBoost cases on battery (Low Power Mode off), ~3-8% slower than conda-forge.
- Wheel runtimes measured on 2026-12-18 (probes, not in the repo): on graviton-big, the libgomp
  bundled in the xgboost aarch64 wheel makes small fits ~12x slower (1.4 s vs 0.11 s for 100
  trees on 4000 x 8); copying conda-forge's libgomp over it gives 0.13 s. On mac-m2, the libomp
  bundled in the sklearn wheel spins (KMP_BLOCKTIME 200 ms) and HGB on 16k x 16 with 26 classes
  takes 4.4-4.7 s, vs 2.5 s with KMP_BLOCKTIME=0 or with conda-forge's llvm-openmp 23 (3.1 s
  with llvm-openmp 23 forced to KMP_BLOCKTIME=200ms). The removed forced active wait run of the
  M2 (conda-forge, KMP_BLOCKTIME=200ms, 2026-12-17) agrees: its HGB is ~1.1x-1.7x faster than
  PyPI on 10 of the 13 datasets (630 s -> 550 s for all the fits, 537 s with the default
  KMP_BLOCKTIME=0), so on the M2 the bundled runtime matters more than the wait policy. LLVM main
  still defaults KMP_BLOCKTIME to 0 on hybrid CPUs, and treats every macOS arm64 CPU as hybrid.
- Hardware hashes: `534824` (GNR), `7e7d2b` (GNR seen by a process pinned to 1 core, aliased
  to `534824` in `HARDWARE_HASH_ALIASES`).

## What is in the repo (PR #141)

- `configs/gbdt_pareto.py` (8 classification and 5 regression datasets) and
  `configs/gbdt_pareto_single_thread.py` (sharded with
  `GBDT_PARETO_SHARD=i/n`). The regression datasets used to be in separate
  `gbdt_pareto_regression*.py` configs, so scripts written before the merge loaded both.
- 8 hyperparameter settings matched across libraries, from 10 stumps to 500 trees of 63 leaves,
  255 bins, lossguide growth, 20 samples per leaf, L2 = 0.1, no early stopping.
- Preprocessing kinds `hgb_target` (HGB, XGBoost, LightGBM) and `catboost`, in
  `script_lib/sklbench_script_lib/encoders.py` and `sklbench/codegen/data.py`.
- `dashboards/gen_gbdt_pareto.py`, with "How to read", "Findings" and "The kddcup09_churn case".

## Scripts

Written against intermediate states of the `gbdt-pareto` worktree, run with
`PYTHONPATH=<worktree>:scripts/experiments` and `pixi run -e gbdt`. Several load data through
`data.py`, which takes the preprocessing from `configs/gbdt_pareto.py`. That config now uses
`hgb_target`, not the "hgb" kind it used when most scripts ran, so rerunning them as is will not
reproduce the old baselines exactly.

- `experiments/describe.py`, `cardinality.py`: column types and category counts of kddcup09_churn.
- `experiments/ablation.py`: the CatBoost vs others ablation on kddcup09_churn (E6).
- `experiments/combined.py`: native + plain + target representations (E7).
- `experiments/skrub_baseline.py`, `skrub_timing.py`, `skrub_target.py`, `skrub_target_any.py`:
  skore's baseline and its `TargetEncoder` variant (E8, E9). Need skrub 0.11.0 and jinja2 on
  `PYTHONPATH`.
- `experiments/max_categories.py`, `cap_plus_target.py`: the cap sweep and cap 20 + target (E10, E11).
- `experiments/xgb_mcw.py`: XGBoost `min_child_weight` sweep (E12).
- `experiments/covtype*.py`: covtype ablation, leaf dumps, seeds, step cap (E14 to E17).
- `experiments/hgb_scaled.py`: HGB with hessians scaled by a constant (K/(K-1) or 2).
- `experiments/hgb_capped.py`: HGB with each leaf's Newton step clipped before shrinkage
  (subclass of the tree grower, the prototype of option 1 in the issue).
- `experiments/multiclass_data.py`, `multiclass_hessian.py`, `multiclass_cap.py`: OpenML
  multiclass datasets (letter, satimage, pendigits, connect-4, shuttle).
- `experiments/defaults_and_binary.py`: library defaults on shuttle, and the cap on binary datasets (E19).
- `experiments/l2_study.py`: `l2_regularization` 0.1 and 1 on the same cases (E20).
- `runs/run_sharded.sh`, `runs/run_cap.sh`: drivers, 3 processes x 4 threads with spinning.
- `runs/run_single_thread.sh`, `runs/run_single_thread_pr.sh`: the pinned single-thread
  benchmark runs on the GNR (96 and 72 shards, `numactl --physcpubind --membind`).
- `analyze_v2.py`: per-library fit-time ratios and best scores from the records.
- `analyze_single*.py`: single-thread vs 172 threads, and PR vs released on 1 thread.
- `check_shards.py`: checks that the shards cover every case once.
- `probe.py`, `probe_reg.py`: the first timing probes used to pick the settings.
- `lightgbm_speed/`: the HGB vs LightGBM 1-thread investigation (E24 to E27). `load.py`
  loads any gbdt_pareto dataset with `hgb_target`; `breakdown.py` (HGB phases vs LightGBM),
  `lgb_ablate.py` and `lgb_debug.py` (LightGBM switches and chosen layout), `ab.py` and
  `score.py` (prototype variants, interleaved), `lgb_vs_hgb_1t.py` (per-setting ratios from
  the GNR records), `scal_frac.py` (histogram share in the scalability records). `run.sh` runs
  with the `gbdt` env, `run_proto.sh` with the prototype venv; both pin to CPU 2.
