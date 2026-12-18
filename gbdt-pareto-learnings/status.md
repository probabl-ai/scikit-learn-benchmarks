# Status (2026-10-12, updated after the LightGBM investigation)

## Upstream issue: HGB diverges with default parameters (NOT POSTED)

Draft: [issue/issue.md](issue/issue.md), reproducer: [issue/reproducer.py](issue/reproducer.py).
It follows scikit-learn's bug template: shuttle reproducer with default parameters, mechanism
(the dumped covtype leaf), other libraries' defaults on shuttle, and three possible fixes with
results for the step cap and L2 (findings 1, experiments E14 to E20).

Before posting:
1. **Rerun the reproducer on upstream `main`.** Its output in the draft is from conda-forge
   1.9.1 (`n_iter_` 11, largest leaf 4,998, test log loss 0.2131). The covtype divergence was
   also seen on #34935 (based on `main`), but the shuttle script itself wasn't run on `main`.
2. **Test option 2**, a larger minimum hessian sum per leaf (XGBoost's `min_child_weight=1`).
   `min_hessian_to_split=1e-3` is hardcoded in HGB, so it takes a small patch like
   `scripts/experiments/hgb_capped.py`. Same cases as the L2 study: shuttle and fraud with
   defaults, the 10 diverging covtype fits, and the well-behaved datasets for the cost.
   The draft says "I haven't tested option 2".
3. **Decide what to propose.** The draft concludes: the cap (option 1) is the minimal fix,
   identical models wherever nothing diverges; L2 (option 3) is more effective (fraud 0.980 vs
   0.956) but changes every model and multiplies early-stopping iterations (pendigits 77 to
   1,049 at L2 = 1). The template also asks whether you want to work on the fix.
4. **AI disclosure.** The draft is in the first person ("I dumped...", "I tested...") and was
   drafted with Claude. Add a disclosure line if you post it as is.
5. **Duplicates**: searched on 2026-10-10, no existing report. Closest: #11452 (2018, the old
   `GradientBoostingClassifier` loss blowing up at a high learning rate). Search again just
   before posting.
6. Kept out of the draft on purpose: the K/(K - 1) factor (finding 2, a learning-rate rescale).

Possible follow-ups once posted:
- LightGBM diverges on shuttle with defaults too (log loss 2.78). Could be mentioned to
  LightGBM, but `max_delta_step` exists there, so it's a defaults question.
- Other log-link losses (Poisson, gamma) could have the same tiny-hessian problem. Not tested.

## HGB histogram speed-ups (prototype, nothing proposed upstream)

Finding 10, E24 to E27. The patch is [prototype/hgb_rowwise_histograms.patch](prototype/hgb_rowwise_histograms.patch),
on upstream `main` `102e5daf66`. The clone and venv it was built in were in the session
scratchpad and are gone; `prototype/build.sh` shows how to rebuild (a venv on the
`sklearn-dev` env with `--system-site-packages`, `prototype/sitecustomize.py` in its
site-packages, `pip install --no-build-isolation --no-deps -Cbuild-dir=build .`).

The env var switches are prototype-only. Possible next steps, easiest first:
1. **Skip unused bins** in non-root histograms (zeroing and subtraction). Identical models,
   1.0x to 1.3x on 1 thread, nothing to decide. Measure with threads, then a PR.
2. **Row-wise histograms** with a row-major copy of the binned data. Needs a multithreaded
   version (one feature block per thread is the simplest) and a rule for when to use it. Worth
   measuring on the synthetic workloads of `hgb_scalability.py` too, and the extra memory.
3. **Sparse rows**, only with a reliable rule (kddcup09_churn 3x to 4x, covtype 0.85x).
4. Not looked at: why covtype stays 1.35x behind LightGBM with dense rows, and HGB's
   per-node costs on small data (california_housing: 0.78s vs 0.50s, histograms 25%).

All timings are from the local laptop. They should be confirmed on intel-laptop or a GNR
socket before quoting them anywhere.

## PR #141 (probabl-ai/scikit-learn-benchmarks, branch `gbdt-pareto`)

Open, everything pushed, last commit `3aae8886` (HGB (PR) single-thread results). Preview:
https://pr-141.sklbench-dashboard-preview.pages.dev/gbdt_pareto

Contents: `gbdt` env, 5 configs, `hgb_target` and `catboost` preprocessing kinds, XGBoost and
CatBoost wrappers, the dashboard, and results:
- intel-laptop: 504 `gbdt` + 144 HGB (PR) cases (both wait policies);
- GNR: 288 + 72 (active wait by default);
- GNR single thread: 288 + 72, hardware hash `7e7d2b` aliased to `534824`.

The PR description and the dashboard "Findings" are up to date with all of this. CONTRIBUTING.md
asks for results in a separate PR; here they're separate commits in the same PR.

## On `main` (pushed directly)

- `0e5acafa`: `TargetEncoder` target type fix for regression (finding 9).
- `f88a376d`: TODO on the `hptuning.py` comment about Ridge ames_housing being "too slow" for
  sklearnex.
- `dc971f3f`: deleted the 34 Ridge ames_housing records and 11 profiles measured with the bug.
  These cases have no results until the next full rerun.

## Machines

- GNR and intel-laptop: back on the branches they were on before (GNR
  `restore-logistic-lbfgs-only-config`, intel-laptop `main`), clean, my clones and backups
  deleted, locks free.
- `sklearn-src` on both points to #34935's branch (`fdf91f5ef7`, HTTPS clone). The GNR's used
  to be `hgb/use_threads_if` over SSH. `run.sh` checks out whatever the next run asks for.
- Local: branch `gbdt-pareto` kept (PR open). The worktree I used was in the session
  scratchpad, which goes away with the session: run `git worktree prune` if git still lists it.

## Open questions

- **XGBoost on capped native categoricals** stays ~0.04 below the others on kddcup09_churn and
  amazon_employee_access, and `min_child_weight` up to 5 doesn't fix it (E12). Target encoding
  alone fixed it in E7. Not explained.
- **CatBoost's L2** is not matched (`l2_leaf_reg=3` vs 0.1 elsewhere), since its scale differs.
- **`_real_datasets.py` still uses the "hgb" kind** (cap 252, native only), so the other HGB
  configs have the kddcup09_churn overfitting. Switching to `hgb_target` is a one-line change
  but needs those cases rerun. Some of its HGB cases also have no L2.
- **skore's baseline**: `TargetEncoder` instead of `StringEncoder` for high-cardinality
  columns was better or equal and 2x to 5x faster on 3 datasets (E9). Not communicated to
  skore/skrub; only 3 binary datasets tested.
- **#34935 on `stumps` without active wait** is ~8% slower than `main` on kddcup09_churn (and
  ~9% on covtype vs 1.9.1). Arthur doesn't care much about stumps.
- **Single-thread runs exist only for the GNR.** None on the laptops.
- **Hardware capture depends on CPU affinity** (the `7e7d2b` alias). A capture that ignores
  the process's affinity would avoid future aliases.
