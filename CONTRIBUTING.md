# Contributing

This repository contains the benchmark configs, the benchmark results, and the
reporting scripts that generate the published scikit-learn benchmark
dashboards.

## Setup

Install pixi (>= 0.85):

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Or update an older pixi:

```bash
pixi self-update
```

Install Git LFS before cloning:

```bash
pixi global install git-lfs
git lfs install
```

Then clone the repo. Result files are not downloaded by default (see
["Previewing Dashboards Locally"](#previewing-dashboards-locally)).

From the repo root, run:

```bash
./scripts/setup_sklearn_ref.sh --ref main
```

This checks out scikit-learn in `sklearn-src/`, which the `sklearn-dev`
environment needs (see ["Running Against scikit-learn
Branches"](#running-against-scikit-learn-branches)).

Then check your environment with:

```bash
pixi run -e sklearn-pypi python -m sklbench --config configs/smoke_check_test.py --results-dir ./results/tests/
```

It takes a few dozen seconds and writes a few results under `results/tests`
(ignored by git).

## Architecture

The project uses these Pixi environments:

- `sklearn-pypi`: vanilla scikit-learn
- `sklearn-pypi-freethreading`: the same PyPI wheels as `sklearn-pypi`, on the
  free-threaded (no-GIL) Python 3.14t build. Linux and macOS only.
- `skl-cpu`: Array API on CPU (PyTorch CPU)
- `skl-intel`, `skl-nvidia`: Array API on Intel/NVIDIA GPUs (PyTorch, dpnp)
- `intel`: scikit-learn-intelex on CPU and GPU
- `gbdt`: PyPI scikit-learn with XGBoost, LightGBM and CatBoost, for
  comparing gradient boosting libraries (`configs/gbdt_pareto.py`). On macOS,
  the XGBoost and LightGBM wheels need Homebrew's `libomp`.
- `gbdt-cf`: the same with conda-forge builds (CatBoost still from PyPI)
- `reporting`: dashboard generation and reporting utilities
- `sklearn-cf-*`: conda-forge scikit-learn builds with different BLAS/OpenMP
  backends (see the `[environments]` table in `pixi.toml` for the exact
  matrix)
- `sklearn-dev`: scikit-learn built from a git checkout (see ["Running Against
  scikit-learn Branches"](#running-against-scikit-learn-branches))
- `sklearn-dev-libomp`: the same checkout as `sklearn-dev`, with the
  LLVM/Intel `libomp` runtime
- `sklearn-dev-mkl`: the same checkout as `sklearn-dev`, with numpy/scipy on
  MKL instead of OpenBLAS (and `libomp`, which MKL brings in). x86-64 Linux
  only.
- `sklearn-dev-freethreading`: the same checkout as `sklearn-dev`, on the
  free-threaded (no-GIL) Python 3.14t build. Linux and macOS only.
- `sklearn-dev-nvidia`: the same checkout as `sklearn-dev`, on the CUDA
  platform (`linux-64-cuda-12-9`, CUDA 12.9) for the AWS L4 host. Linux only.

On ARM Linux (`linux-aarch64`, e.g. AWS Graviton), every environment installs
except the MKL, Intel, CUDA and MPS ones.

All environments use Python 3.14. The free-threaded ones
(`sklearn-pypi-freethreading` and `sklearn-dev-freethreading`) set
`PYTHON_GIL=0`, because otherwise importing fastparquet turns the GIL back on.

The repository has a few layers:

- `configs/`: Python benchmark case generators. Public config scripts combine
  workload helpers with implementation selection and expose
  `generate_cases()`. See [configs/README.md](configs/README.md).
- `sklbench/`: the local benchmark package:
    - `sklbench/config/`: Pydantic case models and the config script loader.
    - `sklbench/orchestrator/`: captures the environment, launches one
      subprocess per case, captures logs and errors, and writes result files.
    - `sklbench/codegen/`: renders a case into the stand-alone script that
      runs it (`python -m sklbench.codegen --config ...` to write the scripts of
      a config).
      See [sklbench/codegen/README.md](sklbench/codegen/README.md).
    - `sklbench/reporting/`: result matching, environment summaries and HTML
      helpers. Apart from the initial result matching, it's fully vibe-coded.
- `script_lib/`: `sklbench_script_lib`, what the generated scripts import
  (datasets, result recording, estimator wrappers). A separate package, so
  that `pip` can install it alone to run a script outside of this repository;
  see [script_lib/README.md](script_lib/README.md).
- `results/`: benchmark outputs and environment metadata, tracked with Git
  LFS.
- `dashboards/index.py`: the only entry point for the full dashboard site. It
  generates the index page and calls `generate()` in each
  `dashboards/gen_*.py` module. Those modules read `results/` and write one
  HTML page each, and are not run directly. The cross comparison
  page also writes one data file per variant, and pairs results in the
  browser (`sklbench/reporting/html/speedup_core.js`, tested in
  `tests/test_speedup_comparison.py`).
  `dashboards/index_comparison.py`
  is the separate entry point for the ephemeral per-PR results of
  `pr-comparison.yml` (see COMPARISONS_PR.md). Fully vibe-coded. In the
  dashboard prose, wrap technical terms in `<dfn>` to give them a hover
  definition. The definitions live in `sklbench/reporting/html/glossary.py`.
- `.github/workflows/`: CI. `dashboard-pages.yml` runs `dashboards/index.py`
  on pushes to `main`. `dashboard-preview-build.yml` and
  `dashboard-preview-deploy.yml` build and deploy a preview dashboard for
  each results PR. `pr-comparison.yml` and `run-benchmarks.yml` run the
  benchmarks.

Config scripts are regular Python. `generate_cases()` returns a list of
JSON-serializable case dicts or pydantic case models, and the orchestrator
validates each case before running it. See
[configs/README.md](configs/README.md) for the per-workload generators and
tiers.

## Adding Benchmark Cases

Most case changes start in `configs/_synthetic_trees.py`,
`configs/_synthetic_linear.py` or `configs/_real_datasets.py`, depending on
the workload.

`configs/smoke_check_test.py` is a small matrix covering the Array API Pixi
environments as well as plain sklearn and sklearnex. CI's smoke check
workflows run it. No dashboard lists it in `SOURCE_CONFIGS` (see ["Config →
Dashboard Provenance"](#config--dashboard-provenance)): it checks the
orchestrator and config machinery, not the results.

Preview and validate a config by importing it:

```bash
pixi run -e sklearn-pypi python - <<'PY'
from sklbench.config import load_cases_from_script

cases = load_cases_from_script("configs/smoke_check_test.py")
print(len(cases))
print(cases[0])
PY
```

When adding cases, keep the matrix small enough to run repeatedly, set
estimator and data random states where relevant, and check that the
dashboard matching logic can compare each case to a baseline.

## Running Benchmarks

Run the default scikit-learn configuration:

```bash
pixi run -e sklearn-pypi python -m sklbench --config configs/smoke_check_test.py
```

`run.sh` runs the same `python -m sklbench` command in one or more Pixi
environments:

```bash
./run.sh env1 [env2 ...] [sklbench args...]
```

Arguments up to the first one starting with `-` are Pixi environments. The
rest is passed to `sklbench` unchanged. For example:

```bash
./run.sh sklearn-pypi sklearn-cf-mkl intel --config configs/all_models.py
```

Benchmark records are written under `results/`. To delete the results of a
test run, use `git clean results/ -fd` (this deletes all untracked results).

Once you have results locally, see ["Previewing Dashboards
Locally"](#previewing-dashboards-locally) to look at them.

### Sharing the Benchmark Machines

Two runs on the same machine slow each other down. On intel-xeon,
intel-laptop and the maintainers' laptops, wrap anything you time with
`scripts/benchlock`, which takes a machine-wide lock:

```bash
benchlock --tag "hgb binning A/B" all -- ./run.sh sklearn-pypi --config configs/my_test.py
benchlock status --all-hosts
```

Slot `all` is the whole machine. On intel-xeon, `s0` and `s1` are one socket
each, with the command bound to that socket's CPUs and memory by `numactl`:
`joblib.cpu_count()` returns the socket's 172 CPUs there. Their results carry
the hardware hash of the whole server, so a dashboard tells them apart only by
the thread count of their software environment (see
`dashboards/gen_hptuning_all_models.py`).
`run-benchmarks.yml` and `pr-comparison.yml` hold `all` for the whole
benchmark, setup included, so they wait for local runs and the other way
around. Install or update `benchlock` on every machine with
`scripts/install_benchlock.sh`. On macOS, it needs a recent bash and `flock`
first on the PATH of non-interactive ssh commands:
`pixi global install bash util-linux --expose flock=flock --expose setsid=setsid`,
with `~/.pixi/bin` and `~/.local/bin` added to the PATH in `~/.zshenv`.

## Running Against scikit-learn Branches

To check a performance PR locally, use one of the development Pixi
environments and the scikit-learn setup script. The script keeps a single
scikit-learn checkout in `sklearn-src/`, checks out the requested ref there,
and installs it in editable mode into `sklearn-dev`. `pixi.toml` points
`sklearn-dev` at this path.

```bash
scripts/setup_sklearn_ref.sh --ref main

pixi run -e sklearn-dev python -m sklbench --config configs/smoke_check_test.py
```

To run the same config on a branch from a fork, change the remote and ref.
Since the remote differs from the checkout's current origin, the script
clones it again instead of reusing the checkout:

```bash
scripts/setup_sklearn_ref.sh \
  --remote https://github.com/some-user/scikit-learn.git \
  --ref my-perf-branch

pixi run -e sklearn-dev python -m sklbench --config configs/smoke_check_test.py
```

Only one scikit-learn ref is checked out at a time. Switching back to a
previous remote (for example upstream `main` after a fork) also clones again.
To compare two refs, run the setup script again between the two benchmark
runs.

`run.sh` does this for you when given `env@owner:ref` entries, for example:

```bash
./run.sh sklearn-dev@cakedev0:hgb/use_threads_if sklearn-dev@scikit-learn:main \
    --config configs/hgb_scalability.py
```

Each `env@owner:ref` entry is set up and run in turn.

`sklearn-dev-libomp` installs the same `sklearn-src` checkout into a second
Pixi environment. To compare OpenMP runtimes on the same scikit-learn commit,
pass both environments to `run.sh` with the same ref:

```bash
./run.sh sklearn-dev@scikit-learn:main sklearn-dev-libomp@scikit-learn:main \
    --config configs/hgb_scalability.py
```

`sklearn-dev-mkl` works the same way, for comparing OpenBLAS and MKL on the
same commit. MKL ignores `OPENBLAS_NUM_THREADS`: configs that pin the BLAS
thread count need to set `MKL_NUM_THREADS` too.

`sklearn-dev-freethreading` works the same way, for comparing the regular
and free-threaded Python 3.14 builds on the same commit. It sets
`PYTHON_GIL=0`, because otherwise importing fastparquet turns the GIL back on.

## PR Comparison Benchmarks

To benchmark an upstream scikit-learn PR or branch against `main` from a PR
on this repo, see [COMPARISONS_PR.md](COMPARISONS_PR.md).

## Previewing Dashboards Locally

By default, `results/` is checked out as Git LFS pointer files (small text
stubs), so a clone or `git pull` doesn't download the full results history.

Run the watcher. It downloads the missing result files of the current ref,
generates the pages, and generates them again whenever `results/`,
`sklbench/reporting/` or `dashboards/` changes:

```bash
pixi run -e reporting python watch_dashboards.py
```

To download all results of the current ref by hand, use
`git lfs pull --exclude ""` (a plain `git lfs pull` fetches nothing, see
["Notes"](#notes)).

## Config → Dashboard Provenance

Each dashboard declares which configs its data comes from:

- A runnable config is a `.py` file directly under `configs/` whose name
  doesn't start with an underscore (see `configs/README.md`). Leaf generators
  (`_real_datasets.py`, ...) and the `configs/_utils/` helpers start with an
  underscore so they don't look runnable.
- `sklbench.config.loader.load_cases_from_script` stamps every case with
  `metadata.source_config` (the repo-relative path of the config that was
  run). It is kept in `results/records/*.json`.
- Every `dashboards/gen_*.py` module declares `SOURCE_CONFIGS` (the configs
  it reads) and `SOURCE_ENVS` (the Pixi envs it expects) as module-level
  constants, and filters results with
  `sklbench.reporting.matching.matches_source_configs`.

To find what to rerun after a config change, use `scripts/what_to_rerun.py`:

```bash
pixi run -e reporting python scripts/what_to_rerun.py --dashboard all
pixi run -e reporting python scripts/what_to_rerun.py --dashboard "HistGradientBoosting thread-scalability breakdown" --hardware "Intel Core Ultra laptop"
pixi run -e reporting python scripts/what_to_rerun.py --config configs/hgb_scalability.py
```

`--hardware` (a display name or hash from `dashboards.HARDWARE_NAMES`) keeps
only the envs that can be installed on that machine. This uses
`sklbench.reporting.envs.env_platforms()`, derived from `pixi.toml`, and
`dashboards.HARDWARE_PLATFORMS`.

Results older than this system (without `metadata.source_config`) match no
dashboard's `SOURCE_CONFIGS`, so they don't show up anywhere until rerun.

## Publishing New Results

Make sure Git LFS is set up (`git lfs install`, see ["Setup"](#setup)). You
don't need to pull existing results first: only the new files you add
matter.

Run the relevant benchmarks, then check the generated files:

```bash
git status --short results/
```

Stage the new result and environment JSON files together:

```bash
git add results/
```

Commit and push on a branch and open a PR (for example "RES HGB Macbook
results"). The PR deploys a preview dashboard with your results, as long as a
dashboard's `SOURCE_CONFIGS` lists the config you ran (see ["Config →
Dashboard Provenance"](#config--dashboard-provenance)).

A results PR should only contain results. Open a separate PR for fixes,
enhancements, new configs, etc.

Once the PR is merged into `main`, the GitHub Pages workflow regenerates and
deploys the dashboards.

After deleting records, list the saved scripts and environments that no record
refers to anymore, and delete them with `--delete`:

```bash
pixi run -e reporting python scripts/prune_results.py
```

Each dashboard lists where its results come from, in a collapsed section under
the record count: the CI run, the PR and the commit that added them. Records
written by a GitHub Actions run store the run URL (`ci_run_url`). For the
others, `sklbench/reporting/provenance.py` reads the git history, so the
dashboard workflows check out the full history.

## Notes

`results/*.json` and `results/**/*.json` are tracked with Git LFS through
`.gitattributes`. Don't bypass LFS for benchmark results.

`.lfsconfig` sets `fetchexclude = *`, so clones and plain `git lfs
pull`/`fetch` don't download `results/` content by default. This protects the
repo's LFS quota (see ["Previewing Dashboards
Locally"](#previewing-dashboards-locally)). CI workflows pass their own
`--include`, but `-I` alone only overrides `fetchinclude`: `fetchexclude = *`
still applies and blocks everything, so these workflows must also pass
`--exclude ""`.

**Cloud machines can have high tail variability**, especially for scaling
studies and short workloads. Prefer stable local or dedicated hardware when
deciding whether one representative case can replace a broader matrix.
