# sklbench-script-lib

What the generated benchmark scripts of
[scikit-learn-benchmarks](https://github.com/probabl-ai/scikit-learn-benchmarks)
import. Install it to run a script in your own environment:

```bash
pip install "sklbench-script-lib[datasets] @ git+https://github.com/probabl-ai/scikit-learn-benchmarks#subdirectory=script_lib"
python script.py  # prints the times of each repeat
```

Add `@<commit>` after the repository URL to get the version a script ran
with. The "script" links of the dashboards give the full command.

The library that the script benchmarks (scikit-learn-intelex, cuML, torch,
...) is not a dependency: install it yourself. The `datasets` extra adds
fastparquet and h5py, which only the scripts running on a real dataset need.

To run a script in the environment of a published result instead, use a
checkout of the repository and its pixi environments (see
[sklbench/codegen/README.md](../sklbench/codegen/README.md)).

## Content

- `helpers.py`: `load_data` (real datasets), the `Recorder` that describes
  the data, computes the quality metrics and writes the result rows, and the
  helpers of the hyperparameter tuning scripts.
- `datasets/`: loaders and cache of the real datasets, and the generators of
  synthetic data that scikit-learn does not have (see
  [datasets/README.md](sklbench_script_lib/datasets/README.md)).
- `wrappers/`: parameter adapters for cuML, and the wrappers that time the
  phases of `fit` (they rely on private scikit-learn code, so they may not
  work with another scikit-learn version than the one of the result).
- `metrics.py`: the quality metrics of each kind of estimator.
- `encoders.py`: an encoder of categorical columns whose kind of encoding is a
  parameter, for the searches that tune it.

Real datasets are downloaded once to the directory named by
`SKLBENCH_DATA_CACHE` (`data_cache` in the current directory by default).

This package must not import `sklbench`: the scripts have to run without the
rest of the repository.
