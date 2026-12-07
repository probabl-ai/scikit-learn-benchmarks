# Benchmark scripts and runners

One expanded benchmark case runs in its own subprocess:

- a Python config script generates validated benchmark cases;
- the orchestrator records environments, launches one subprocess per case,
  captures logs and errors, and writes result files;
- the subprocess loads data, runs the repetitions, and writes JSONL.

## Estimator cases: generated scripts

`sklbench/codegen` renders an estimator case into a stand-alone script, and
that script is what the orchestrator runs. To read or reuse the script of a
case:

```bash
python -m sklbench.codegen --record results/records/NAME.json
python -m sklbench.codegen --config configs/all_models.py -o scripts/
python script.py  # prints the times of each repeat
```

A script spells out the generation of synthetic data, the estimator, its
parameters, the seeds and the timed steps. The preprocessing of a real
dataset is declared above the main loop, in a `preprocess` function that only
holds what the case needs: the train/test split, the encoders and the
conversion to the library, device, dtype and order of the case. For generated
data, the conversion is written in the main loop (`sklbench/codegen/data.py`).
The script imports the rest from `sklbench/runners/script_helpers.py`: loading
of real datasets, the description of the data, quality metrics, and the
`Recorder` that writes the result rows. Estimators with phase timers or
parameter adapters are imported from `estimator/wrappers/`.

Generated data that needs no conversion has no preprocessing step, so its
records have no "preprocessing" time.

Rendering a script takes facts that only the benchmark environment knows
(`sklbench/codegen/facts.py`): where the estimator is imported from, the
default split and the number of classes of the dataset, the scikit-learn
version, whether the device has float64. The search runner still builds its
preprocessing from `datasets/preprocessing.py`: a test checks that both give
the same data.

The templates (`sklbench/codegen/templates/`) write each statement on one
line, and `ruff format` wraps them. ruff is pinned in `pixi.toml` so that a
script is formatted the same way in every environment.

The record of a run keeps the hash of its script, the `facts` needed to
render it again (see `sklbench/codegen/facts.py`) and the commit of this
repository. The "script" link of the
"Detailed results" tables of the dashboards opens the script rendered again
from the record (`sklbench/reporting/scripts.py`), and says whether it is the
one that ran: its hash differs after a change of the templates or of the ruff
version. The page also gives the commands to run the script in the
environment of the result: the commit to check out and the pixi environment.

## Other cases: runner modules

Hyperparameter tuning cases still run through a generic runner:

```bash
python -m sklbench.runners.hptuning \
  --case-file /path/to/case.json \
  --n-runs 3 \
  --output-jsonl /tmp/sklbench-result.jsonl
```

## CLI contract

Scripts and runners accept `--n-runs` and `--output-jsonl`. The output file
has one JSON object per repetition. The orchestrator handles environment
capture, timeouts, stdout/stderr capture and writing the final record.
