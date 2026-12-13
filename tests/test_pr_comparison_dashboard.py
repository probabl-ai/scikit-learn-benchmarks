"""dashboards/index_comparison.py pairs each implementation of an env with
its own baseline, e.g. torch and cupy in sklearn-dev-nvidia."""

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = "basehash"
VARIANT = "varianthash"
HARDWARE = "hwhash"
TORCH = {
    "library": "sklearn",
    "device": "cuda",
    "data_library": "torch",
    "sklearn_context": {"array_api_dispatch": True},
}
CUPY = {**TORCH, "data_library": "cupy"}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _software_env(owner: str, ref: str) -> dict:
    return {
        "pixi_environment_name": "sklearn-dev-nvidia",
        "pixi_packages": {"python": {"version": "3.14"}},
        "runtime_imports": {
            "sklearn": {
                "git": {
                    "remote": f"https://github.com/{owner}/scikit-learn.git",
                    "ref": ref,
                    "commit": "0" * 40,
                }
            }
        },
    }


def _write_record(results: Path, index: int, software: str, implementation: dict, fit_ms: float):
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index)
    desc = {"samples": 1000, "features": 20}
    _write_json(
        results / "records" / f"record_{timestamp.strftime('%Y%m%dT%H%M%S%f')}Z.json",
        {
            "hardware_hash": HARDWARE,
            "software_hash": software,
            "case": {
                "metadata": {"source_config": "configs/x.py"},
                "algorithm": {
                    "estimator": "LogisticRegression",
                    "estimator_params": {"solver": "newton-cholesky"},
                },
                "data": {
                    "source": "make_classification",
                    "generation_kwargs": {"n_samples": 1000, "n_features": 20},
                },
                "implementation": implementation,
            },
            "results": [
                {
                    "time_ms": {"fit": fit_ms, "predict": 1.0},
                    "data_desc": {"fit": desc, "predict": desc},
                    "metrics": {},
                    "attributes": {},
                }
            ],
            "failed_case": None,
        },
    )


def _table_rows(html: str) -> list[dict]:
    start = re.search(r'sklbenchInitTable\("[^"]+", ', html).end()
    rows, _ = json.JSONDecoder().raw_decode(html[start:].replace("<\\/", "</"))
    return rows


def test_each_implementation_is_compared_to_its_own_baseline(tmp_path):
    results = tmp_path / "results"
    _write_json(results / "software-envs" / f"{BASE}.json", _software_env("scikit-learn", "main"))
    _write_json(results / "software-envs" / f"{VARIANT}.json", _software_env("some-user", "feature"))
    _write_json(results / "hardware-envs" / f"{HARDWARE}.json", {"CPU": {"name": "test CPU"}})
    # The cupy baseline is the most recent record, which a match that ignores
    # the implementation would keep as the only baseline for both variants.
    _write_record(results, 0, BASE, TORCH, fit_ms=100.0)
    _write_record(results, 1, BASE, CUPY, fit_ms=400.0)
    _write_record(results, 2, VARIANT, TORCH, fit_ms=50.0)
    _write_record(results, 3, VARIANT, CUPY, fit_ms=100.0)

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "dashboards" / "index_comparison.py"), "--output-dir", "site"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )

    rows = _table_rows((tmp_path / "site" / "pr_comparison.html").read_text())
    speedups = {
        row["implementation"]: row["fit_speedup"] for row in rows if row["variant"] == "feature"
    }
    assert speedups == {"sklearn-torch-cuda": 2.0, "sklearn-cupy-cuda": 4.0}
