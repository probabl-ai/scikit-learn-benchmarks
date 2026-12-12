"""Tests for the `sklbench-compare` directive parser.

`scripts/parse_compare_directive.py` is a workflow script, not a package
module, so load it by path. The GPU case is covered here because the
directive is what decides whether the AWS L4 host gets provisioned at all.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "parse_compare_directive.py"


def _load_parser():
    spec = importlib.util.spec_from_file_location("parse_compare_directive", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parser = _load_parser()


def _directive(runs: str) -> str:
    return f"sklearn_ref: some-user:feature\nruns: {runs}\n"


def test_base_ref_defaults_to_scikit_learn_main():
    assert parser.parse_fields(_directive("configs/x.py"))["sklearn_base"] == "scikit-learn:main"


def test_base_ref_is_passed_through():
    sha = "2b275865c5c3a73d5c5f14be4b514cfc34cc9645"
    parsed = parser.parse_fields(
        _directive("configs/x.py") + f"sklearn_base_ref: scikit-learn:{sha}\n"
    )
    assert parsed["sklearn_base"] == f"scikit-learn:{sha}"
    assert parsed["sklearn_head_ref"] == "feature"


@pytest.mark.parametrize("base", ["main", "bad owner:main", "some-user:feature"])
def test_invalid_base_ref_is_rejected(base):
    # The last one is valid on its own but is the same ref as `sklearn_ref`.
    with pytest.raises(parser.Malformed):
        parser.parse_fields(_directive("configs/x.py") + f"sklearn_base_ref: {base}\n")


def test_gpu_runner_with_source_built_cuda_env_is_accepted():
    parsed = parser.parse_fields(
        _directive("aws-nvidia-l4#sklearn-dev-nvidia#configs/all_models.py")
    )
    assert parsed["runs"] == [
        {
            "runner": "aws-nvidia-l4",
            "env": "sklearn-dev-nvidia",
            "config": "configs/all_models.py",
        }
    ]
    assert parsed["runners"] == ["aws-nvidia-l4"]


def test_unknown_runner_is_rejected_with_accepted_values():
    with pytest.raises(parser.Malformed) as excinfo:
        parser.parse_fields(_directive("intel-nope#configs/all_models.py"))

    message = str(excinfo.value)
    assert "intel-nope" in message
    for runner in ("intel-laptop", "intel-xeon", "aws-nvidia-l4"):
        assert runner in message


@pytest.mark.parametrize("env", ["sklearn-pypi", "cuml", "intel"])
def test_reference_env_is_accepted_without_a_ref(env):
    parsed = parser.parse_fields(
        _directive(f"aws-nvidia-l4#{env}#configs/kmeans_array_api.py")
    )
    assert parsed["runs"] == [
        {
            "runner": "aws-nvidia-l4",
            "env": env,
            "config": "configs/kmeans_array_api.py",
        }
    ]


def test_unknown_env_is_rejected_with_accepted_values():
    with pytest.raises(parser.Malformed) as excinfo:
        parser.parse_fields(_directive("aws-nvidia-l4#sklearn-cf-mkl#configs/all_models.py"))

    message = str(excinfo.value)
    assert "sklearn-cf-mkl" in message
    for env in (
        "sklearn-dev",
        "sklearn-dev-nvidia",
        "sklearn-pypi",
        "cuml",
        "intel",
    ):
        assert env in message


def test_bare_entry_defaults_to_the_intel_pair_with_its_own_env():
    parsed = parser.parse_fields(_directive("configs/all_models.py"))
    assert parsed["runners"] == ["intel-laptop", "intel-xeon"]
    assert parsed["runs"] == [
        {"runner": "intel-laptop", "env": "sklearn-dev", "config": "configs/all_models.py"},
        {"runner": "intel-xeon", "env": "sklearn-dev", "config": "configs/all_models.py"},
    ]


def test_bare_entry_matches_explicit_intel_all():
    assert parser.parse_fields(_directive("configs/all_models.py")) == parser.parse_fields(
        _directive("intel-all#configs/all_models.py")
    )


def test_explicit_all_runner_covers_every_machine():
    parsed = parser.parse_fields(_directive("all#configs/all_models.py"))
    assert parsed["runners"] == ["intel-laptop", "intel-xeon", "aws-nvidia-l4"]
    assert parsed["runs"] == [
        {"runner": "intel-laptop", "env": "sklearn-dev", "config": "configs/all_models.py"},
        {"runner": "intel-xeon", "env": "sklearn-dev", "config": "configs/all_models.py"},
        {"runner": "aws-nvidia-l4", "env": "sklearn-dev-nvidia", "config": "configs/all_models.py"},
    ]


def test_explicit_auto_env_resolves_per_machine():
    assert parser.parse_fields(_directive("auto#configs/all_models.py")) == parser.parse_fields(
        _directive("configs/all_models.py")
    )
    assert parser.parse_fields(_directive("intel-xeon#auto#configs/all_models.py"))["runs"] == [
        {"runner": "intel-xeon", "env": "sklearn-dev", "config": "configs/all_models.py"}
    ]
    assert parser.parse_fields(_directive("aws-nvidia-l4#auto#configs/all_models.py"))["runs"] == [
        {"runner": "aws-nvidia-l4", "env": "sklearn-dev-nvidia", "config": "configs/all_models.py"}
    ]


def test_explicit_env_wins_over_the_auto_default():
    parsed = parser.parse_fields(_directive("sklearn-dev-freethreading#configs/all_models.py"))
    assert parsed["runs"] == [
        {
            "runner": runner,
            "env": "sklearn-dev-freethreading",
            "config": "configs/all_models.py",
        }
        for runner in ("intel-laptop", "intel-xeon")
    ]


def test_explicit_runner_with_no_env_resolves_auto_for_that_machine():
    parsed = parser.parse_fields(_directive("aws-nvidia-l4#configs/all_models.py"))
    assert parsed["runs"] == [
        {"runner": "aws-nvidia-l4", "env": "sklearn-dev-nvidia", "config": "configs/all_models.py"}
    ]
    parsed = parser.parse_fields(_directive("aws-nvidia-l4#sklearn-dev#configs/all_models.py"))
    assert parsed["runs"] == [
        {"runner": "aws-nvidia-l4", "env": "sklearn-dev", "config": "configs/all_models.py"}
    ]


def test_intel_all_still_means_the_intel_pair_only():
    parsed = parser.parse_fields(_directive("intel-all#configs/all_models.py"))
    assert parsed["runners"] == ["intel-laptop", "intel-xeon"]
    assert parsed["runs"] == [
        {"runner": "intel-laptop", "env": "sklearn-dev", "config": "configs/all_models.py"},
        {"runner": "intel-xeon", "env": "sklearn-dev", "config": "configs/all_models.py"},
    ]
    assert "aws-nvidia-l4" not in parsed["runners"]


def test_machine_without_an_auto_mapping_is_a_hard_error(monkeypatch):
    mapping = dict(parser.AUTO_ENV_BY_RUNNER)
    del mapping["aws-nvidia-l4"]
    monkeypatch.setattr(parser, "AUTO_ENV_BY_RUNNER", mapping)

    with pytest.raises(parser.Malformed) as excinfo:
        parser.parse_fields(_directive("aws-nvidia-l4#auto#configs/all_models.py"))

    assert "aws-nvidia-l4" in str(excinfo.value)


def test_auto_lookup_helper_names_the_unmapped_machine():
    with pytest.raises(parser.Malformed) as excinfo:
        parser._resolve_env("auto", "intel-nope")

    assert "intel-nope" in str(excinfo.value)


def test_intel_only_directive_is_unchanged():
    parsed = parser.parse_fields(
        _directive(
            "intel-xeon#sklearn-dev-libomp#configs/pipeline.py, "
            "intel-laptop#sklearn-dev-mkl#configs/all_models.py"
        )
    )
    assert parsed["runners"] == ["intel-xeon", "intel-laptop"]
    assert parsed["runs"] == [
        {"runner": "intel-xeon", "env": "sklearn-dev-libomp", "config": "configs/pipeline.py"},
        {"runner": "intel-laptop", "env": "sklearn-dev-mkl", "config": "configs/all_models.py"},
    ]


def test_split_keeps_the_intel_entries_of_an_intel_only_directive():
    intel_runners, has_intel = parser.split_runner_matrix(["intel-laptop", "intel-xeon"])
    assert intel_runners == ["intel-laptop", "intel-xeon"]
    assert has_intel is True


def test_split_placeholders_the_matrix_of_an_aws_only_directive():
    intel_runners, has_intel = parser.split_runner_matrix(["aws-nvidia-l4"])
    assert intel_runners == [parser.EMPTY_MATRIX_PLACEHOLDER]
    assert has_intel is False


def test_split_keeps_every_non_gpu_runner_of_a_mixed_directive():
    intel_runners, has_intel = parser.split_runner_matrix(
        ["intel-xeon", "aws-nvidia-l4", "intel-laptop"]
    )
    assert intel_runners == ["intel-xeon", "intel-laptop"]
    assert has_intel is True


def test_split_excludes_exactly_the_runners_in_gpu_runners(monkeypatch):
    monkeypatch.setattr(parser, "GPU_RUNNERS", ("aws-nvidia-l4", "aws-h100"))
    intel_runners, has_intel = parser.split_runner_matrix(["aws-h100", "intel-xeon"])
    assert intel_runners == ["intel-xeon"]
    assert has_intel is True

    intel_runners, has_intel = parser.split_runner_matrix(["aws-h100"])
    assert intel_runners == [parser.EMPTY_MATRIX_PLACEHOLDER]
    assert has_intel is False


def test_cli_writes_gpu_run_as_json(tmp_path):
    body = tmp_path / "body.md"
    body.write_text(
        "Intro text.\n\n```sklbench-compare\n"
        "sklearn_ref: some-user:feature\n"
        "runs: aws-nvidia-l4#sklearn-dev-nvidia#configs/all_models.py\n"
        "```\n"
    )
    github_output = tmp_path / "github_output"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--body-file",
            str(body),
            "--github-output",
            str(github_output),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    outputs = dict(
        line.split("=", 1)
        for line in github_output.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.startswith("runs<<")
    )
    assert outputs["ok"] == "true"
    assert json.loads(outputs["runs"]) == [
        {
            "runner": "aws-nvidia-l4",
            "env": "sklearn-dev-nvidia",
            "config": "configs/all_models.py",
        }
    ]
    assert outputs["has_intel"] == "false"
    assert json.loads(outputs["intel_runners"]) == ["none"]


def test_cli_splits_a_mixed_directive_for_the_two_matrix_jobs(tmp_path):
    body = tmp_path / "body.md"
    body.write_text(
        "Intro text.\n\n```sklbench-compare\n"
        "sklearn_ref: some-user:feature\n"
        "runs: all#configs/all_models.py\n"
        "```\n"
    )
    github_output = tmp_path / "github_output"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--body-file",
            str(body),
            "--github-output",
            str(github_output),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    outputs = dict(
        line.split("=", 1)
        for line in github_output.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.startswith("runs<<")
    )
    assert json.loads(outputs["runners"]) == ["intel-laptop", "intel-xeon", "aws-nvidia-l4"]
    assert outputs["has_intel"] == "true"
    assert json.loads(outputs["intel_runners"]) == ["intel-laptop", "intel-xeon"]
