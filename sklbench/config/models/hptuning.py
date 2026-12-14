from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .base import BaseCase, JsonDict, Section
from .estimator import Algorithm, Data, Implementation


class HPTuning(Section):
    # Each candidate maps pipeline param paths (e.g. "estimator__C") to one
    # value. Every candidate is fit on the `n_splits` splits of `cv`.
    candidates: list[JsonDict] = Field(default_factory=lambda: [{}])
    # Instead of `candidates`: the script draws `n_candidates` points of
    # `space` with `sklbench_script_lib.helpers.draw_candidates`, and shows
    # the space rather than hundreds of candidates.
    space: dict[str, list] | None = None
    n_candidates: int | None = Field(default=None, ge=1)
    candidates_seed: int = 0
    # "shuffle_split": `n_splits` random train/test splits of `test_size`.
    # "kfold": `n_splits` shuffled folds (stratified for classification),
    # `test_size` is unused.
    cv: Literal["shuffle_split", "kfold"] = "shuffle_split"
    # "n_jobs" ties the number of splits to the number of workers, so each
    # worker has as many fits to do at every point of an `n_jobs` sweep.
    n_splits: int | Literal["n_jobs"] = 3
    test_size: float = 0.2
    random_state: int = 42
    # None picks "r2" for a dataset without classes, "roc_auc" for two
    # classes and "roc_auc_ovr" for more. "silhouette" is for clustering.
    scoring: str | None = None
    # Must be smaller than the dataset: the script subsamples without checking.
    max_samples: int | None = None
    joblib_backend: str = "loky"
    # Outer: parallel candidate fits (separate workers, via
    # `joblib_backend`). Inner: threads each fit may use (BLAS/OpenMP),
    # passed to `joblib.parallel_config(inner_max_num_threads=...)`; None
    # keeps joblib's default (cpu_count() // n_jobs).
    n_jobs: int = 1
    inner_max_num_threads: int | None = None
    # For a search that uses every logical CPU of the machine it runs on:
    # the script runs as many fits of `threads_per_fit` threads at a time as
    # the machine has room for (`cpu_count() // threads_per_fit`), and
    # leaves the threads of each worker to joblib's default. Replaces
    # `n_jobs` and `inner_max_num_threads`.
    threads_per_fit: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_n_splits(self) -> "HPTuning":
        if self.n_splits == "n_jobs" and self.n_jobs < 1:
            raise ValueError('n_splits="n_jobs" needs a positive n_jobs.')
        return self

    @model_validator(mode="after")
    def _check_threads_per_fit(self) -> "HPTuning":
        if self.threads_per_fit is None:
            return self
        if self.n_jobs != 1 or self.inner_max_num_threads is not None or self.n_splits == "n_jobs":
            raise ValueError(
                "threads_per_fit sets the workers and their threads: n_jobs, "
                'inner_max_num_threads and n_splits="n_jobs" are not supported with it.'
            )
        return self

    @model_validator(mode="after")
    def _check_space(self) -> "HPTuning":
        if (self.space is None) != (self.n_candidates is None):
            raise ValueError("space and n_candidates go together.")
        if self.space is not None and "candidates" in self.model_fields_set:
            raise ValueError("Set either candidates or space, not both.")
        return self

    @property
    def candidate_count(self) -> int:
        return len(self.candidates) if self.space is None else self.n_candidates

    def all_candidates(self) -> list[JsonDict]:
        """The candidates the script fits, drawn from `space` if it is set."""
        if self.space is None:
            return self.candidates
        from sklbench_script_lib.helpers import draw_candidates

        return draw_candidates(self.space, self.n_candidates, self.candidates_seed)

    @property
    def n_splits_count(self) -> int:
        return self.n_jobs if self.n_splits == "n_jobs" else self.n_splits


class HPTuningCase(BaseCase):
    algorithm: Algorithm
    data: Data
    implementation: Implementation = Field(
        default_factory=lambda: Implementation(library="sklearn")
    )
    hptuning: HPTuning = Field(default_factory=HPTuning)

    @model_validator(mode="after")
    def _check_data(self) -> "HPTuningCase":
        if self.data.generation_kwargs is not None:
            raise ValueError("A search needs a real dataset: generation_kwargs is not supported.")
        # The search gets the data as loaded: its script has no conversion.
        ignored = {
            "data.order": self.data.order,
            "data.dtype": self.data.dtype,
            "implementation.data_library": self.implementation.data_library,
        }
        ignored = [name for name, value in ignored.items() if value is not None]
        if ignored:
            raise ValueError(f"A search does not convert its data: {', '.join(ignored)} not supported.")
        return self

    def name(self, shortened: bool = False, separator: str = " ") -> str:
        return separator.join(
            [
                "hptuning",
                self.algorithm.estimator,
                self.data.name(shortened=shortened),
                f"k{self.hptuning.candidate_count}_splits{self.hptuning.n_splits_count}",
                (
                    f"n_jobs{self.hptuning.n_jobs}"
                    if self.hptuning.threads_per_fit is None
                    else f"threads{self.hptuning.threads_per_fit}"
                ),
            ]
        )
