import importlib
import inspect
import logging
from typing import Any

from sklearn.base import BaseEstimator


logger = logging.getLogger(__name__)

ModuleContentMap = dict[str, list[Any]]


def get_module_members(
    module_names_chain: list | str,
) -> tuple[ModuleContentMap, ModuleContentMap]:
    def get_module_name(module_names_chain: list[str]) -> str:
        name = module_names_chain[0]
        for subname in module_names_chain[1:]:
            name += "." + subname
        return name

    def merge_maps(
        first_map: ModuleContentMap, second_map: ModuleContentMap
    ) -> ModuleContentMap:
        output = dict()
        all_keys = set(first_map.keys()) | set(second_map.keys())
        for key in all_keys:
            if key in first_map and key in second_map:
                output[key] = first_map[key] + second_map[key]
            elif key in first_map:
                output[key] = first_map[key]
            elif key in second_map:
                output[key] = second_map[key]
        return output

    if isinstance(module_names_chain, str):
        module_names_chain = [module_names_chain]
    module_name = get_module_name(module_names_chain)
    classes_map: ModuleContentMap = dict()
    functions_map: ModuleContentMap = dict()

    try:
        module = importlib.__import__(module_name, globals(), locals(), [], 0)
        for subname in module_names_chain[1:]:
            module = getattr(module, subname)
    except ModuleNotFoundError:
        return dict(), dict()

    for name, obj in inspect.getmembers(module):
        if inspect.isclass(obj):
            if name in classes_map and obj not in classes_map[name]:
                classes_map[name].append(obj)
            else:
                classes_map[name] = [obj]
        elif inspect.isfunction(obj):
            if name in functions_map and obj not in functions_map[name]:
                functions_map[name].append(obj)
            else:
                functions_map[name] = [obj]

    if hasattr(module, "__all__"):
        for name in module.__all__:
            sub_classes_map, sub_functions_map = get_module_members(
                module_names_chain + [name]
            )
            classes_map = merge_maps(classes_map, sub_classes_map)
            functions_map = merge_maps(functions_map, sub_functions_map)

    return classes_map, functions_map


WRAPPERS_PACKAGE = "sklbench_script_lib.wrappers"

# Always used: they turn scikit-learn-like constructor parameters into the
# ones of cuML, and make XGBoost and CatBoost default to one thread per
# physical core like scikit-learn.
parameter_adapters = {
    ("cuml", "LogisticRegression"): "cuml_estimators.LogisticRegression",
    ("cuml", "Ridge"): "cuml_estimators.Ridge",
    ("cuml", "RandomForestClassifier"): "cuml_estimators.RandomForestClassifier",
    ("cuml", "RandomForestRegressor"): "cuml_estimators.RandomForestRegressor",
    ("cuml", "KMeans"): "cuml_estimators.KMeans",
    ("cuml", "DBSCAN"): "cuml_estimators.DBSCAN",
    ("cuml", "HDBSCAN"): "cuml_estimators.HDBSCAN",
    ("xgboost", "XGBClassifier"): "gbdt_xgboost.XGBClassifier",
    ("xgboost", "XGBRegressor"): "gbdt_xgboost.XGBRegressor",
    ("catboost", "CatBoostClassifier"): "gbdt_catboost.CatBoostClassifier",
    ("catboost", "CatBoostRegressor"): "gbdt_catboost.CatBoostRegressor",
}
# Used when the case sets `algorithm.phase_timings`: they time the phases of `fit`.
phase_timing_wrappers = {
    ("sklearn", "HistGradientBoostingClassifier"): "instrumented_hgb.HistGradientBoostingClassifier",
    ("sklearn", "HistGradientBoostingRegressor"): "instrumented_hgb.HistGradientBoostingRegressor",
    ("sklearn", "RandomForestClassifier"): "instrumented_rf.RandomForestClassifier",
    ("sklearn", "RandomForestRegressor"): "instrumented_rf.RandomForestRegressor",
    ("sklearn", "KMeans"): "instrumented_kmeans.KMeans",
}


def wrapper_of(library_name: str, estimator_name: str, phase_timings: bool = False) -> str | None:
    """The wrapper of `sklbench_script_lib.wrappers` a case runs through, as
    "module.Class", None without one."""
    key = (library_name, estimator_name)
    if not phase_timings:
        return parameter_adapters.get(key)
    if key not in phase_timing_wrappers:
        raise ValueError(f"No wrapper times the phases of {library_name} {estimator_name}.")
    return phase_timing_wrappers[key]


def _get_wrapped_estimator(library_name: str, estimator_name: str, phase_timings: bool):
    wrapped_estimator = wrapper_of(library_name, estimator_name, phase_timings)
    if wrapped_estimator is None:
        return None

    module_name, class_name = wrapped_estimator.rsplit(".", 1)
    module = importlib.import_module(f"{WRAPPERS_PACKAGE}.{module_name}")
    return getattr(module, class_name)


def get_estimator(library_name: str, estimator_name: str, phase_timings: bool = False):
    # Public classes can be remapped here to wrappers when sklearn API
    # compatibility needs a small adapter.
    estimator = _get_wrapped_estimator(library_name, estimator_name, phase_timings)
    if estimator is not None:
        return estimator

    classes_map, _ = get_module_members(library_name.split("."))
    if estimator_name not in classes_map:
        raise ValueError(
            f"Unable to find {estimator_name} estimator in {library_name} module."
        )
    if len(classes_map[estimator_name]) != 1:
        logger.debug(
            f'List of estimator with name "{estimator_name}": '
            f"{classes_map[estimator_name]}"
        )
        logger.debug(
            f"Found {len(classes_map[estimator_name])} classes for "
            f'"{estimator_name}" estimator name. '
            f"Using first {classes_map[estimator_name][0]}."
        )
    estimator = classes_map[estimator_name][0]
    if not issubclass(estimator, BaseEstimator):
        logger.info(f"{estimator} estimator is not derived from sklearn's BaseEstimator")
    return estimator
