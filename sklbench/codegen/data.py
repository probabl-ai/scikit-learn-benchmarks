"""The data preparation code of a script: the functions declared above its
main loop and the statements of that loop, with only what the case needs.

Each branch taken here at render time is one the script doesn't have: on the
target library, on the kind of preprocessing, on the scikit-learn version.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from .literals import Code, call, expr, literal

REPEAT = Code("repeat")

# Where the generators of synthetic data are imported from.
GENERATOR_MODULES = {
    "make_blobs": "sklearn.datasets",
    "make_circles": "sklearn.datasets",
    "make_classification": "sklearn.datasets",
    "make_moons": "sklearn.datasets",
    "make_regression": "sklearn.datasets",
    "make_trees_classification_data": "sklbench_script_lib.datasets.synthetic",
    "make_trees_regression_data": "sklbench_script_lib.datasets.synthetic",
}

# Aliases of the case format for torch, whose dtypes are not named as in numpy.
_TORCH_DTYPES = {"float": "float32", "double": "float64", "int": "int64", "long": "int64"}

_CATEGORICAL = expr("make_column_selector", keywords={"dtype_include": ["category"]})
_NOT_CATEGORICAL = expr("make_column_selector", keywords={"dtype_exclude": ["category"]})
_NUMERIC = expr("make_column_selector", keywords={"dtype_include": ["number"]})


def _method(name: str, *arguments: str) -> Callable[[str], str]:
    return lambda data: f"{data} = {data}.{name}({', '.join(arguments)})"


def _function(name: str, keywords: dict) -> Callable[[str], str]:
    return lambda data: call(data, name, [data], keywords)


@dataclass
class Conversion:
    """Moves a variable to the library, device, dtype and order of a case."""

    # Each step gives its statement for the name of the variable.
    steps: list[Callable[[str], str]] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)
    modules: set[str] = field(default_factory=set)
    # Keywords of `Recorder.describe_data`, on a device without float64.
    describe_kwargs: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.steps)

    def statements(self, name: str) -> list[str]:
        return [step(name) for step in self.steps]


def conversion(
    kind: str,
    known_dtype: str | None,
    is_label: bool,
    data_library: str | None,
    order: str | None,
    dtype: str | None,
    device: str | None,
    facts: dict,
) -> Conversion:
    """`kind` is what the data is before: "ndarray", "pandas", "sparse", or
    "unknown". `known_dtype` is its dtype when the case tells it."""
    result = Conversion()
    if data_library is None and order is None and dtype is None:
        return result
    if dtype == "preserve":
        dtype = None

    if kind == "sparse":
        if data_library not in (None, "numpy") or order is not None:
            raise ValueError(
                f"Sparse data only supports a dtype, got data_library={data_library!r}, "
                f"order={order!r}"
            )
        if dtype is not None:
            result.steps.append(_method("astype", literal(dtype)))
        return result
    if kind == "unknown":
        raise ValueError("One-hot encoded data may be sparse: it cannot be converted")

    keeps_pandas = data_library == "pandas" or (data_library is None and order is None)
    if kind == "pandas" and not keeps_pandas:
        result.steps.append(_method("to_numpy"))
        kind, known_dtype = "ndarray", None
    if kind == "pandas":
        if dtype is not None:
            result.steps.append(_method("astype", literal(dtype)))
    elif order is not None or dtype is not None:
        # The labels of the generators are already contiguous integers.
        if not (is_label and known_dtype == dtype == "int"):
            function = "np.asfortranarray" if order == "F" else "np.ascontiguousarray"
            keywords = {} if dtype is None else {"dtype": dtype}
            result.steps.append(_function(function, keywords))
            result.modules.add("numpy as np")
    if dtype is not None:
        known_dtype = dtype

    if data_library in (None, "numpy"):
        pass
    elif data_library in ("pandas", "cudf"):
        module = "pd" if data_library == "pandas" else "cudf"
        result.steps.append(_function(f"{module}.{'Series' if is_label else 'DataFrame'}", {}))
        result.modules.add("pandas as pd" if data_library == "pandas" else "cudf")
    elif data_library == "dpnp":
        keywords = {"dtype": dtype, "order": order, "device": device}
        keywords = {key: value for key, value in keywords.items() if value is not None}
        result.steps.append(_function("dpnp.array", keywords))
        result.modules.add("dpnp")
    elif data_library == "cupy":
        result.steps.append(_function("cupy.array", {}))
        result.modules.add("cupy")
    elif data_library == "torch":
        keywords = {} if device is None else {"device": device}
        max_float = facts["torch_max_float"]
        torch_dtype = _TORCH_DTYPES.get(dtype, dtype)
        is_float64 = torch_dtype == "float64" or (dtype is None and known_dtype == "float64")
        if is_float64 and max_float != "float64":
            result.comments.append(f"# No float64 on {device}.")
            torch_dtype = max_float
            result.describe_kwargs = {"dtype_fallback_from": "float64"}
        elif dtype is None and known_dtype is None and max_float != "float64":
            result.comments.append(f"# No float64 on {device}.")
            result.steps.append(
                lambda data: f"dtype = torch.{max_float} if {data}.dtype == np.float64 else None"
            )
            keywords["dtype"] = Code("dtype")
            result.modules.add("numpy as np")
            # The script can't tell whether the data was float64.
            result.describe_kwargs = {"float64_unsupported": True}
        if torch_dtype is not None:
            keywords["dtype"] = Code(f"torch.{torch_dtype}")
        result.steps.append(_function("torch.asarray", keywords))
        result.modules.add("torch")
    else:
        raise ValueError(f"Unknown data format {data_library}")
    return result


def function(name: str, parameters: str, body: list[str], returns: str) -> str:
    """Source of a function with the statements of `body`, returning the
    `returns` expression."""
    lines = [*body, f"return {returns}"]
    return "\n".join([f"def {name}({parameters}):", *(f"    {line}" for line in lines)])


@dataclass
class DataCode:
    functions: list[str]
    # Statements of the timed preprocessing step, in the main loop.
    preprocess: list[str]
    imports: dict[str, list[str]]
    modules: set[str]
    describe_kwargs: dict


def _conversions(data, implementation, facts, x_kind, x_dtype, y_dtype, n_classes):
    common = (implementation.data_library, data.order)
    x = conversion(x_kind, x_dtype, False, *common, data.dtype, implementation.device, facts)
    # Classifiers get integer labels, whatever the dtype of the features.
    label_dtype = "int" if n_classes is not None else data.dtype
    y = conversion("ndarray", y_dtype, True, *common, label_dtype, implementation.device, facts)
    return x, y


def _inlined(conversions: dict[str, Conversion]) -> list[str]:
    """The statements converting each named variable in place."""
    comments = dict.fromkeys(
        comment for converted in conversions.values() for comment in converted.comments
    )
    statements = [
        statement
        for name, converted in conversions.items()
        for statement in converted.statements(name)
    ]
    return [*comments, *statements]


def _wait_for_copies(implementation) -> list[str]:
    """`cupy.array` returns before the data is on the GPU: without this, the end of
    the copy would count in the fit time."""
    if implementation.data_library == "cupy":
        return ["cupy.cuda.get_current_stream().synchronize()"]
    return []


def _describe_kwargs(n_classes, x: Conversion) -> dict:
    kwargs = {} if n_classes is None else {"n_classes": n_classes}
    return kwargs | x.describe_kwargs


def _synthetic_n_classes(data) -> int | None:
    """Number of classes of generated data, None for the other tasks."""
    if data.source in ("make_classification", "make_trees_classification_data"):
        return data.generation_kwargs.get("n_classes", 2)
    if data.source in ("make_circles", "make_moons"):
        return 2
    return None


def synthetic_data_code(data, implementation, facts) -> DataCode:
    as_frame = data.generation_kwargs.get("as_frame", False)
    n_classes = _synthetic_n_classes(data)
    x, y = _conversions(
        data,
        implementation,
        facts,
        x_kind="pandas" if as_frame else "ndarray",
        x_dtype=None if as_frame else "float64",
        y_dtype="float64" if n_classes is None else "int",
        n_classes=n_classes,
    )
    return DataCode(
        functions=[],
        preprocess=_inlined({"X_train": x, "X_test": x, "y_train": y, "y_test": y})
        + _wait_for_copies(implementation),
        imports={},
        modules=x.modules | y.modules,
        describe_kwargs=_describe_kwargs(n_classes, x),
    )


def _split_kwargs(data, dataset: dict) -> dict:
    kwargs = dict(dataset.get("default_split") or {})
    if "random_state" not in data.split_kwargs:
        kwargs["random_state"] = REPEAT
    kwargs |= data.split_kwargs
    if kwargs.get("shuffle") is False:
        kwargs.pop("random_state", None)
    if kwargs.get("stratify") == "y":
        kwargs["stratify"] = Code("y")
    return kwargs


def _options(kind: str, given: dict, defaults: dict) -> dict:
    unknown = set(given) - set(defaults)
    if unknown:
        raise TypeError(f"Unknown {kind} preprocessing options: {sorted(unknown)}")
    return defaults | given


def _trees_encoder(options: dict, task: str, imports: dict, modules: set) -> tuple[list[str], str]:
    options = _options(
        "trees",
        options,
        {
            "encoding": "ordinal",
            "remove_nans": False,
            "numeric_impute_strategy": "mean",
            # For a search that tunes the encoding.
            "tunable_encoding": False,
        },
    )
    remove_nans = options["remove_nans"]
    if options["tunable_encoding"]:
        imports.setdefault("sklbench_script_lib.encoders", []).append("CategoricalEncoder")
        keywords = {"encoding": options["encoding"]}
        if remove_nans:
            keywords["unknown_value"] = -2
        if task == "regression":
            # "auto" would take an integer regression target (a price, a year) for classes.
            keywords["target_type"] = "continuous"
        lines = [call("categories_encoder", "CategoricalEncoder", [], keywords)]
    elif options["encoding"] == "ordinal":
        imports.setdefault("sklearn.preprocessing", []).extend(["OrdinalEncoder"])
        if not remove_nans:
            modules.add("numpy as np")
        keywords = {
            "handle_unknown": "use_encoded_value",
            # A category not seen in the train set.
            "unknown_value": -2 if remove_nans else Code("np.nan"),
            "encoded_missing_value": -1,
            "min_frequency": 5,
        }
        lines = [call("categories_encoder", "OrdinalEncoder", [], keywords)]
    elif options["encoding"] == "one-hot":
        imports.setdefault("sklearn.preprocessing", []).extend(["OneHotEncoder"])
        keywords = {"handle_unknown": "infrequent_if_exist", "max_categories": 10, "min_frequency": 5}
        lines = [call("categories_encoder", "OneHotEncoder", [], keywords)]
    else:
        raise KeyError(options["encoding"])
    numeric = "passthrough"
    if remove_nans:
        imports.setdefault("sklearn.impute", []).extend(["SimpleImputer"])
        numeric = expr("SimpleImputer", keywords={"strategy": options["numeric_impute_strategy"]})
    transformers = [
        ("encoder", Code("categories_encoder"), _CATEGORICAL),
        ("numeric", numeric, _NOT_CATEGORICAL),
    ]
    lines.append(call("encoder", "ColumnTransformer", [literal(transformers)], {}))
    # Only the ordinal encoder always gives a dense array.
    is_dense = options["tunable_encoding"] or options["encoding"] == "ordinal"
    return lines, is_dense


def _linear_encoder(options: dict, task: str, facts: dict, imports: dict):
    options = _options(
        "linear",
        options,
        {"nystroem": None, "passthrough_columns": (), "spline_kwargs": None},
    )
    imports.setdefault("sklearn.pipeline", []).extend(["FeatureUnion"])
    imports.setdefault("sklearn.preprocessing", []).extend(["OneHotEncoder", "SplineTransformer", "TargetEncoder"])
    one_hot_keywords = {
        "sparse_output": False,
        "handle_unknown": "infrequent_if_exist",
        "max_categories": 10,
        "min_frequency": 5,
    }
    # "auto" would take an integer regression target (a price, a year) for classes.
    target_keywords = {"target_type": "continuous"} if task == "regression" else {}
    if tuple(facts["sklearn_version"]) >= (1, 9):
        imports.setdefault("sklearn.model_selection", []).append("KFold")
        folds = expr("KFold", keywords={"n_splits": 5, "shuffle": True, "random_state": 0})
        target_keywords |= {"cv": folds}
    else:
        target_keywords |= {"cv": 5, "shuffle": True, "random_state": 0}
    spline_keywords = {"n_knots": 10, "degree": 2, "handle_missing": "zeros"} | (
        options["spline_kwargs"] or {}
    )
    lines = [
        call("one_hot_encoder", "OneHotEncoder", [], one_hot_keywords),
        call("target_encoder", "TargetEncoder", [], target_keywords),
        call("splines", "SplineTransformer", [], spline_keywords),
    ]
    categories_encoders = [("onehot", Code("one_hot_encoder")), ("target", Code("target_encoder"))]
    transformers = [
        ("categorical", expr("FeatureUnion", [literal(categories_encoders)]), _CATEGORICAL),
        ("numeric", Code("splines"), _NUMERIC),
    ]
    passthrough = list(options["passthrough_columns"])
    if passthrough:
        lines += [
            f"passthrough = {literal(passthrough)}",
            "",
            "def splined(X):",
            f"    return [column for column in {_NUMERIC}(X) if column not in passthrough]",
            "",
        ]
        transformers[1] = ("numeric", Code("splines"), Code("splined"))
        transformers.append(("passthrough", "passthrough", Code("passthrough")))
    lines.append(call("encoder", "ColumnTransformer", [literal(transformers)], {}))

    nystroem = options["nystroem"]
    if nystroem is not None:
        imports.setdefault("sklearn.kernel_approximation", []).extend(["Nystroem"])
        nystroem = {"kernel": "poly", "degree": 2, "n_components": 300, "random_state": 721} | nystroem
        nystroem = call("nystroem", "Nystroem", [], nystroem)
    return lines, nystroem


def _hgb_encoder(imports: dict, modules: set) -> list[str]:
    imports.setdefault("sklearn.compose", []).append("ColumnTransformer")
    imports.setdefault("sklearn.pipeline", []).append("make_pipeline")
    imports.setdefault("sklearn.preprocessing", []).extend(["FunctionTransformer", "OrdinalEncoder"])
    modules.update(["numpy as np", "pandas as pd"])
    ordinal = {
        "handle_unknown": "use_encoded_value",
        "unknown_value": Code("np.nan"),
        "encoded_missing_value": -1,
        "min_frequency": 5,
        "max_categories": 252,
    }
    transformers = [("categorical", Code("ordinal_encoder"), Code("categorical_columns"))]
    capper = {"remainder": "passthrough", "verbose_feature_names_out": False}
    dtype = Code('dict.fromkeys(categorical_columns, "category")')
    return [
        "# HistGradientBoosting takes at most 255 categories per feature: the rare",
        "# ones are grouped, and the columns stay categorical.",
        'categorical_columns = list(X.select_dtypes("category").columns)',
        call("ordinal_encoder", "OrdinalEncoder", [], ordinal),
        call("capper", "ColumnTransformer", [literal(transformers)], capper),
        'capper.set_output(transform="pandas")',
        call(
            "as_categories",
            "FunctionTransformer",
            ["pd.DataFrame.astype"],
            {"kw_args": {"dtype": dtype}},
        ),
        "encoder = make_pipeline(capper, as_categories)",
    ]


@dataclass
class Encoder:
    """Statements building `encoder`, the transformer of a preprocessing kind
    (none without a kind)."""

    lines: list[str]
    # The statement building `nystroem`, which runs after `encoder`.
    nystroem: str | None = None
    uses_y: bool = False
    # Whether the statements read the columns of `X`.
    uses_x: bool = False
    # What the encoded features are, for `conversion`.
    x_kind: str = "pandas"
    x_dtype: str | None = None


def encoder_code(data, task: str, facts: dict, imports: dict, modules: set) -> Encoder:
    dataset = facts["dataset"]
    kind = data.preprocessing_kind
    options = (dataset.get("preprocessing_defaults") or {}).get(kind, {}) | data.preprocessing_kwargs
    if kind in ("trees", "linear"):
        imports.setdefault("sklearn.compose", []).extend(["ColumnTransformer", "make_column_selector"])
    if kind == "trees":
        lines, is_dense = _trees_encoder(options, task, imports, modules)
        return Encoder(lines, x_kind="ndarray" if is_dense else "unknown")
    if kind == "linear":
        lines, nystroem = _linear_encoder(options, task, facts, imports)
        return Encoder(lines, nystroem, uses_y=True, x_kind="ndarray", x_dtype="float64")
    if kind == "standard":
        _options("standard", options, {})
        imports.setdefault("sklearn.preprocessing", []).append("StandardScaler")
        return Encoder([call("encoder", "StandardScaler", [], {})], x_kind="ndarray", x_dtype="float64")
    if kind == "hgb":
        _options("hgb", options, {})
        if not dataset.get("categorical"):
            return Encoder([])
        return Encoder(_hgb_encoder(imports, modules), uses_x=True)
    if kind == "hgb_target":
        _options(kind, options, {})
        if not dataset.get("categorical"):
            return Encoder([])
        imports["sklbench_script_lib.encoders"] = ["CappedCategoriesWithTargetEncoding"]
        # "auto" would take an integer regression target (a price, a year) for classes.
        keywords = {"target_type": "continuous"} if task == "regression" else {}
        line = call("encoder", "CappedCategoriesWithTargetEncoding", [], {"max_categories": 20} | keywords)
        return Encoder([line], uses_y=True)
    if kind == "catboost":
        _options(kind, options, {})
        if not dataset.get("categorical"):
            return Encoder([])
        imports["sklbench_script_lib.encoders"] = ["CategoryCapper"]
        comment = "# Keeps every category: CatBoost encodes them itself."
        return Encoder([comment, call("encoder", "CategoryCapper", [], {})])
    if kind is not None:
        raise KeyError(kind)
    return Encoder([], x_kind="sparse" if dataset.get("sparse") else "pandas")


def real_data_code(data, implementation, task: str, facts: dict) -> DataCode:
    dataset = facts["dataset"]
    n_classes = dataset.get("n_classes")
    imports = {"sklearn.model_selection": ["train_test_split"]}
    modules = set()
    encoder = encoder_code(data, task, facts, imports, modules)

    x, y = _conversions(data, implementation, facts, encoder.x_kind, encoder.x_dtype, None, n_classes)
    split_kwargs = _split_kwargs(data, dataset)
    seeded = split_kwargs.get("random_state") is REPEAT
    if seeded:
        split_kwargs["random_state"] = Code("random_state")
    split = call("", "train_test_split", ["X", "y"], split_kwargs)
    subsets = "X_train, X_test, y_train, y_test"

    # What follows the split.
    body = list(encoder.lines)
    if encoder.lines:
        target = ", y_train" if encoder.uses_y else ""
        body += [
            f"X_train = encoder.fit_transform(X_train{target})",
            "X_test = encoder.transform(X_test)",
        ]
    convert_x = _inlined({"X_train": x, "X_test": x})
    nystroem = []
    if encoder.nystroem is not None:
        nystroem = [
            encoder.nystroem,
            "X_train = nystroem.fit_transform(X_train)",
            "X_test = nystroem.transform(X_test)",
        ]
    if nystroem and x and tuple(facts["sklearn_version"]) >= (1, 9):
        # Nystroem then runs on the device of the data.
        body += convert_x + nystroem
        if data.order is not None and implementation.data_library in (None, "numpy"):
            # Nystroem returns a new array, in C order.
            restore = "np.asfortranarray" if data.order == "F" else "np.ascontiguousarray"
            body += [f"X_train = {restore}(X_train)", f"X_test = {restore}(X_test)"]
            modules.add("numpy as np")
    else:
        body += nystroem + convert_x
    body += _inlined({"y_train": y, "y_test": y}) + _wait_for_copies(implementation)
    if body:
        body, returns = [f"{subsets} = {split}", *body], subsets
    else:
        returns = split
    parameters = "X, y, random_state" if seeded else "X, y"
    arguments = "X, y, random_state=repeat" if seeded else "X, y"
    return DataCode(
        functions=[function("preprocess", parameters, body, returns)],
        preprocess=[f"{subsets} = preprocess({arguments})"],
        imports=imports,
        modules=modules | x.modules | y.modules,
        describe_kwargs=_describe_kwargs(n_classes, x),
    )
