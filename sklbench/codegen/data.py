"""The data preparation code of a script: the functions declared above its
main loop, with only what the case needs.

Each branch taken here at render time is one the script doesn't have: on the
target library, on the kind of preprocessing, on the scikit-learn version.
"""

from dataclasses import dataclass, field

from .literals import Code, call, expr, literal

REPEAT = Code("repeat")

# Aliases of the case format for torch, whose dtypes are not named as in numpy.
_TORCH_DTYPES = {"float": "float32", "double": "float64", "int": "int64", "long": "int64"}

_CATEGORICAL = expr("make_column_selector", keywords={"dtype_include": ["category"]})
_NOT_CATEGORICAL = expr("make_column_selector", keywords={"dtype_exclude": ["category"]})
_NUMERIC = expr("make_column_selector", keywords={"dtype_include": ["number"]})


@dataclass
class Conversion:
    """Statements moving `data` to the library, device, dtype and order of a case."""

    lines: list[str] = field(default_factory=list)
    modules: set[str] = field(default_factory=set)
    # Whether float64 data ends up in float32, on a device without float64:
    # True, False, or None when it depends on the dtype of the data.
    float64_fallback: bool | None = False

    def __bool__(self) -> bool:
        return bool(self.lines)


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
            result.lines.append(f"data = data.astype({literal(dtype)})")
        return result
    if kind == "unknown":
        raise ValueError("One-hot encoded data may be sparse: it cannot be converted")

    keeps_pandas = data_library == "pandas" or (data_library is None and order is None)
    if kind == "pandas" and not keeps_pandas:
        result.lines.append("data = data.to_numpy()")
        kind, known_dtype = "ndarray", None
    if kind == "pandas":
        if dtype is not None:
            result.lines.append(f"data = data.astype({literal(dtype)})")
    elif order is not None or dtype is not None:
        if order not in (None, "C", "F"):
            raise ValueError(f"Unknown data order {order}")
        # The labels of the generators are already contiguous integers.
        if not (is_label and known_dtype == dtype == "int"):
            function = "np.asfortranarray" if order == "F" else "np.ascontiguousarray"
            keywords = {} if dtype is None else {"dtype": dtype}
            result.lines.append(call("data", function, ["data"], keywords))
            result.modules.add("numpy as np")
    if dtype is not None:
        known_dtype = dtype

    if data_library in (None, "numpy"):
        pass
    elif data_library in ("pandas", "cudf"):
        module = "pd" if data_library == "pandas" else "cudf"
        result.lines.append(f"data = {module}.{'Series' if is_label else 'DataFrame'}(data)")
        result.modules.add("pandas as pd" if data_library == "pandas" else "cudf")
    elif data_library == "dpnp":
        keywords = {"dtype": dtype, "order": order, "device": device}
        keywords = {key: value for key, value in keywords.items() if value is not None}
        result.lines.append(call("data", "dpnp.array", ["data"], keywords))
        result.modules.add("dpnp")
    elif data_library == "cupy":
        result.lines.append("data = cupy.array(data)")
        result.modules.add("cupy")
    elif data_library == "torch":
        keywords = {} if device is None else {"device": device}
        max_float = facts["torch_max_float"]
        torch_dtype = _TORCH_DTYPES.get(dtype, dtype)
        is_float64 = torch_dtype == "float64" or (dtype is None and known_dtype == "float64")
        if is_float64 and max_float != "float64":
            result.lines.append(f"# No float64 on {device}.")
            torch_dtype = max_float
            result.float64_fallback = True
        elif dtype is None and known_dtype is None and max_float != "float64":
            result.lines.append(f"# No float64 on {device}.")
            result.lines.append(
                f"dtype = torch.{max_float} if data.dtype == np.float64 else None"
            )
            keywords["dtype"] = Code("dtype")
            result.modules.add("numpy as np")
            result.float64_fallback = None
        if torch_dtype is not None:
            keywords["dtype"] = Code(f"torch.{torch_dtype}")
        result.lines.append(call("data", "torch.asarray", ["data"], keywords))
        result.modules.add("torch")
    else:
        raise ValueError(f"Unknown data format {data_library}")
    return result


def function(name: str, parameters: str, lines: list[str]) -> str:
    """Source of a function, returning what its last assignment assigns."""
    *body, last = lines
    target, _, value = last.partition(" = ")
    body.append(f"return {value}" if value and target.isidentifier() else last)
    return "\n".join([f"def {name}({parameters}):", *(f"    {line}" for line in body)])


@dataclass
class DataCode:
    functions: list[str]
    # Statements of the timed preprocessing step, in the main loop.
    preprocess: list[str]
    imports: dict[str, list[str]]
    modules: set[str]
    describe_kwargs: dict


def _conversions(data, implementation, facts, x_kind, x_dtype, y_dtype, n_classes):
    if any(getattr(data, subset) for subset in ("x_train", "x_test", "y_train", "y_test")):
        raise ValueError("Per-subset data options are not supported by the generated scripts")
    common = (implementation.data_library, data.order)
    x = conversion(x_kind, x_dtype, False, *common, data.dtype, implementation.device, facts)
    # Classifiers get integer labels, whatever the dtype of the features.
    label_dtype = "int" if n_classes is not None else data.dtype
    y = conversion("ndarray", y_dtype, True, *common, label_dtype, implementation.device, facts)
    return x, y


def _conversion_functions(x: Conversion, y: Conversion) -> tuple[list[str], str, str]:
    """The functions to declare, and the names to call for the features and
    for the target (empty for no conversion)."""
    if x and x.lines == y.lines:
        return [function("convert", "data", x.lines)], "convert", "convert"
    functions, names = [], []
    for name, converted in (("convert_features", x), ("convert_target", y)):
        names.append(name if converted else "")
        if converted:
            functions.append(function(name, "data", converted.lines))
    return functions, *names


def _describe_kwargs(data, implementation, n_classes, x: Conversion) -> dict:
    kwargs = {
        "format": implementation.data_library,
        "order": data.order,
        "dtype": data.dtype,
        "n_classes": n_classes,
    }
    if x.float64_fallback:
        kwargs["dtype_fallback_from"] = "float64"
    elif x.float64_fallback is None:
        kwargs["float64_unsupported"] = True
    return {key: value for key, value in kwargs.items() if value is not None}


def _applied(name: str, value: str) -> str:
    return f"{name}({value})" if name else value


def synthetic_data_code(data, implementation, facts) -> DataCode:
    as_frame = data.generation_kwargs.get("as_frame", False)
    n_classes = data.synthetic_n_classes()
    x, y = _conversions(
        data,
        implementation,
        facts,
        x_kind="pandas" if as_frame else "ndarray",
        x_dtype=None if as_frame else "float64",
        y_dtype="float64" if n_classes is None else "int",
        n_classes=n_classes,
    )
    functions, convert_x, convert_y = _conversion_functions(x, y)
    preprocess = []
    if convert_x:
        preprocess.append(f"X_train, X_test = {convert_x}(X_train), {convert_x}(X_test)")
    if convert_y:
        preprocess.append(f"y_train, y_test = {convert_y}(y_train), {convert_y}(y_test)")
    return DataCode(
        functions=functions,
        preprocess=preprocess,
        imports={},
        modules=x.modules | y.modules,
        describe_kwargs=_describe_kwargs(data, implementation, n_classes, x),
    )


def _split_kwargs(data, dataset: dict) -> dict:
    kwargs = dict(dataset.get("default_split") or {})
    if "random_state" not in data.split_kwargs:
        kwargs["random_state"] = REPEAT
    kwargs |= data.split_kwargs
    if "ignore" in kwargs:
        raise ValueError('The "ignore" split is not supported by the generated scripts')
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


def _trees_encoder(options: dict, imports: dict, modules: set) -> tuple[list[str], str]:
    options = _options(
        "trees",
        options,
        {"encoding": "ordinal", "remove_nans": False, "numeric_impute_strategy": "mean"},
    )
    remove_nans = options["remove_nans"]
    if options["encoding"] == "ordinal":
        imports["sklearn.preprocessing"] = ["OrdinalEncoder"]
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
        imports["sklearn.preprocessing"] = ["OneHotEncoder"]
        keywords = {"handle_unknown": "infrequent_if_exist", "max_categories": 10, "min_frequency": 5}
        lines = [call("categories_encoder", "OneHotEncoder", [], keywords)]
    else:
        raise KeyError(options["encoding"])
    numeric = "passthrough"
    if remove_nans:
        imports["sklearn.impute"] = ["SimpleImputer"]
        numeric = expr("SimpleImputer", keywords={"strategy": options["numeric_impute_strategy"]})
    transformers = [
        ("encoder", Code("categories_encoder"), _CATEGORICAL),
        ("numeric", numeric, _NOT_CATEGORICAL),
    ]
    lines.append(call("encoder", "ColumnTransformer", [literal(transformers)], {}))
    return lines, options["encoding"]


def _linear_encoder(options: dict, task: str, facts: dict, imports: dict):
    options = _options(
        "linear",
        options,
        {"nystroem": None, "passthrough_columns": (), "spline_kwargs": None},
    )
    imports["sklearn.pipeline"] = ["FeatureUnion"]
    imports["sklearn.preprocessing"] = ["OneHotEncoder", "SplineTransformer", "TargetEncoder"]
    one_hot_keywords = {
        "sparse_output": False,
        "handle_unknown": "infrequent_if_exist",
        "max_categories": 10,
        "min_frequency": 5,
    }
    # "auto" would take an integer regression target (a price, a year) for classes.
    target_keywords = {"target_type": "continuous"} if task == "regression" else {}
    if tuple(facts["sklearn_version"]) >= (1, 9):
        imports["sklearn.model_selection"].append("KFold")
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
        imports["sklearn.kernel_approximation"] = ["Nystroem"]
        nystroem = {"kernel": "poly", "degree": 2, "n_components": 300, "random_state": 721} | nystroem
        lines.append(call("nystroem", "Nystroem", [], nystroem))
    return lines, nystroem is not None


def real_data_code(data, implementation, task: str, facts: dict) -> DataCode:
    dataset = facts["dataset"]
    kind = data.preprocessing_kind
    n_classes = dataset.get("n_classes")
    options = (dataset.get("preprocessing_defaults") or {}).get(kind, {}) | data.preprocessing_kwargs
    imports = {"sklearn.model_selection": ["train_test_split"]}
    modules = set()

    # What the features go through, fitted on the train set: names of
    # transformers and of functions.
    transformers, encoder_lines, uses_y = [], [], False
    x_kind, x_dtype = ("sparse" if dataset.get("sparse") else "pandas"), None
    nystroem = False
    if kind == "trees":
        encoder_lines, encoding = _trees_encoder(options, imports, modules)
        transformers.append("encoder")
        x_kind = "ndarray" if encoding == "ordinal" else "unknown"
    elif kind == "linear":
        encoder_lines, nystroem = _linear_encoder(options, task, facts, imports)
        transformers.append("encoder")
        uses_y = True
        x_kind, x_dtype = "ndarray", "float64"
    elif kind == "hgb":
        _options("hgb", options, {})
        imports["sklbench.runners.datasets.preprocessing"] = ["HGBCategoricalCapper"]
        encoder_lines = ["encoder = HGBCategoricalCapper()"]
        transformers.append("encoder")
    elif kind is not None:
        raise KeyError(kind)
    if kind in ("trees", "linear"):
        imports["sklearn.compose"] = ["ColumnTransformer", "make_column_selector"]

    x, y = _conversions(data, implementation, facts, x_kind, x_dtype, None, n_classes)
    functions, convert_x, convert_y = _conversion_functions(x, y)
    steps = [(name, True) for name in transformers]
    if nystroem and convert_x and tuple(facts["sklearn_version"]) >= (1, 9):
        # Nystroem then runs on the device of the data. It returns a new
        # array, in C order.
        steps += [(convert_x, False), ("nystroem", True)]
        if data.order is not None and implementation.data_library in (None, "numpy"):
            restore = "np.asfortranarray" if data.order == "F" else "np.ascontiguousarray"
            steps.append((restore, False))
            modules.add("numpy as np")
    else:
        if nystroem:
            steps.append(("nystroem", True))
        if convert_x:
            steps.append((convert_x, False))

    split_kwargs = _split_kwargs(data, dataset)
    seeded = split_kwargs.get("random_state") is REPEAT
    if seeded:
        split_kwargs["random_state"] = Code("random_state")
    split = call("X_train, X_test, y_train, y_test", "train_test_split", ["X", "y"], split_kwargs)
    lines = [split, *encoder_lines]
    train, test = "X_train", "X_test"
    for position, (name, is_transformer) in enumerate(steps):
        if is_transformer:
            target = ", y_train" if uses_y and position == 0 else ""
            train, test = f"{name}.fit_transform({train}{target})", f"{name}.transform({test})"
        else:
            train, test = f"{name}({train})", f"{name}({test})"
    if steps:
        lines += [f"X_train = {train}", f"X_test = {test}"]
    if convert_y:
        lines.append(f"y_train, y_test = {convert_y}(y_train), {convert_y}(y_test)")
    lines.append("return X_train, X_test, y_train, y_test")
    if len(lines) == 2:
        lines = [lines[0].replace("X_train, X_test, y_train, y_test = ", "return ")]
    parameters = "X, y, random_state" if seeded else "X, y"
    functions.append(function("preprocess", parameters, lines))

    arguments = "X, y, random_state=repeat" if seeded else "X, y"
    return DataCode(
        functions=functions,
        preprocess=[f"X_train, X_test, y_train, y_test = preprocess({arguments})"],
        imports=imports,
        modules=modules | x.modules | y.modules,
        describe_kwargs=_describe_kwargs(data, implementation, n_classes, x),
    )
