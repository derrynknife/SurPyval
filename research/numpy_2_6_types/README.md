# What mypy says of the package with NumPy 2.6.0's types

**Don't mend from the list below: most of it, and perhaps all, comes from the
setting it was made with, and not from NumPy.** Without the setting, the 761
modules that import one another went through with no error (commit 29b6e58ac,
one process, about 33 minutes with the small modules before them).

Without the setting no run has ended (mypy 2.4.1, NumPy 2.6.0, SciPy 1.18.1,
Python 3.13):

- With the tests: it stood still after those modules, stopped after 50 minutes.
- Without the tests (commit 07fc61873, four workers): stopped by the system after
  86 minutes, as one worker had taken 10 GB. Until then 2 errors, both harmless:
  `multivariate/parametric/copula/_proof_nd.py` 403 and 411, a `float` given to a
  name that is a `float64`.

So at least one expression in the package itself still never ends. It is not
known which. Checked one by one, against the package with its function bodies
left out, none of 125 modules outside the ring did (multivariate, multistate, ml,
metrics, test_planning, pymc, torch, forecasting), nor any file of
`surpyval/tests`. The slowest there: `forecasting.py` 160 s (lines 2235, 1265,
2433) and `elliptical_nd.py` 113 s (lines 629, 1250).

With NumPy 2.5.5 the package and its tests are clean, in 4 to 6.5 minutes.

The list: with the setting, on commit 8b643c29c, 619 errors at 111 places in 37
files, in 88 minutes. The setting also hides errors: of eight wrong types
planted, mypy found 3 with it and 6 without.

## The setting it was run with

In `pyproject.toml`, beside what is there, and not in the package's own:

```toml
[tool.mypy]
num_workers = 4

[[tool.mypy.overrides]]
module = 'numpy._core.umath'
follow_imports = 'skip'
follow_imports_for_stubs = true
```

The second reads NumPy's overloads of its ufuncs as untyped, which is about what
2.5's types gave. Where the result of a
ufunc is untyped, a parameter that gets it falls back to its own wide type: this
makes most of the errors below.

## Why it takes so long

NumPy 2.6 writes out each function and operator in many overloads, and mypy
tries them again at each level of a nested call. Four workers don't help much,
as most modules import one another and are checked in one piece. With the
setting, 419 modules checked one by one took 1,700 s: 33 lines over 5 s each
took 495 s of it, 244 lines over 1 s took 874 s. What helped a line: a name with
a type for the inner result (`parts: npt.NDArray = a[:n] * b[:n]`), or
`npt.NDArray` on an array built in an `if`. Reading `numpy._core.multiarray` as
untyped too is quick for each module, and gives thousands of false errors.

## Places

One message for each place (the first), with how many of each kind stand there.
"ArrayLike" is short for its long union.
`uniform_search.py:543` is mended since.

## 1. A parameter that is "array-like" and gets its array under the same name

73 places. The name keeps the parameter's type after the conversion. A new name
for the array mends it.

### `surpyval/bayes/cox.py`

- **740** (operator): Unsupported operand type for unary - ("ArrayLike")
- **741** (operator x14): Unsupported operand types for > ("int" and "Buffer")

### `surpyval/recurrent/regression/proportional_intensity.py`

- **387** (operator x3): No overload variant of "__rmatmul__" of "ndarray" matches argument type "Buffer"
- **406** (operator x3): No overload variant of "__rmatmul__" of "ndarray" matches argument type "Buffer"

### `surpyval/recurrent/regression/tvc.py`

- **220** (index x5, operator x17): Value of type "ArrayLike" is not indexable
- **328** (index x8, operator x34): Value of type "ArrayLike" is not indexable
- **329** (index x8, operator x34): Value of type "ArrayLike" is not indexable
- **332** (index, str-bytes-safe): Value of type "ArrayLike" is not indexable
- **336** (index x6): Value of type "ArrayLike" is not indexable
- **344** (return-value): Incompatible return value type (got "tuple[Any, Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | int | str | complex | bytes | _NestedSequence[complex | bytes | str], Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | int | str | complex | bytes | _NestedSequence[complex | bytes | str], Any, Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | int | str | complex | bytes | _NestedSequence[complex | bytes | str], Any]", expected "tuple[ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]]]")
- **346** (index x6): Value of type "ArrayLike" is not indexable
- **347** (index x3): Value of type "ArrayLike" is not indexable

### `surpyval/univariate/competing_risks/regression/competing_risks_proportional_hazard.py`

- **734** (call-overload): No overload variant of "searchsorted" matches argument types "ArrayLike", "ndarray[Any, Any]", "str"

### `surpyval/univariate/parametric/fitters/_one_curve.py`

- **240** (arg-type): Argument 1 to "len" has incompatible type "ArrayLike"; expected "Sized"
- **243** (arg-type): Argument 1 to "len" has incompatible type "ArrayLike"; expected "Sized"
- **246** (index x4, call-overload, arg-type): Value of type "ArrayLike" is not indexable
- **248** (index x4, call-overload, arg-type): Value of type "ArrayLike" is not indexable
- **249** (index x4, call-overload, arg-type): Value of type "ArrayLike" is not indexable

### `surpyval/univariate/regression/frailty/families.py`

- **179** (arg-type): Argument 1 has incompatible type "ArrayLike"; expected "_NestedSequence[list[bool]] | list[bool]"
- **184** (operator x6): Unsupported operand types for * ("float" and "Buffer")
- **185** (arg-type): Argument 1 to "lognormal_mode" has incompatible type "ArrayLike"; expected "ndarray[tuple[Any, ...], dtype[Any]]"
- **214** (index x4, call-overload): Value of type "ArrayLike" is not indexable
- **215** (operator x6): Unsupported operand types for * ("float" and "Buffer")

### `surpyval/univariate/regression/proportional_hazards/diagnostics.py`

- **957** (operator x6): Unsupported operand types for ** ("Buffer" and "int")
- **959** (union-attr x7): Item "Buffer" of "ArrayLike" has no attribute "shape"

### `surpyval/univariate/regression/proportional_hazards/tvc.py`

- **135** (index x3): Value of type "ArrayLike" is not indexable
- **136** (index x3): Value of type "ArrayLike" is not indexable
- **137** (index x3): Value of type "ArrayLike" is not indexable
- **142** (index x3, arg-type): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | bytes | str | complex | _NestedSequence[complex | bytes | str]" is not indexable
- **147** (index x5, operator x17): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | bytes | str | complex | _NestedSequence[complex | bytes | str]" is not indexable
- **158** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | bytes | str | complex | _NestedSequence[complex | bytes | str]" is not indexable
- **166** (union-attr x7): Item "Buffer" of "ArrayLike" has no attribute "astype"
- **168** (return-value): Incompatible return value type (got "tuple[ArrayLike, ArrayLike, ArrayLike | Any, ArrayLike, ArrayLike, Any]", expected "tuple[ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]], ndarray[tuple[Any, ...], dtype[Any]]]")
- **274** (index x3): Value of type "ArrayLike" is not indexable
- **275** (index x3): Value of type "ArrayLike" is not indexable
- **276** (index x3): Value of type "ArrayLike" is not indexable
- **277** (index x3): Value of type "ArrayLike | Any" is not indexable
- **283** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | bytes | str | complex | _NestedSequence[complex | bytes | str]" is not indexable
- **289** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | str | complex | bytes | _NestedSequence[complex | bytes | str]" is not indexable
- **295** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | bytes | str | complex | _NestedSequence[complex | bytes | str]" is not indexable
- **296** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | bytes | str | complex | _NestedSequence[complex | bytes | str]" is not indexable
- **299** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | bytes | str | complex | _NestedSequence[complex | bytes | str]" is not indexable

### `surpyval/utils/saddle_point.py`

- **118** (operator x18): Unsupported left operand type for - ("Buffer")
- **119** (operator x27): Unsupported operand types for / ("complex" and "bytes")
- **136** (operator x18): Unsupported left operand type for / ("Buffer")
- **138** (operator): Unsupported operand types for < ("int" and "complex")
- **139** (operator): Unsupported operand types for < ("int" and "complex")
- **142** (operator x14): Unsupported operand types for * ("Buffer" and "tuple[ndarray[tuple[int], dtype[int64]], ...]")
- **153** (operator x7): Unsupported operand types for < ("int" and "Buffer")
- **157** (operator): Unsupported operand type for unary - ("ArrayLike")
- **179** (operator x25): Unsupported left operand type for + ("Buffer")
- **180** (operator x7): Unsupported operand types for < ("int" and "Buffer")
- **200** (operator x28): Unsupported left operand type for <= ("Buffer")
- **201** (operator x28): Unsupported left operand type for <= ("Buffer")
- **256** (union-attr x7): Item "Buffer" of "ArrayLike" has no attribute "shape"
- **257** (union-attr x7): Item "Buffer" of "ArrayLike" has no attribute "ravel"
- **258** (union-attr x7): Item "Buffer" of "ArrayLike" has no attribute "ravel"
- **259** (union-attr x7): Item "Buffer" of "ArrayLike" has no attribute "shape"
- **260** (union-attr x7): Item "Buffer" of "ArrayLike" has no attribute "shape"
- **261** (operator x7): Unsupported operand types for >= ("int" and "Buffer")
- **262** (arg-type): Argument 1 to "isposinf" has incompatible type "ArrayLike"; expected "Sequence[float | floating[Any] | integer[Any] | numpy.bool[builtins.bool]]"
- **267** (index): Value of type "ArrayLike" is not indexable
- **271** (operator x20): Unsupported left operand type for - ("_SupportsArray[dtype[Any]]")
- **276** (type-var, union-attr x6): Value of type variable "ScalarT" of "empty" cannot be "bool"
- **280** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | str | complex | bytes | _NestedSequence[complex | bytes | str]" is not indexable
- **284** (operator x22): Unsupported left operand type for < ("_SupportsArray[dtype[Any]]")
- **286** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | str | complex | bytes | _NestedSequence[complex | bytes | str]" is not indexable
- **290** (operator x5): Unsupported operand types for + ("_SupportsArray[dtype[Any]]" and "int")
- **296** (operator x22): Unsupported left operand type for > ("_SupportsArray[dtype[Any]]")
- **298** (index): Value of type "Any | _SupportsArray[dtype[Any]] | _NestedSequence[_SupportsArray[dtype[Any]]] | str | complex | bytes | _NestedSequence[complex | bytes | str]" is not indexable
- **300** (operator x15): Unsupported operand types for + ("_SupportsArray[dtype[Any]]" and "float")
- **303** (union-attr x2): Item "float" of "Any | float | complex" has no attribute "copy"
- **305** (operator x5): Unsupported operand types for - ("int" and "_SupportsArray[dtype[Any]]")

## 2. Others

38 places.

### `surpyval/bayes/model.py`

- **1604** (return-value): Incompatible return value type (got "float64 | ndarray[tuple[Any, ...], dtype[float64]]", expected "ndarray[tuple[Any, ...], dtype[Any]]")

### `surpyval/bayes/regression.py`

- **2774** (return-value): Incompatible return value type (got "ndarray[tuple[int], dtype[float64]] | float64", expected "ndarray[tuple[Any, ...], dtype[Any]]")

### `surpyval/recurrent/_baseline_slopes.py`

- **44** (operator): No overload variant of "__matmul__" of "ndarray" matches argument type "float"

### `surpyval/recurrent/joint_frailty.py`

- **1256** (assignment): Incompatible types in assignment (expression has type "ndarray[tuple[int, int, int], dtype[float64]]", variable has type "ndarray[tuple[int, int], dtype[float64]]")

### `surpyval/recurrent/renewal/ari.py`

- **866** (operator x2): No overload variant of "__truediv__" of "ndarray" matches argument type "SupportsDunderLT[Any]"

### `surpyval/univariate/_profile_proof.py`

- **882** (assignment): Incompatible types in assignment (expression has type "int64", variable has type "int")

### `surpyval/univariate/_service_proof.py`

- **858** (assignment): Incompatible types in assignment (expression has type "float", variable has type "float64")

### `surpyval/univariate/competing_risks/_assembly.py`

- **548** (assignment): Incompatible types in assignment (expression has type "float", variable has type "float64")

### `surpyval/univariate/competing_risks/regression/repeated_events.py`

- **122** (assignment): Incompatible types in assignment (expression has type "ndarray[tuple[int], dtype[numpy.bool[builtins.bool]]]", variable has type "ndarray[tuple[int], dtype[float64]]")
- **129** (misc): Invalid self argument "ndarray[tuple[int], dtype[float64]]" to attribute function "__invert__" with type "Callable[[ArrayT], ArrayT]"

### `surpyval/univariate/joint/_newton.py`

- **633** (list-item): List item 1 has incompatible type "list[int64]"; expected "int"

### `surpyval/univariate/parametric/_bound_check.py`

- **835** (operator): Cannot call function of unknown type

### `surpyval/univariate/parametric/fitters/_least_squares_starts.py`

- **204** (assignment): Incompatible types in assignment (expression has type "ndarray[tuple[int], dtype[float64]]", variable has type "ndarray[tuple[int, int], dtype[float64]]")

### `surpyval/univariate/parametric/fitters/_truncated_maximum.py`

- **1942** (assignment): Incompatible types in assignment (expression has type "tuple[float, float]", variable has type "tuple[float64, float64]")

### `surpyval/univariate/parametric/fitters/offset_cells.py`

- **263** (arg-type x2): Argument 1 to "_reached" has incompatible type "ndarray[tuple[Any, ...], dtype[Any]]"; expected "Iv"
- **271** (attr-defined): "ndarray[tuple[Any, ...], dtype[Any]]" has no attribute "hi"
- **279** (arg-type): Argument 2 to "_pick" has incompatible type "ndarray[tuple[Any, ...], dtype[Any]]"; expected "Iv"
- **303** (arg-type): Argument 1 to "iv_log1p" has incompatible type "ndarray[tuple[Any, ...], dtype[Any]]"; expected "Iv"

### `surpyval/univariate/parametric/fitters/offset_formula.py`

- **170** (arg-type): Argument 1 to "_q" has incompatible type "ndarray[tuple[Any, ...], dtype[Any]]"; expected "Iv"

### `surpyval/univariate/parametric/fitters/offset_profile.py`

- **173** (unused-ignore): Unused "type: ignore" comment

### `surpyval/univariate/parametric/fitters/solved_peaks.py`

- **405** (attr-defined): "ndarray[tuple[int, int], dtype[Any]]" has no attribute "lo"

### `surpyval/univariate/parametric/fitters/spacings_in_a_window.py`

- **109** (arg-type): Argument 1 to "concatenate" has incompatible type "list[object]"; expected "Sequence[ndarray[Never, dtype[numpy.bool[builtins.bool]]]]"

### `surpyval/univariate/parametric/fitters/uniform_search.py`

- **543** (assignment): Incompatible types in assignment (expression has type "int", variable has type "int64")

### `surpyval/univariate/pooled_rate.py`

- **538** (call-overload): No overload variant of "__getitem__" of "ndarray" matches argument type "SupportsDunderLT[Any] | SupportsDunderGT[Any]"
- **539** (call-overload): No overload variant of "__getitem__" of "ndarray" matches argument type "SupportsDunderLT[Any] | SupportsDunderGT[Any]"
- **541** (call-overload): No overload variant of "__getitem__" of "ndarray" matches argument type "SupportsDunderLT[Any] | SupportsDunderGT[Any]"
- **542** (call-overload): No overload variant of "__getitem__" of "ndarray" matches argument type "SupportsDunderLT[Any] | SupportsDunderGT[Any]"

### `surpyval/univariate/pseudo.py`

- **984** (list-item): List item 0 has incompatible type "float"; expected "Never"

### `surpyval/univariate/regression/_curve_ceiling.py`

- **220** (arg-type): Argument 3 to "_better" has incompatible type "ndarray[tuple[Any, ...], dtype[Any]]"; expected "Iv"
- **260** (arg-type): Argument 3 to "_better" has incompatible type "ndarray[tuple[Any, ...], dtype[Any]]"; expected "Iv"

### `surpyval/univariate/regression/_rare_groups.py`

- **542** (misc): Tuple index out of range

### `surpyval/univariate/regression/frailty/_cox_curve_bounds.py`

- **253** (assignment): Incompatible types in assignment (expression has type "ndarray[Any, dtype[numpy.bool[builtins.bool]]]", variable has type "slice[Any, Any, Any]")

### `surpyval/univariate/regression/proportional_hazards/cox_likelihood.py`

- **1471** (call-overload): No overload variant of "__getitem__" of "ndarray" matches argument type "SupportsDunderLT[Any] | SupportsDunderGT[Any]"
- **1472** (call-overload): No overload variant of "__getitem__" of "ndarray" matches argument type "SupportsDunderLT[Any] | SupportsDunderGT[Any]"

### `surpyval/univariate/regression/proportional_hazards/cox_npmle.py`

- **501** (operator): No overload variant of "__matmul__" of "ndarray" matches argument type "float"

### `surpyval/univariate/regression/proportional_hazards/tvc.py`

- **152** (union-attr): Item "bool" of "Any | bool" has no attribute "sum"

### `surpyval/univariate/regression/semi_parametric_regression_model.py`

- **2175** (assignment): Incompatible types in assignment (expression has type "ndarray[Any, dtype[numpy.bool[builtins.bool]]]", variable has type "slice[Any, Any, Any]")

### `surpyval/utils/nevada.py`

- **519** (call-overload): No overload variant of "__setitem__" of "ndarray" matches argument types "int", "SupportsDunderLT[Any] | SupportsDunderGT[Any]"
