"""Alternate fit paths agree (#379).

A model that can be reached several ways -- ``fit``, ``fit_from_df``
(with column names or a formula), ``from_params`` with the fitted
parameters, ``fit`` given a ``SurpyvalData`` or ``EventHistoryData``,
Cox's ``fit_tvc`` with one interval per subject -- gives the same
predictions from the same data and the default options of each.
"""

import functools
import importlib
import inspect
from dataclasses import replace

import numpy as np
import pytest

from surpyval.tests.conformance.registry import (
    CASE_BY_NAME,
    CASES,
    NO_DF_PATH,
    cases_for,
    fitted,
    predictions,
    refit,
)
from surpyval.utils.dataframe import fitter_method
from surpyval.utils.no_bayes import _Refuse


def _path_params():
    # A known failure of one path is listed as "fit_paths[<path>]".
    params = []
    for param in cases_for("fit_paths"):
        case = param.values[0]
        for path in case.paths:
            marks = list(param.marks)
            reason = case.xfail.get(f"fit_paths[{path}]")
            if reason:
                marks.append(pytest.mark.xfail(strict=True, reason=reason))
            params.append(
                pytest.param(case, path, id=f"{case.name}-{path}", marks=marks)
            )
    return params


@functools.cache
def _reference(name):
    """The predictions of the case's own fit, which every path is held to:
    worked out once for a case, as that fit is."""
    case = CASE_BY_NAME[name]
    ref = predictions(case, fitted(case))
    for values in ref.values():
        values.setflags(write=False)
    return ref


@pytest.mark.parametrize("case, path", _path_params())
def test_fit_paths_agree(case, path):
    ref = _reference(case.name)
    other = refit(replace(case, fit=case.paths[path]), case.data())
    got = predictions(case, other)
    for key in ref:
        np.testing.assert_allclose(
            got[key],
            ref[key],
            rtol=case.rtol,
            atol=case.rtol * 1e-2,
            err_msg=key,
        )


def _fitters():
    names = sorted({name for case in CASES for name in case.fitters})
    out = []
    for name in names:
        module, _, attr = name.rpartition(".")
        obj = getattr(importlib.import_module(module), attr)
        if hasattr(obj, "fit"):
            out.append(pytest.param(obj, id=name))
    return out


@pytest.mark.parametrize("fitter", _fitters())
def test_every_fitter_reads_a_data_frame(fitter):
    # Principle 14 (#511): every public fitter with a fit has the
    # DataFrame entry point too.
    assert callable(getattr(fitter, "fit_from_df", None))


# The names of fit's data arrays: a DataFrame entry point never takes one
# of these bare, but names the column that fills it ``<name>_col``.
_DATA_NAMES = {"x", "c", "n", "t", "xl", "xr", "tl", "tr", "i", "e", "y", "Z"}

# The penalty's arguments (``penalty_from_df``). They are options, not columns,
# and one ``fit_from_df`` serves models with a penalty and without, which
# refuse them by name, so its signature can show some that ``fit``'s does not.
_PENALTY_OPTIONS = {"penalizer", "l1_ratio", "standardise", "penalty_groups"}


def _from_df_methods():
    out = []
    for param in _fitters():
        fitter = param.values[0]
        for attr in sorted(dir(fitter)):
            if isinstance(getattr(fitter, attr, None), _Refuse):
                continue  # it reads no data frame, and says what does
            if attr.endswith("_from_df") and callable(getattr(fitter, attr)):
                out.append(pytest.param(fitter, attr, id=f"{param.id}.{attr}"))
    return out


@pytest.mark.parametrize("fitter, method", _from_df_methods())
def test_data_frame_columns_are_named_with_col(fitter, method):
    # Principle 21: every DataFrame entry point names a column argument
    # with a ``_col`` suffix (``_cols`` for a list of columns). The other
    # arguments are the frame, a ``formula``, and options its ``fit`` (or
    # ``fit_tvc`` / ``fit_tvc_timeline``) takes too and is passed.
    fit = getattr(fitter, method.removesuffix("_from_df"))
    fit_options = set(inspect.signature(fit).parameters) - _DATA_NAMES
    bad = [
        name
        for name, p in inspect.signature(
            getattr(fitter, method)
        ).parameters.items()
        if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        and not name.endswith(("_col", "_cols"))
        # the two-clock fits' x2_name names the SecondaryClock they build
        and name not in {"df", "formula", "formulas", "x2_name"}
        and name not in fit_options | _PENALTY_OPTIONS
    ]
    assert not bad, f"{method} names columns without _col: {bad}"


def _columns_for(arg, fit_args):
    """The DataFrame arguments, any one of which fills ``fit``'s data
    argument ``arg`` (a tuple names arguments needed together)."""
    if arg == "Z":
        return ["Z_cols", "formula"]
    if arg == "t":
        return [("tl_col", "tr_col"), ("tl_cols", "tr_cols")]
    if arg == "x" and "t" in fit_args and "i" not in fit_args:
        # A fit that takes the xcnt data model (``x``, ``c``, ``n`` and a
        # truncation ``t``; not an event log) takes intervals as a
        # two-column ``x``, which a DataFrame holds as two columns.
        return [
            ("x_col", "xl_col", "xr_col"),
            ("x_cols", "xl_cols", "xr_cols"),
        ]
    return [f"{arg}_col", f"{arg}_cols"]


@pytest.mark.parametrize("fitter, method", _from_df_methods())
def test_data_frame_reads_every_data_argument(fitter, method):
    # Principle 14 (#571): a DataFrame entry point expresses all the data
    # its fit does. Each data argument of ``fit`` has a column argument;
    # a fit that reads intervals in a two-column ``x`` has ``xl_col`` and
    # ``xr_col`` as well (WeibullAFT.fit_from_df had neither).
    fit = getattr(fitter, method.removesuffix("_from_df"))
    fit_args = [
        p for p in inspect.signature(fit).parameters if p in _DATA_NAMES
    ]
    columns = set(inspect.signature(getattr(fitter, method)).parameters)
    missing = [
        arg
        for arg in fit_args
        if not any(
            set((need,) if isinstance(need, str) else need) <= columns
            for need in _columns_for(arg, fit_args)
        )
    ]
    assert not missing, f"{method} cannot fill fit's {missing} from columns"


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_every_case_has_a_data_frame_path(case):
    # ... and test_fit_paths_agree compares it with fit, for every model
    # fitted from data (#511).
    if case.name in NO_DF_PATH:
        assert "fit_from_df" not in case.paths
        return
    assert "fit_from_df" in case.paths


class _PolarsLike:
    """Stands in for a Polars DataFrame without Polars: it reports
    Polars' module, holds a frame, and offers nothing but ``to_pandas``.
    An entry point that reads its frame any other way than through the
    shared conversion fails on it."""

    __module__ = "polars.dataframe.frame"

    def __init__(self, frame):
        self._frame = frame

    def to_pandas(self):
        return self._frame


def _frames_as_polars(monkeypatch, case):
    """Make every ``*_from_df`` / ``from_dataframe`` entry point of the
    case's fitters receive its pandas frame as a :class:`_PolarsLike`."""
    import pandas as pd

    def convert(args, kwargs):
        return (
            tuple(
                _PolarsLike(a) if isinstance(a, pd.DataFrame) else a
                for a in args
            ),
            {
                k: _PolarsLike(v) if isinstance(v, pd.DataFrame) else v
                for k, v in kwargs.items()
            },
        )

    def wrap(owner, method):
        static = inspect.getattr_static(owner, method)
        if inspect.isclass(owner) and isinstance(static, fitter_method):
            # binds to whichever fitter it is called on

            def func(self, *args, **kwargs):
                args, kwargs = convert(args, kwargs)
                return static.func(self, *args, **kwargs)

            return fitter_method(func)
        entry = getattr(owner, method)

        def call(*args, **kwargs):
            args, kwargs = convert(args, kwargs)
            return entry(*args, **kwargs)

        # a class's plain method is unbound here, and binds on the way in
        if not inspect.isclass(owner) or inspect.isfunction(static):
            return call
        return staticmethod(call)

    for name in case.fitters:
        module, _, attr = name.rpartition(".")
        owner = getattr(importlib.import_module(module), attr)
        for method in dir(owner):
            if method.endswith("_from_df") or method == "from_dataframe":
                monkeypatch.setattr(owner, method, wrap(owner, method))


@pytest.mark.parametrize(
    "case, path",
    [p for p in _path_params() if p.values[1].endswith("_from_df")],
)
def test_data_frame_paths_take_a_polars_frame(monkeypatch, case, path):
    """Every DataFrame entry point converts a Polars (or Arrow) table on
    the way in, as the registry's own fit does a pandas one."""
    ref = _reference(case.name)
    _frames_as_polars(monkeypatch, case)
    other = refit(replace(case, fit=case.paths[path]), case.data())
    got = predictions(case, other)
    for key in ref:
        np.testing.assert_allclose(
            got[key],
            ref[key],
            rtol=case.rtol,
            atol=case.rtol * 1e-2,
            err_msg=key,
        )
