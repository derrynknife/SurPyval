"""Shapes and vectorisation (#379).

A model's functions are elementwise in the query, and keep its shape
(principle 7, "shape in -> shape out"):

- a scalar query gives a scalar (shape ``()``), the same value as the
  one-element array;
- a 2-D query keeps its shape and agrees with the flattened query, for
  every interface (with covariates, one row used at every time; for a
  copula, whose points are ``(x1, x2)`` pairs, a ``(2, 2, 2)`` query of
  four points gives ``(2, 2)``);
- an empty query gives an empty result of its shape, from every function,
  quantile and bound, with no warning (not an error, which numpy's was from
  some of them with one covariate row, #2043); several covariate rows with
  no time are refused, or give none, and so is a table of no rows;
- a one-sided bound at one time is a number too, not an array of no
  dimensions (#2043);
- permuting the query permutes the result (the input-order class of bugs:
  unsorted times broke competing-risks Cox, Cox predictions and the
  integrated Brier score);
- with covariates, the rows are independent: evaluating several rows
  together gives what each gives alone, and one vector broadcasts over
  every time (the survival-tree routing bug);
- one time with several covariate rows gives what the time repeated once
  per row gives, from every function, quantile and bound: a ``CoxPH`` fit
  by its full likelihood gave the first row's value alone, in silence
  (#1989), as did a Bayesian frailty fit's quantile (#1997), and other
  bounds raised numpy's broadcast error (#1970, #1995, #1996, #1997). A
  model that does not pair them refuses, saying how to ask;
- rows that pair with no time are refused, and the refusal names
  ``grid=True`` only where the method takes it (#2002).
"""

import inspect
import re
import warnings

import numpy as np
import pytest

from surpyval.tests.conformance.registry import (
    Q_PROBS,
    WITH_COVARIATES,
    call,
    call_native,
    calls,
    cases_for,
    fitted,
    query,
    scramble,
)


@pytest.mark.parametrize("case", cases_for("scalar"))
def test_scalar_query(case):
    model = fitted(case)
    for fname, event in calls(case):
        x = query(case, fname)
        k = len(x) // 2
        if case.interface in WITH_COVARIATES:
            z = case.Z[k]
            got = call_native(case, model, fname, x[k], z, event)
            ref = call_native(case, model, fname, x[k : k + 1], z, event)
        else:
            got = call_native(case, model, fname, x[k], event=event)
            ref = call_native(case, model, fname, x[k : k + 1], event=event)
        assert np.shape(got) == (), (fname, np.shape(got))
        assert not isinstance(got, np.ndarray), fname  # (a number, as numpy's)
        np.testing.assert_allclose(
            np.ravel(np.asarray(got, float)),
            np.ravel(np.asarray(ref, float)),
            rtol=1e-12,
            atol=1e-15,
        )


@pytest.mark.parametrize("case", cases_for("array2d"))
def test_2d_query_keeps_its_shape(case):
    model = fitted(case)
    # With covariates, one row for every time: the query's shape is x's.
    Z = None if case.Z is None else case.Z[1]
    for fname, event in calls(case):
        x = query(case, fname)[:4]
        if case.interface == "bivariate" and fname != "qf":
            grid, shape = x.reshape(2, 2, x.shape[-1]), (2, 2)
        else:
            grid = x.reshape(2, -1)
            shape = grid.shape
        z = None if fname == "qf" else Z
        got = np.asarray(call(case, model, fname, grid, z, event), float)
        flat = np.asarray(call(case, model, fname, x, z, event), float)
        assert got.shape == shape, (fname, got.shape)
        np.testing.assert_array_equal(got.ravel(), flat)


@pytest.mark.parametrize("case", cases_for("empty"))
def test_empty_query(case):
    model = fitted(case)
    for fname, event in calls(case):
        x = np.array([], dtype=float)
        if case.interface in WITH_COVARIATES:
            Z = np.empty((0, case.Z.shape[1]))
            if case.z_style != "paired":
                # One vector per call (a Buckley-James model).
                Z = case.Z[0]
            got = call_native(case, model, fname, x, Z, event)
        else:
            if case.interface == "bivariate" and fname != "qf":
                x = np.empty((0, case.x.shape[1]))
            got = call_native(case, model, fname, x, event=event)
        assert np.shape(got) == (0,), (fname, np.shape(got))


@pytest.mark.parametrize("case", cases_for("query_order"))
def test_query_order_equivariance(case):
    model = fitted(case)
    for fname, event in calls(case):
        x = query(case, fname)
        perm = scramble(len(x))
        Z = None if case.Z is None or fname == "qf" else case.Z
        ref = np.asarray(call(case, model, fname, x, Z, event), float)
        got = np.asarray(
            call(
                case,
                model,
                fname,
                x[perm],
                None if Z is None else Z[perm],
                event,
            ),
            float,
        )
        np.testing.assert_array_equal(got, ref[perm], err_msg=fname)


@pytest.mark.parametrize("case", cases_for("row_independence"))
def test_covariate_rows_are_independent(case):
    model = fitted(case)
    x, Z = case.x, case.Z
    for fname, event in calls(case):
        if fname in case.jump_functions:
            continue
        together = np.asarray(call(case, model, fname, x, Z, event), float)
        alone = np.array(
            [
                np.asarray(
                    call(
                        case, model, fname, x[k : k + 1], Z[k : k + 1], event
                    ),
                    float,
                ).item()
                for k in range(len(x))
            ]
        )
        np.testing.assert_allclose(
            together, alone, rtol=1e-12, atol=0, err_msg=fname
        )
        # One vector is used at every time, as the same row repeated.
        z = Z[1]
        one = np.asarray(call(case, model, fname, x, z, event), float)
        tiled = np.asarray(
            call(case, model, fname, x, np.tile(z, (len(x), 1)), event),
            float,
        )
        np.testing.assert_allclose(one, tiled, rtol=1e-12, atol=0)


#: The models that take one covariate row for every time or one row per
#: time, and refuse one time with several rows, saying so.
ONE_TIME_REFUSED = frozenset(
    {
        "surpyval.multistate.DiscreteTimeMultiState",
        "surpyval.multistate.MultiStateProportionalHazards",
        "surpyval.multistate.PanelMultiStateRegression",
        "surpyval.multistate.ParametricMultiStateRegression",
        "surpyval.multistate.ParametricPanelMultiStateRegression",
        "surpyval.univariate.competing_risks"
        ".CompetingRisksProportionalHazards",
        "surpyval.univariate.competing_risks.regression.fine_gray"
        ".FineGrayModel",
        "surpyval.univariate.regression.BuckleyJamesModel",
        "surpyval.univariate.regression.RankAFTModel",
    }
)

#: The bounds whose two calls take over 10 s (likelihood-ratio searches,
#: and a delta method by finite differences): ``slow``.
ONE_TIME_SLOW = frozenset(
    {
        ("JointFrailty", "sf_cb[lr]"),
        ("ParametricCompetingRisksRegression", "cb[cif]"),
        ("CompetingRisksFrailty", "cif[lr]"),
    }
)


#: What a refusal of covariate rows speaks of, and an error of numpy's
#: about shapes does not.
@pytest.mark.parametrize("case", cases_for("scalar"))
def test_a_one_sided_bound_at_one_time_is_a_number(case):
    # (each method once, by the kind of bound it takes first: the kinds
    # leave by one return)
    model = fitted(case)
    seen = set()
    for spec in case.bounds:
        kw = dict(spec.kwargs)
        if spec.kind != "function" or not spec.sides or spec.nightly:
            continue
        if spec.method in seen or kw.get("method") not in (None, "wald"):
            continue
        seen.add(spec.method)
        if spec.on:
            kw["on"] = spec.on[0]
        for key in ("stratum", "Z"):
            if key in case.call_kwargs:
                kw.setdefault(key, case.call_kwargs[key])
        x = case.x if spec.on or spec.point != "qf" else Q_PROBS
        k = len(x) // 2
        args = [x[k]]
        if case.interface in WITH_COVARIATES:
            args.append(case.Z[0])
        if spec.per_cause:
            args.append(case.events[0])
        if case.interface == "bivariate":
            kw.update(case.call_kwargs)
        got = getattr(model, spec.method)(*args, bound="upper", **kw)
        if case.interface == "bivariate":
            continue  # (a point of a copula's is an array itself)
        assert np.shape(got) == (), (spec.name, np.shape(got))
        assert not isinstance(got, np.ndarray), spec.name


REFUSED = r"\b(rows?|covariates?)\b"


def _one_time_bounds():
    """(case, bound) for every bound of a function of a model with
    covariates."""
    params = []
    for param in cases_for("one_time"):
        case = param.values[0]
        for spec in case.bounds:
            if spec.kind != "function":
                continue
            marks = []
            if (case.name, spec.name) in ONE_TIME_SLOW:
                marks.append(pytest.mark.slow)
            if spec.nightly:
                marks.append(pytest.mark.calibration)
            params.append(
                pytest.param(
                    case, spec, id=f"{case.name}-{spec.name}", marks=marks
                )
            )
    return params


def _paired_calls(case, model):
    """``(label, method, values, call)`` of each function of a model with
    covariates, and of its ``qf(p, Z)`` (which the registry lists only
    where it needs no covariates): ``call(values, Z)`` calls it."""
    for fname, event in calls(case):
        if fname in case.jump_functions:
            # (a jump between the query's points: not a function of the
            # time alone)
            continue

        def function(x, Z, fname=fname, event=event):
            return call_native(case, model, fname, x, Z, event)

        yield fname, getattr(model, fname), query(case, fname), function
    if "qf" not in case.functions and hasattr(model, "qf"):
        takes = inspect.signature(model.qf).parameters
        kwargs = {k: v for k, v in case.call_kwargs.items() if k in takes}

        def quantile(p, Z):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return model.qf(p, Z, **kwargs)

        yield "qf", model.qf, Q_PROBS, quantile


def _paired_bound(case, spec, model):
    """The first function ``spec`` bounds, two-sided, as
    :func:`_paired_calls` gives a function: ``(method, values, call)``."""
    kwargs = dict(spec.kwargs)
    if spec.on:
        kwargs["on"] = spec.on[0]
    if "stratum" in case.call_kwargs:
        kwargs.setdefault("stratum", case.call_kwargs["stratum"])
    cause = case.events[:1] if spec.per_cause else ()
    if spec.on or spec.point != "qf":
        x = np.asarray(spec.query, float) if spec.query else case.x
    else:
        x = Q_PROBS
    method = getattr(model, spec.method)

    def bound(x, Z):
        # (the values: the warnings are test_warnings.py's)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return method(x, Z, *cause, **kwargs)

    return method, x, bound


def _check_one_time(case, label, f, t, Z):
    """``f(t, Z)``, one time ``t`` with the rows ``Z``, against ``f`` at
    ``t`` repeated once per row, with the time given as a scalar and as an
    array of one."""
    if case.model_class in ONE_TIME_REFUSED:
        try:
            f(t, Z)
        except ValueError as e:
            assert re.search(REFUSED, str(e)), e
            return
        # (a function that pairs them, as the Cox causes' sf does)
    try:
        ref = np.asarray(f(np.full(len(Z), t), Z), float)
    except ValueError:
        # A model of one covariate vector a call refuses rows either way.
        assert case.z_style == "single", label
        with pytest.raises(ValueError):
            f(t, Z)
        return
    assert ref.shape[0] == len(Z), (label, ref.shape)
    for x in (t, np.array([t])):
        got = np.asarray(f(x, Z), float)
        assert got.shape == ref.shape, (label, got.shape, ref.shape)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0, err_msg=label)


def _check_unpaired(label, method, f, x, Z):
    """Two times with three rows are refused, and the refusal says to
    pass ``grid=True`` where ``method`` takes it, and only there (a cure
    or a zero-inflated regression's functions take it by keyword)."""
    with pytest.raises(ValueError) as refusal:
        f(x[:2], Z[:3])
    said = str(refusal.value)
    assert re.search(REFUSED, said), (label, said)
    takes_grid = any(
        p.name == "grid" or p.kind is p.VAR_KEYWORD
        for p in inspect.signature(method).parameters.values()
    )
    assert ("grid=True" in said) == takes_grid, (label, said)


@pytest.mark.parametrize("case", cases_for("one_time"))
def test_one_time_with_several_rows(case):
    model = fitted(case)
    for label, _, x, f in _paired_calls(case, model):
        _check_one_time(case, label, f, x[len(x) // 2], case.Z)


@pytest.mark.parametrize("case, spec", _one_time_bounds())
def test_one_time_with_several_rows_bounds(case, spec):
    """Of the first function the method bounds, two-sided."""
    _, x, bound = _paired_bound(case, spec, fitted(case))
    _check_one_time(case, spec.name, bound, x[len(x) // 2], case.Z[:4])


@pytest.mark.parametrize("case", cases_for("one_time"))
def test_rows_that_do_not_pair(case):
    model = fitted(case)
    for label, method, x, f in _paired_calls(case, model):
        _check_unpaired(label, method, f, x, case.Z)


@pytest.mark.parametrize("case, spec", _one_time_bounds())
def test_rows_that_do_not_pair_bounds(case, spec):
    method, x, bound = _paired_bound(case, spec, fitted(case))
    _check_unpaired(spec.name, method, bound, x, case.Z)


def _empty_calls(case, model):
    """``(label, call, tail)`` of each function, quantile and bound of a
    case: ``call(x, Z)`` calls it (``Z`` ``None`` where the model has no
    covariates), and ``tail`` is what its result's shape has after the
    query's."""
    rows = case.interface in WITH_COVARIATES
    kwargs = case.call_kwargs

    def pair(x, Z):
        return (x, Z) if rows else (x,)

    for fname, event in calls(case):

        def function(x, Z, fname=fname, event=event):
            return call_native(case, model, fname, x, Z, event)

        yield fname, function, ()
    if "qf" not in case.functions and hasattr(model, "qf"):
        takes = inspect.signature(model.qf).parameters
        kw = {k: v for k, v in kwargs.items() if k in takes}
        yield "qf", lambda p, Z: model.qf(*pair(p, Z), **kw), ()
    for spec in case.bounds:
        if spec.kind != "function" or spec.nightly:
            continue
        kw = dict(spec.kwargs)
        if spec.on:
            kw["on"] = spec.on[0]
        if "stratum" in kwargs:
            kw.setdefault("stratum", kwargs["stratum"])
        cause = case.events[:1] if spec.per_cause else ()
        for side in ("two-sided", "upper") if spec.sides else (None,):

            def bound(x, Z, spec=spec, cause=cause, kw=kw, side=side):
                more = {} if side is None else {"bound": side}
                method = getattr(model, spec.method)
                return method(*pair(x, Z), *cause, **kw, **more)

            tail = () if side == "upper" else (2,)
            yield f"{spec.name} {side}", bound, tail


@pytest.mark.parametrize("case", cases_for("empty"))
def test_empty_query_of_every_function_and_bound(case):
    model = fitted(case)
    points = np.shape(case.x)[1:]
    # (no points of a copula say how many series a point has)
    queries = [np.empty((0, *points))] if points else [[], np.array([])]
    one_row = [None]
    if case.interface in WITH_COVARIATES:
        one_row = [case.Z[0], case.Z[:1]]
    for label, call_it, tail in _empty_calls(case, model):
        for x in queries:
            for Z in one_row:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    got = np.asarray(call_it(x, Z))
                assert got.shape == (0, *tail), (label, got.shape)
        if case.interface not in WITH_COVARIATES:
            continue
        # A table of no rows: none given, or refused in words
        none = np.empty((0, case.Z.shape[1]))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                got = np.asarray(call_it([], none))
        except ValueError as refusal:
            assert re.search(REFUSED, str(refusal)), (label, refusal)
        else:
            assert got.shape == (0, *tail), (label, got.shape)
        # Several rows pair with no time: refused in words, or none given
        try:
            got = np.asarray(call_it([], case.Z[:3]))
        except ValueError as refusal:
            assert re.search(REFUSED, str(refusal)), (label, refusal)
        else:
            assert got.shape[0] == 0, (label, got.shape)
