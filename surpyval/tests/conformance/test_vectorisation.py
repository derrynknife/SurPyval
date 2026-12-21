"""Shapes and vectorisation (#379).

A model's functions are elementwise in the query, and keep its shape
(principle 7, "shape in -> shape out"):

- a scalar query gives a scalar (shape ``()``), the same value as the
  one-element array;
- a 2-D query keeps its shape and agrees with the flattened query, for
  every interface (with covariates, one row used at every time; for a
  copula, whose points are ``(x1, x2)`` pairs, a ``(2, 2, 2)`` query of
  four points gives ``(2, 2)``);
- an empty query gives an empty result of its shape (not an error);
- permuting the query permutes the result (the input-order class of bugs:
  unsorted times broke competing-risks Cox, Cox predictions and the
  integrated Brier score);
- with covariates, the rows are independent: evaluating several rows
  together gives what each gives alone, and one vector broadcasts over
  every time (the survival-tree routing bug);
- one time with several covariate rows gives what the time repeated once
  per row gives, from every function and every bound of a function: a
  ``CoxPH`` fit by its full likelihood gave the first row's value alone,
  in silence (#1989), and the bootstrap raised numpy's broadcast error
  (#1970). A model that does not pair them refuses, saying how to ask.
"""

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
    }
)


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


def _check_one_time(case, label, f, t, Z):
    """``f(t, Z)``, one time ``t`` with the rows ``Z``, against ``f`` at
    ``t`` repeated once per row, with the time given as a scalar and as an
    array of one. The reasons of the known failures met, each keyed
    ``"one_time[<function or bound>][<scalar or array>]"`` and so as
    narrow as its fault, are returned: numpy's shape error is asserted
    there, so that a fix fails the test until the entry is deleted."""
    if case.model_class in ONE_TIME_REFUSED:
        try:
            f(t, Z)
        except ValueError as e:
            assert re.match(r"Z (has|must be) .*\brows?\b", str(e)), e
            return []
        # (a function that pairs them, as the Cox causes' sf does)
    try:
        ref = np.asarray(f(np.full(len(Z), t), Z), float)
    except ValueError:
        # A model of one covariate vector a call refuses rows either way.
        assert case.z_style == "single", label
        with pytest.raises(ValueError):
            f(t, Z)
        return []
    assert ref.shape[0] == len(Z), (label, ref.shape)
    known = []
    for form, x in (("scalar", t), ("array", np.array([t]))):
        reason = case.xfail.get(f"one_time[{label}][{form}]")
        if reason:
            with pytest.raises(ValueError, match="broadcast|cannot reshape"):
                f(x, Z)
            known.append(reason)
            continue
        got = np.asarray(f(x, Z), float)
        assert got.shape == ref.shape, (label, got.shape, ref.shape)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0, err_msg=label)
    return known


@pytest.mark.parametrize("case", cases_for("one_time"))
def test_one_time_with_several_rows(case):
    model = fitted(case)
    known = []
    for fname, event in calls(case):
        if fname in case.jump_functions:
            # (a jump between the query's points: not a function of the
            # time alone)
            continue
        x = query(case, fname)
        known += _check_one_time(
            case,
            fname,
            lambda x, Z, f=fname, e=event: call_native(
                case, model, f, x, Z, e
            ),
            x[len(x) // 2],
            case.Z,
        )
    if known:
        pytest.xfail("; ".join(sorted(set(known))))


@pytest.mark.parametrize("case, spec", _one_time_bounds())
def test_one_time_with_several_rows_bounds(case, spec):
    """Of the first function the method bounds, two-sided."""
    model = fitted(case)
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

    def bound(x, Z):
        # (the values: the warnings are test_warnings.py's)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return getattr(model, spec.method)(x, Z, *cause, **kwargs)

    known = _check_one_time(case, spec.name, bound, x[len(x) // 2], case.Z[:4])
    if known:
        pytest.xfail("; ".join(sorted(set(known))))
