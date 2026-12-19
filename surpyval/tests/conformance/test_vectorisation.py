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
- a distribution's ``qf``, ``sf`` and ``ff`` give each value the same,
  bit for bit, whether it is asked alone or with others (#1898: a solved
  quantile that stopped when the whole batch had settled moved a
  competing-risks incidence that shares its evaluations over times).
"""

import numpy as np
import pytest

from surpyval.tests.conformance.registry import (
    UNIVARIATE,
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


def _plain_distribution(case):
    return case.interface == UNIVARIATE and (
        case.model_class == "surpyval.Parametric"
    )


def _batch_queries(model):
    """Probabilities into both tails for ``qf``, and times around and far
    beyond the model's quartiles for ``sf`` and ``ff``."""
    rng = np.random.default_rng(1898)
    p = np.sort(
        np.concatenate(
            [
                rng.uniform(0, 1, 120),
                10 ** -rng.uniform(1, 300, 30),
                1 - 10 ** -rng.uniform(1, 15, 30),
                [0.0, 0.5, 1.0],
            ]
        )
    )
    with np.errstate(all="ignore"):
        try:
            q = np.asarray(model.qf(np.array([0.01, 0.5, 0.99])), float)
        except Exception:
            q = np.array([1.0, 2.0, 3.0])
    q = q[np.isfinite(q)]
    lo, hi = (q.min(), q.max()) if q.size else (0.0, 10.0)
    span = max(hi - lo, 1.0)
    x = np.sort(
        np.concatenate(
            [
                np.linspace(lo - span, hi + 2 * span, 120),
                lo + span * 10 ** -rng.uniform(0, 12, 30),
                [-1.0, 0.0, 1e300, np.inf],
            ]
        )
    )
    return {"qf": p, "sf": x, "ff": x}


@pytest.mark.parametrize(
    "case", cases_for("query_order", where=_plain_distribution)
)
def test_issue_1898_each_value_is_its_own(case):
    # Each value of qf, sf and ff is the one it has asked alone, bit for
    # bit: no iteration stops, or fallback applies, on the whole batch.
    model = fitted(case)
    for fname, x in _batch_queries(model).items():
        if fname not in case.functions and fname != "qf":
            continue
        f = getattr(model, fname, None)
        if f is None:
            continue
        with np.errstate(all="ignore"):
            try:
                together = np.asarray(f(x), float)
            except (ValueError, NotImplementedError):
                continue
            alone = np.array(
                [
                    np.asarray(f(x[i : i + 1]), float).ravel()[0]
                    for i in range(x.size)
                ]
            )
        np.testing.assert_array_equal(together, alone, err_msg=fname)


#: Parameter points that reach each family's special branches: large
#: shapes (the incomplete gamma's saddle-point forms past a shape of 100,
#: a GeneralizedGamma with |Q| below 0.1), the solved quantiles where
#: they bisect, discrete tails, and heavy or bounded tails.
HARD_POINTS_1898 = [
    ("Gamma", [150.0, 10.0]),
    ("Gamma", [1e4, 100.0]),
    ("Gamma", [0.05, 1.0]),
    ("GeneralizedGamma", [2.0, 0.3, 0.05]),
    ("GeneralizedGamma", [2.0, 0.3, -0.08]),
    ("GeneralizedGamma", [2.0, 0.3, 1e-4]),
    ("GeneralizedGamma", [0.0, 1.0, 3.0]),
    ("GeneralizedGamma", [0.0, 1.0, 30.0]),
    ("Beta", [200.0, 300.0]),
    ("GeneralizedF", [1.0, 0.5, 0.05, 200.0]),
    ("BirnbaumSaunders", [0.01, 5.0]),
    ("ExpoWeibull", [5.0, 3.0, 50.0]),
    ("LogNormal", [2.0, 2.5]),
    ("InverseGaussian", [1.0, 1e4]),
    ("InverseGaussian", [3.7, 1e8]),
    ("InverseGaussian", [0.1, 1e-6]),
    ("Hypoexponential", [0.5, 1.5]),
    ("Hypoexponential", [1.0, 1.0000001]),
    ("Poisson", [50.0]),
    ("Gamma", [99.5, 1.0]),
    ("NegativeBinomial", [1e3, 1e-6]),
]


@pytest.mark.parametrize(
    "name, params", HARD_POINTS_1898, ids=lambda v: str(v)
)
def test_issue_1898_each_value_is_its_own_at_hard_parameters(name, params):
    # As above, at parameters that reach the branches a fixture does not,
    # with probabilities and times deep in both tails, and isf.
    import surpyval as sp

    model = getattr(sp, name).from_params(params)
    rng = np.random.default_rng(1898)
    p = np.sort(
        np.concatenate(
            [
                rng.uniform(0, 1, 40),
                10 ** -rng.uniform(1, 300, 20),
                1 - 10 ** -rng.uniform(1, 16, 20),
                [5e-324],
            ]
        )
    )
    with np.errstate(all="ignore"):
        q = np.array(
            [
                float(np.ravel(model.qf(np.array([v])))[0])
                for v in (1e-6, 0.5, 1 - 1e-6)
            ]
        )
    q = q[np.isfinite(q)]
    lo, hi = (q.min(), q.max()) if q.size else (0.0, 10.0)
    span = max(hi - lo, 1.0)
    x = np.sort(
        np.concatenate(
            [
                np.linspace(max(lo - span, 0.0), hi + 5 * span, 70),
                hi + span * 10 ** rng.uniform(0, 3, 20),
                [0.0, 1e300, np.inf],
            ]
        )
    )
    if name in ("Poisson", "NegativeBinomial"):
        x = np.floor(x)
    names = ("qf", "isf", "sf", "ff", "df", "hf", "Hf", "log_sf", "log_ff")
    for fname in names:
        f = getattr(model, fname, None)
        if f is None:
            continue
        arg = p if fname in ("qf", "isf") else x
        with np.errstate(all="ignore"):
            together = np.asarray(f(arg), float)
            alone = np.array(
                [
                    np.asarray(f(arg[i : i + 1]), float).ravel()[0]
                    for i in range(arg.size)
                ]
            )
        np.testing.assert_array_equal(together, alone, err_msg=fname)
