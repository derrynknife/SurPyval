"""Sampling weights ``w`` in the data model: checks, grouping, printouts,
reshapes, serialisation and the routes into the fitters."""

import inspect
import json
import re
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import surpyval as sp
from surpyval.serialisation import required_schema
from surpyval.tests._helpers import quietly, weighted_reference_data
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.weights import (
    WeightedRefusal,
    as_weighted,
    check_weights,
    effective_sample_size,
    mean_weight,
    refuse_unsupported_weights,
)


def test_weights_are_checked_by_name():
    for bad, match in (
        ([1, 0, 2], "positive and finite"),
        ([1, -1, 2], "positive and finite"),
        ([1, np.inf, 2], "positive and finite"),
        ([1, np.nan, 2], "NaN"),
        ([1, 2], "2 weights for 3 rows"),
        ([[1, 2], [3, 4], [5, 6]], "one dimensional"),
        (["a", "b", "c"], "must be numbers"),
    ):
        with pytest.raises(ValueError, match=match):
            sp.SurpyvalData([1, 2, 3], w=bad)
    assert_array_equal(check_weights(2.5, 3), [2.5, 2.5, 2.5])


def test_a_decimal_count_points_to_w():
    with pytest.raises(ValueError, match="pass them as 'w'"):
        sp.Weibull.fit([1, 2, 3], n=[1.5, 1, 1])


def test_rows_group_only_with_equal_weights():
    data = sp.SurpyvalData([3, 1, 3, 3], c=[0, 0, 0, 0], w=[2, 1, 2, 5])
    assert_array_equal(data.x, [1, 3, 3])
    assert_array_equal(data.n, [1, 2, 1])
    assert_array_equal(data.w, [1, 2, 5])
    # The likelihood's counts are n * w, the weights scaled to sum to the
    # units (4 units, total weight 10)
    assert_allclose(data.likelihood_weights, np.array([1, 2, 5]) * 0.4)
    assert_allclose(data.n_o, np.array([1, 4, 5]) * 0.4)
    assert data.n_items == 4


def test_grouping_does_not_depend_on_row_order():
    x, c, w = [3, 1, 3, 3, 2], [0, 1, 0, 1, 0], [2, 1, 2, 5, 3]
    a = sp.SurpyvalData(x, c, w=w)
    order = [4, 2, 0, 3, 1]
    b = sp.SurpyvalData(
        np.take(x, order), np.take(c, order), w=np.take(w, order)
    )
    for part in ("x", "c", "n", "w"):
        assert_array_equal(getattr(a, part), getattr(b, part))


def test_unweighted_data_is_unchanged():
    data = sp.SurpyvalData([3, 1, 3], [0, 1, 0])
    assert data.w is None and not data.weighted
    assert "w" not in data.to_dict()
    assert " w" not in repr(data).splitlines()[1]
    assert "weights" not in data.summary()


def test_effective_sample_size_in_the_printouts():
    data = sp.SurpyvalData([1, 2, 3, 4], w=[1, 1, 2, 4])
    ess = effective_sample_size(data.n, data.w)
    assert_allclose(ess, 64 / 22)
    assert "effective sample size 2.909" in data.summary()
    assert repr(data).splitlines()[1].split() == ["x", "c", "n", "w"]


def test_indexing_keeps_the_weights():
    data = sp.SurpyvalData([1, 2, 3, 4], c=[0, 1, 0, 0], w=[1, 2, 3, 4])
    part = data[1:3]
    assert_array_equal(part.w, [2, 3])
    assert_allclose(part.n_r, [2 * 2 / 5])


def test_reshapes_refuse_weighted_data():
    data = sp.SurpyvalData([1, 2, 3, 4], c=[0, 1, 0, 0], w=[1, 2, 3, 4])
    for call in (
        lambda: data.censor_at(2.5),
        lambda: data.enter_at(0.5),
        lambda: data.without("truncation"),
        lambda: data.to_items(),
        lambda: data.item(0),
    ):
        with pytest.raises(ValueError, match="weighted data"):
            call()


def test_serialisation_keeps_the_weights_with_schema_3():
    data = sp.SurpyvalData([1, 2, 2, 5], c=[0, 0, 0, 1], w=[1, 2, 2, 0.5])
    d = json.loads(json.dumps(data.to_dict(), allow_nan=False))
    again = sp.SurpyvalData.from_dict(d)
    assert_array_equal(again.w, data.w)
    assert_array_equal(again.n_o, data.n_o)
    assert required_schema(d) == 3
    # (the infinite truncation bounds already make unweighted data 2)
    assert required_schema(sp.SurpyvalData([1, 2]).to_dict()) == 2


def test_frames_carry_the_weights():
    df = pd.DataFrame({"t": [1, 2, 3], "w": [0.5, 2.0, 1.5]})
    data = sp.SurpyvalData.from_dataframe(df, x_col="t", w_col="w")
    assert_array_equal(data.w, [0.5, 2.0, 1.5])
    assert data.to_dataframe().columns.tolist() == ["x", "c", "n", "w"]
    a = sp.Weibull.fit_from_df(df, x_col="t", w_col="w")
    b = sp.Weibull.fit([1, 2, 3], w=[0.5, 2.0, 1.5])
    assert_allclose(a.params, b.params)
    with pytest.raises(ValueError, match=r"not take weights \(w_col\)"):
        sp.Bernoulli.fit_from_df(df, x_col="t", w_col="w")


def test_to_xrd_is_weighted():
    data = sp.SurpyvalData([1, 2, 2, 3], c=[0, 0, 1, 0], w=[2, 1, 3, 1])
    x, r, d = data.to_xrd()
    assert_array_equal(x, [1, 2, 3])
    assert_array_equal(r, [7, 5, 1])
    assert_array_equal(d, [2, 1, 1])


def test_fit_of_weighted_data_passes_the_weights():
    x, c, w = [1, 2, 3, 4, 5, 6], [0, 0, 1, 0, 0, 1], [1, 2, 1, 3, 1, 2]
    data = sp.SurpyvalData(x, c, w=w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fitter in (sp.KaplanMeier, sp.Weibull):
            a, b = fitter.fit(data), fitter.fit(x, c, w=w)
            assert a.weighted
            assert_allclose(a.sf([2.5, 4.5]), b.sf([2.5, 4.5]))
    with pytest.raises(TypeError, match="leave out 'w'"):
        sp.Weibull.fit(data, w=w)
    with pytest.raises(ValueError, match="takes no weights"):
        sp.MixtureModel(sp.Weibull, 2).fit(data)


def test_few_effective_units_warn():
    with pytest.warns(UserWarning, match="effective sample size of 2.9"):
        sp.KaplanMeier.fit([1, 2, 3, 4], w=[1, 1, 2, 4])


_FEW_X = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
_FEW_C = np.array([0, 0, 1, 0, 0, 1])
_FEW_Z = np.array(
    [[0, 0.5], [1, -0.2], [0, 1.1], [1, 0.3], [0, -0.7], [1, 0.9]]
)
_FITTERS = {
    "KaplanMeier": lambda x, c, Z, w: sp.KaplanMeier.fit(x, c, w=w),
    "Weibull": lambda x, c, Z, w: sp.Weibull.fit(x, c, w=w),
    "WeibullPH": lambda x, c, Z, w: sp.WeibullPH.fit(x, Z, c=c, w=w),
    "CoxPH": lambda x, c, Z, w: sp.CoxPH.fit(x, Z, c=c, w=w),
}


def _effective_warnings(name, x, c, Z, w):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _FITTERS[name](x, c, Z, np.asarray(w, dtype=float))
    return [r for r in record if "effective sample size" in str(r.message)]


@pytest.mark.parametrize("name", list(_FITTERS))
def test_few_effective_units_warn_exactly_once(name):
    """audit W-G: a fit whose weights leave few effective units (here
    1.26 of 6) warns exactly once (principle 22)."""
    found = _effective_warnings(
        name, _FEW_X, _FEW_C, _FEW_Z, [1, 1, 1, 1, 1, 40]
    )
    assert len(found) == 1, [str(r.message) for r in found]
    assert "1.26" in str(found[0].message)


@pytest.mark.parametrize("name", list(_FITTERS))
def test_few_effective_units_warning_points_at_the_caller(name):
    """audit W-G: the few-effective-units warning is attributed to the
    line that called ``fit`` (its stacklevel), not to library code."""
    found = _effective_warnings(
        name, _FEW_X, _FEW_C, _FEW_Z, [1, 1, 1, 1, 1, 40]
    )
    assert found
    assert all(r.filename == __file__ for r in found), [
        r.filename for r in found
    ]


@pytest.mark.parametrize("name", list(_FITTERS))
def test_equal_weights_on_enough_units_do_not_warn(name):
    """audit W-G: equal weights on 30 rows (an effective sample size of
    30) give no few-effective-units warning. (With equal weights on the
    six rows above the effective sample size is 6, below 20, and the
    warning is right to fire.)"""
    rng = np.random.default_rng(20261030)
    x = np.round(rng.weibull(1.5, 30) * 5 + 0.1, 2)
    c = (rng.uniform(size=30) < 0.2).astype(int)
    Z = np.column_stack([rng.integers(0, 2, 30), rng.normal(size=30)])
    assert not _effective_warnings(name, x, c, Z, np.full(30, 2.5))


def test_refusals_are_value_errors():
    assert issubclass(WeightedRefusal, ValueError)


@pytest.mark.parametrize("how", ["MPP", "MOM", "MSE", "MPS"])
def test_every_method_but_mle_refuses_weights(how):
    """audit W-H: a weighted fit by probability plotting, moments, mean
    square error or product spacings refuses, naming the method and MLE."""
    data = weighted_reference_data()
    with pytest.raises(WeightedRefusal, match=f"how='{how}'") as info:
        sp.Weibull.fit(data["x"], data["c"], w=data["w"], how=how)
    assert "MLE" in str(info.value)


def test_regression_frames_carry_the_weights():
    """audit W-L: a parametric regression's ``fit_from_df(w_col=)`` gives
    the ``params`` and robust covariance of ``fit(..., w=w)``."""
    data = weighted_reference_data()
    df = pd.DataFrame(
        {
            "t": data["x"],
            "cens": data["c"],
            "z1": data["Z"][:, 0],
            "z2": data["Z"][:, 1],
            "w": data["w"],
        }
    )
    a = quietly(
        sp.WeibullPH.fit_from_df,
        df,
        x_col="t",
        c_col="cens",
        Z_cols=["z1", "z2"],
        w_col="w",
    )
    b = quietly(
        sp.WeibullPH.fit, data["x"], data["Z"], c=data["c"], w=data["w"]
    )
    assert a.weighted
    assert_allclose(a.params, b.params, rtol=1e-10)
    assert_allclose(a.covariance(), b.covariance(), rtol=1e-10)


def test_a_weighted_estimate_saved_with_its_data_keeps_its_rmst():
    """audit W-N: a weighted Kaplan-Meier saved with ``with_data=True``
    restores with the data its restricted mean's jackknife needs, and
    gives the original's ``rmst(6.0)`` (estimate, se and bounds)."""
    data = weighted_reference_data()
    model = quietly(sp.KaplanMeier.fit, data["x"], data["c"], w=data["w"])
    d = model.to_dict(with_data=True)
    restored = sp.from_dict(json.loads(json.dumps(d, allow_nan=False)))
    assert restored.weighted
    original, again = model.rmst(6.0), restored.rmst(6.0)
    for key in ("rmst", "se", "lower", "upper", "tau"):
        assert_allclose(again[key], original[key], rtol=1e-12, err_msg=key)


# -- how far a weighted fit can be below its maximum --------------------------


def _weighted_fits():
    """Fits that are proven to be the maximum, each a function of the
    weights of 40 units (a zero-inflated one of three more)."""
    rng = np.random.default_rng(20261225)
    Z = np.c_[rng.normal(size=40), rng.integers(0, 2, 40)].round(2)
    x = 10 * rng.weibull(1.8, 40) * np.exp(-0.3 * Z[:, 0]) + 0.2
    x = x.round(2)
    c = (rng.random(40) < 0.25).astype(int)
    n = rng.integers(1, 4, 40)
    tl = np.where(rng.random(40) < 0.4, 0.3 * x, 0.0).round(3)
    e = np.where(c == 1, None, np.where(rng.random(40) < 0.6, "a", "b"))
    ended, stopped = np.minimum(x, 12.0), ((c == 1) | (x > 12)).astype(int)
    ended = np.where(stopped, 40.0, ended)
    none = np.zeros((40, 0))
    zeros, more = np.r_[x, 0, 0, 0], lambda w: np.r_[w, w[:3]]
    life = sp.Distributional(sp.Weibull, covariates={"alpha": [0, 1]})
    return {
        "Weibull": lambda w: sp.Weibull.fit(x, c=c, n=n, w=w),
        "late entry": lambda w: sp.Weibull.fit(x, c=c, tl=tl, w=w),
        "one peak": lambda w: sp.LogNormal.fit(x, c=c, tl=tl, w=w),
        "limited share": lambda w: sp.Weibull.fit(
            ended, c=stopped, w=w, lfp=True
        ),
        "zeros": lambda w: sp.Weibull.fit(zeros, w=more(w), zi=True),
        "Poisson": lambda w: sp.Poisson.fit(np.ceil(x), w=w),
        "WeibullAFT": lambda w: sp.WeibullAFT.fit(x, Z, c=c, n=n, w=w),
        "ExponentialAH": lambda w: sp.ExponentialAH.fit(x, Z, c=c, w=w),
        "Distributional": lambda w: life.fit(x, Z, c=c, w=w),
        "mixture cure": lambda w: sp.WeibullMixtureCure.fit(
            ended, none, c=stopped, w=w
        ),
        "CoxPH": lambda w: sp.CoxPH.fit(x, Z, c=c, n=n, tl=tl, w=w),
        "FineGray": lambda w: sp.FineGray.fit(x, Z, e, event="a", w=w),
        "causes": lambda w: sp.CompetingRisksProportionalHazards.fit(
            x, Z, e, w=w
        ),
    }


@pytest.mark.parametrize("name", list(_weighted_fits()))
def test_the_size_of_the_weights_decides_nothing_said_of_a_fit(name):
    """Every weight times 45, or 1e6, or 1e-6, gives the same word, and a
    ``maximum_gap`` as many times as large, as ``neg_ll()`` is."""
    fit = _weighted_fits()[name]
    w = np.random.default_rng(1).uniform(0.3, 3.0, 40).round(2)
    with warnings.catch_warnings():
        # (that Fine-Gray's has few events of its cause)
        warnings.filterwarnings("ignore", message="The cause of interest")
        warnings.filterwarnings("error", message="(?i).*maximum")
        once = fit(w)
        assert once.maximum == "verified" and once.maximum_gap > 0
        for size in (45.0, 1e6, 1e-6):
            model = fit(size * w)
            assert model.maximum == "verified"
            assert model.maximum_gap == pytest.approx(
                size * once.maximum_gap, rel=1e-2
            )
            assert 0 < model.maximum_gap <= PROVEN_WITHIN * 3.0 * size
            again = sp.from_dict(model.to_dict())
            assert (again.maximum, again.maximum_gap) == (
                "verified",
                model.maximum_gap,
            )


def _above(neg_ll, t, steps=60):
    """How far ``neg_ll``, a convex function given with its first and second
    derivatives in 50 digits, is at ``t`` above its lowest value, by Newton's
    method."""
    with localcontext() as digits:
        digits.prec = 50
        first, g, H = neg_ll(t)
        value = first
        for _ in range(steps):
            # Gauss's elimination, for the step
            rows = [[*h, v] for h, v in zip(H, g)]
            for i in range(len(rows)):
                rows[i] = [v / rows[i][i] for v in rows[i]]
                for j in range(len(rows)):
                    if j != i:
                        by = rows[j][i]
                        rows[j] = [
                            a - by * b for a, b in zip(rows[j], rows[i])
                        ]
            size = Decimal(1)
            while True:
                new = [v - size * row[-1] for v, row in zip(t, rows)]
                if new[0] > 0 and neg_ll(new)[0] <= value:
                    break
                size /= 2
                if size < Decimal("1e-40"):
                    return float(first - value)
            t = new
            value, g, H = neg_ll(t)
        return float(first - value)


def _smallest_extreme(y, Z, failed, w):
    """The negative log-likelihood of ``z = b y + X d``, with ``b`` and then
    ``d``, for the law of the smallest extreme (a Gumbel's, and a Weibull's
    log age's up to a constant)."""
    rows = [[Decimal(float(v)) for v in (a, 1.0, *z)] for a, z in zip(y, Z)]
    w = [Decimal(float(v)) for v in w]

    def neg_ll(t):
        k = range(len(t))
        value, g, H = (
            Decimal(0),
            [Decimal(0)] * len(t),
            [[Decimal(0)] * len(t) for _ in t],
        )
        for row, dead, v in zip(rows, failed, w):
            z = sum((a * b for a, b in zip(row, t)), Decimal(0))
            r = z.exp()
            value += v * r
            if dead:
                value -= v * (t[0].ln() + z)
                g[0] -= v / t[0]
                H[0][0] += v / t[0] ** 2
            for i in k:
                g[i] += v * row[i] * (r - (1 if dead else 0))
                for j in k:
                    H[i][j] += v * row[i] * row[j] * r
        return value, g, H

    return neg_ll


def test_the_gap_bounds_what_neg_ll_is_short_by():
    """In 50 digits. The first sample was 2.1e-5 short of its highest
    log-likelihood, at a mean weight of 45, and said 9.7e-7: that of the
    weights scaled to a mean of 1."""
    y = [0.49992, 0.499983, 0.499913, 0.500006]
    Z = [[0.54394], [1.71341], [-0.26883], [-0.37416]]
    samples = [(y, Z, [0.1028, 46.3932, 47.7013, 84.5287])]
    rng = np.random.default_rng(7)
    for _ in range(12):
        size = int(rng.integers(4, 9))
        samples.append(
            (
                rng.normal(rng.choice([0.0, 50.0]), 1.0, size).round(3),
                rng.normal(size=(size, 1)).round(2),
                (10 ** rng.uniform(-2, 5, size)).round(4),
            )
        )
    fitter, proven = sp.Distributional(sp.Gumbel, covariates={"mu": [0]}), 0
    for y, Z, w in samples:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(y, Z, w=w)
        if model.maximum != "verified":
            continue
        proven += 1
        mu, sigma, coef = (Decimal(float(v)) for v in model.params)
        with localcontext() as digits:
            digits.prec = 50
            at = _smallest_extreme(y, Z, [True] * len(w), w)
            # (a positive coefficient shortens the life)
            t = [1 / sigma, -mu / sigma, coef / sigma]
            assert float(at(t)[0]) == pytest.approx(model.neg_ll(), rel=1e-9)
        assert 0 <= _above(at, t) <= model.maximum_gap * (1 + 1e-9)
        assert model.maximum_gap <= PROVEN_WITHIN * mean_weight(
            [1] * len(w), w
        )
    assert proven >= 10


def test_as_weighted():
    assert mean_weight([1, 3], [10.0, 50.0]) == 40.0
    assert mean_weight([1, 3], None) == 1.0
    assert as_weighted(0.5, [1, 3], [10.0, 50.0]) == 20.0
    assert as_weighted(None, [1, 3], [10.0, 50.0]) is None


@pytest.mark.parametrize(
    "fitter, fits",
    [
        (sp.BinomialRegression, ["fit_from_df"]),
        (sp.DiscreteTimeRegression, ["fit_tvc", "fit_tvc_from_df"]),
        (
            sp.DiscreteTimeCompetingRisks,
            ["fit_from_df", "fit_tvc", "fit_tvc_from_df"],
        ),
    ],
)
def test_a_fit_that_refuses_w_does_not_say_that_fit_takes_it(fitter, fits):
    # Their fit has w only to refuse it, and the others were told that it
    # took weights, or of the weights of a sampled cohort
    for name in fits:
        w = "w_col" if name.endswith("_from_df") else "w"
        text = str(refuse_unsupported_weights(fitter, name, w))
        assert f"{name} does not take weights ({w})" in text
        assert re.search("KaplanMeier.*Weibull.fit", text), text
        assert not re.search("but .* does|cohort", text), text
    assert "w" in inspect.signature(fitter.fit).parameters
    text = str(refuse_unsupported_weights(sp.CoxPH, "fit_case_cohort"))
    assert "follow from how it was drawn" in text


def test_a_recurrent_fit_refusing_weights_does_not_advise_counts():
    """In recurrent data ``n`` counts events (and is refused above 1 on an
    exact event's row), not identical units: a recurrent fitter's refusal
    of ``w`` does not send the user to ``n``, wherever the refusal is
    raised (a fit on the class, or one that takes the data first)."""
    from surpyval import recurrent

    refused = 0
    for name in dir(recurrent):
        fitter = getattr(recurrent, name)
        if name.startswith("_") or not hasattr(fitter, "fit"):
            continue
        try:
            fitter.fit([1, 2, 3, 4], i=[1, 1, 2, 2], c=[0, 1, 0, 1], w=[1] * 4)
        except Exception as error:
            if "does not take weights" in str(error):
                refused += 1
                assert "counts, n" not in str(error), name
    assert refused >= 9
