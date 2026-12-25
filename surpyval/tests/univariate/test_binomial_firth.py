"""``BinomialRegression.fit(..., firth=True)``: Firth's penalised likelihood,
against its defining equations, closed forms, a direct search and exact
coverage."""

import warnings
from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, gammaln, xlogy
from scipy.stats import binom, chi2, norm

import surpyval
from surpyval import BinomialRegression
from surpyval.univariate.trial_firth import log_weight_slopes

LINKS = ("logit", "probit", "cloglog")

# Failures separated by the last covariate: no maximum-likelihood fit
SEPARATED = (
    [0, 0, 0, 3, 5, 2, 0, 4],
    [10, 12, 8, 10, 14, 9, 11, 10],
    np.array(
        [
            [1.0, 0],
            [2.5, 0],
            [3.0, 0],
            [1.5, 1],
            [2.0, 1],
            [0.5, 1],
            [4.0, 0],
            [3.5, 1],
        ]
    ),
)
OVERLAPPING = (
    [1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5],
    [12, 9, 14, 11, 8, 10, 13, 9, 15, 10, 8, 11],
    np.column_stack([[20, 25, 30, 35, 40, 45] * 2, [0] * 6 + [1] * 6]),
)
# One demand a row, on which the penalised likelihood has two maxima
TWO_MAXIMA = (
    [0, 1, 0, 0, 1, 0, 0, 1],
    [
        [0.8, 1.0],
        [-1.1, 0.9],
        [-0.2, -0.2],
        [1.1, -0.4],
        [-1.3, -0.5],
        [-1.2, -1.8],
        [-0.1, 0.4],
        [-2.2, 0.0],
    ],
)
DATA = {"separated": SEPARATED, "overlapping": OVERLAPPING}


def _chances(link, eta):
    """The chance of a failure, of a survival, and the first one's slope."""
    if link == "logit":
        p, q = expit(eta), expit(-eta)
        return p, q, p * q
    if link == "probit":
        return norm.cdf(eta), norm.sf(eta), norm.pdf(eta)
    s = np.exp(eta)
    return -np.expm1(-s), np.exp(-s), s * np.exp(-s)


def _penalised(link, b, y, m, X):
    """The penalised log-likelihood written out: the binomial's, and half
    the log determinant of the Fisher information."""
    p, q, slope = _chances(link, X @ b)
    logdet = np.linalg.slogdet(X.T @ ((m * slope**2 / (p * q))[:, None] * X))
    chosen = gammaln(m + 1) - gammaln(y + 1) - gammaln(m - y + 1)
    row = chosen + xlogy(y, p) + xlogy(m - y, q)
    return float(np.sum(row) + logdet[1] / 2)


def _rows(data):
    y, m, Z = data
    X = np.column_stack([np.ones(len(y)), Z])
    return np.array(y, float), np.array(m, float), X


@pytest.mark.parametrize("name", DATA)
def test_heinze_and_schempers_score_is_zero(name):
    # sum (y - m p + h (1/2 - p)) x = 0, h the diagonal of the hat matrix
    # W^1/2 X (X'WX)^-1 X' W^1/2, from its QR factors
    y, m, X = _rows(DATA[name])
    model = BinomialRegression.fit(*DATA[name], firth=True)
    p = expit(X @ model.params)
    root = np.sqrt(m * p * (1 - p))[:, None] * X
    h = np.sum(np.linalg.qr(root)[0] ** 2, axis=1)
    assert h.sum() == pytest.approx(X.shape[1])
    terms = (y - m * p + h * (0.5 - p))[:, None] * X
    assert np.all(np.abs(terms.sum(0)) < 1e-9 * np.abs(terms).sum(0))


@pytest.mark.parametrize("link", LINKS)
def test_the_slopes_of_the_log_weight(link):
    # w = p'^2 / (p (1 - p)), in 40 digits
    mp = pytest.importorskip("mpmath")

    def log_weight(eta):
        if link == "logit":
            p = 1 / (1 + mp.exp(-eta))
            slope = p * (1 - p)
        elif link == "probit":
            p, slope = mp.ncdf(eta), mp.npdf(eta)
        else:
            p = 1 - mp.exp(-mp.exp(eta))
            slope = mp.exp(eta - mp.exp(eta))
        return mp.log(slope**2 / (p * (1 - p)))

    at = np.array([-9.0, -3.0, -0.4, 0.0, 0.8, 2.0])
    first, second = log_weight_slopes(link, at)
    with mp.workdps(40):
        for i, eta in enumerate(at):
            slopes = [
                float(mp.diff(log_weight, mp.mpf(eta), k)) for k in (1, 2)
            ]
            assert first[i] == pytest.approx(slopes[0], abs=1e-10)
            assert second[i] == pytest.approx(slopes[1], abs=1e-10)


@pytest.mark.parametrize("a, b", [(0, 4), (3, 5), (0, 0), (10, 0), (10, 12)])
def test_a_two_by_two_table_adds_a_half_to_each_cell(a, b):
    model = BinomialRegression.fit([a, b], [10, 12], [0, 1], firth=True)
    odds = [(a + 0.5) / (10.5 - a), (b + 0.5) / (12.5 - b)]
    np.testing.assert_allclose(
        model.params, [np.log(odds[0]), np.log(odds[1] / odds[0])], atol=1e-10
    )
    # the information of a table is that of its cells, at the estimates
    cells = np.array([a + 0.5, 10.5 - a, b + 0.5, 12.5 - b])
    p = np.array([cells[0] / 11, cells[2] / 13])
    parts = 1 / (np.array([10, 12]) * p * (1 - p))
    np.testing.assert_allclose(
        model.standard_errors(), np.sqrt([parts[0], parts.sum()]), rtol=1e-9
    )


def test_without_covariates_a_half_is_added_to_each_count():
    for y in ([0, 0, 0], [1, 0, 3], [5, 7, 9]):
        model = BinomialRegression.fit(y, [5, 7, 9], firth=True)
        assert model.failure_probability() == pytest.approx(
            (sum(y) + 0.5) / 22, abs=1e-12
        )


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("name", DATA)
def test_a_direct_search_finds_the_same(name, link):
    y, m, X = _rows(DATA[name])
    model = BinomialRegression.fit(*DATA[name], link=link, firth=True)
    # (the columns scaled, for the search)
    scale = np.abs(X).max(0)
    found = minimize(
        lambda b: -_penalised(link, b, y, m, X / scale),
        np.zeros(X.shape[1]),
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 5000},
    )
    np.testing.assert_allclose(model.params * scale, found.x, atol=1e-4)
    at = _penalised(link, model.params, y, m, X)
    assert model.penalised_log_likelihood == pytest.approx(at, abs=1e-6)
    assert model.maximum == "not proven"
    assert model.maximum_gap is None


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("name", DATA)
def test_lr_bounds_are_the_penalised_profile(name, link):
    # at each bound on a coefficient the best penalised likelihood with it
    # held there, by a direct search, is chi2 / 2 below the best
    y, m, X = _rows(DATA[name])
    model = BinomialRegression.fit(*DATA[name], link=link, firth=True)
    top = _penalised(link, model.params, y, m, X)
    bounds = model.param_cb(2, method="lr")
    assert np.all(np.isfinite(bounds))
    assert bounds[0] < model.params[2] < bounds[1]
    scale = np.array([1.0, np.abs(X[:, 1]).max()])
    for end in bounds:
        held = minimize(
            lambda u: -_penalised(link, np.r_[u / scale, end], y, m, X),
            model.params[:2] * scale,
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 5000},
        )
        assert 2 * (top + held.fun) == pytest.approx(
            chi2.ppf(0.95, 1), abs=1e-4
        )


@pytest.mark.parametrize("link", LINKS)
def test_every_bound_is_finite_where_the_likelihood_has_no_maximum(link):
    with pytest.raises(ValueError, match="firth=True"):
        BinomialRegression.fit(*SEPARATED, link=link)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = BinomialRegression.fit(*SEPARATED, link=link, firth=True)
        for kw in (
            {"method": "wald"},
            {"method": "lr"},
            {
                "method": "parametric_bootstrap",
                "n_boot": 60,
                "random_state": 1,
                "alpha_ci": 0.2,
            },
        ):
            lo, hi = model.cb([2.0, 0], **kw)
            assert 0 < lo < hi < 1
            assert np.all(np.isfinite(model.param_cb(2, **kw)))


@pytest.mark.parametrize("y", [[0, 0, 0], [9, 9, 9]])
def test_no_failures_or_nothing_else(y):
    with pytest.raises(ValueError, match="firth=True"):
        BinomialRegression.fit(y, [9, 9, 9], [1.0, 2.0, 4.0])
    model = BinomialRegression.fit(y, [9, 9, 9], [1.0, 2.0, 4.0], firth=True)
    assert np.all(np.isfinite(model.params))
    p = model.failure_probability([1.0, 2.0, 4.0])
    assert np.all((p > 0) & (p < 1))
    lo, hi = model.cb(2.0, method="lr")
    assert 0 < lo < hi < 1


@pytest.mark.parametrize("name", DATA)
def test_what_does_not_matter(name):
    y, m, Z = (np.array(v, dtype=float) for v in DATA[name])
    model = BinomialRegression.fit(y, m, Z, firth=True)
    # one row a demand
    single = np.concatenate(
        [np.arange(b) < a for a, b in zip(y, m, strict=True)]
    ).astype(float)
    apart = BinomialRegression.fit(
        single,
        np.ones(single.size),
        np.repeat(Z, m.astype(int), 0),
        firth=True,
    )
    np.testing.assert_allclose(apart.params, model.params, rtol=1e-8)
    # the covariates' units and origins, and which outcome is the failure
    moved = BinomialRegression.fit(y, m, 5 + Z * [100, 0.01], firth=True)
    np.testing.assert_allclose(
        moved.params[1:] * [100, 0.01], model.params[1:], rtol=1e-8
    )
    np.testing.assert_allclose(
        moved.param_cb(2, method="lr") * 0.01,
        model.param_cb(2, method="lr"),
        rtol=1e-7,
    )
    turned = BinomialRegression.fit(m - y, m, Z, firth=True)
    np.testing.assert_allclose(turned.params, -model.params, rtol=1e-8)


def test_much_data_and_maximum_likelihood_agree():
    y, m, Z = OVERLAPPING
    y, m = np.array(y) * 10_000, np.array(m) * 10_000
    plain = BinomialRegression.fit(y, m, Z)
    firth = BinomialRegression.fit(y, m, Z, firth=True)
    np.testing.assert_allclose(firth.params, plain.params, rtol=1e-4)
    assert not np.array_equal(firth.params, plain.params)
    assert plain.maximum == "verified" and not plain.firth


def test_the_higher_of_two_maxima():
    # Random starts find none higher than the fit's.
    y, Z = TWO_MAXIMA
    model = BinomialRegression.fit(
        y, np.ones(len(y)), Z, link="cloglog", firth=True
    )
    penalised = model._penalised
    top = penalised.value(model._bs)
    rng = np.random.default_rng(1)
    found = [
        penalised.maximise(model._bs + 3 * rng.normal(size=model._bs.size))
        for _ in range(40)
    ]
    tops = [value for _, value, converged in found if converged]
    assert max(tops) <= top + 1e-8
    assert min(tops) < top - 0.01


def test_a_maximum_far_out_along_the_separation():
    # Covariates that separate the failures together: near 0 the penalised
    # likelihood has a maximum of its own, 22 below the one far out, along
    # the way that the likelihood runs off. (A search from starts near 0
    # stopped there.)
    y = [0, 91, 3, 334, 0, 0, 1, 17]
    m = [7, 203, 89, 340, 2, 1, 1066, 17]
    Z = [
        [-0.23, 0.0, 0.64, -0.2],
        [-0.56, -0.64, -0.75, 2.1],
        [0.2, -0.18, 0.48, -0.01],
        [-1.24, 0.2, 1.01, -0.14],
        [-0.75, 1.36, -0.29, 0.49],
        [0.46, -0.05, -1.55, -1.15],
        [0.02, -0.18, 1.0, -1.28],
        [0.47, -1.35, -0.05, -0.85],
    ]
    model = BinomialRegression.fit(y, m, Z, firth=True)
    penalised = model._penalised
    near = penalised.maximise(np.zeros(5))
    assert near[2]
    assert penalised.value(model._bs) > near[1] + 20
    assert model.deviance < 10  # and it fits, on 3 degrees of freedom
    y, m, X = _rows((y, m, Z))
    assert _penalised("logit", model.params, y, m, X) == pytest.approx(
        model.penalised_log_likelihood, abs=1e-6
    )


def test_exact_coverage_of_small_tables():
    # Every pair of failures of 10 and 12 demands: the chance that the
    # bounds hold the truth is a sum, not a simulation.
    held = {}
    for a, b in product(range(11), range(13)):
        model = BinomialRegression.fit([a, b], [10, 12], [0, 1], firth=True)
        held[a, b] = model.param_cb(1, method="lr"), model.cb(0, method="lr")
    for p, q in ((0.05, 0.05), (0.05, 0.3), (0.2, 0.5), (0.5, 0.5)):
        truth = np.log(q / (1 - q)) - np.log(p / (1 - p))
        covered = np.zeros(2)
        for (a, b), (slope, first) in held.items():
            chance = binom.pmf(a, 10, p) * binom.pmf(b, 12, q)
            covered += chance * np.array(
                [
                    slope[0] <= truth <= slope[1],
                    first[0] <= p <= first[1],
                ]
            )
        # (counts so small take few values: a bound is above or below 95%)
        assert covered[0] > 0.94 and covered[1] > 0.91, (p, q, covered)


def test_no_information_criteria():
    model = BinomialRegression.fit(*SEPARATED, firth=True)
    for name in ("aic", "bic"):
        with pytest.raises(ValueError, match="param_cb.*lr"):
            getattr(model, name)()
    assert model.neg_ll() == -model.log_likelihood
    assert model.penalised_log_likelihood != model.log_likelihood
    plain = BinomialRegression.fit(*OVERLAPPING)
    assert plain.penalised_log_likelihood is None


def test_it_says_that_it_is_firths():
    text = repr(BinomialRegression.fit(*SEPARATED, firth=True))
    assert "Firth's penalised likelihood" in text
    assert "Firth" not in repr(BinomialRegression.fit(*OVERLAPPING))


@pytest.mark.parametrize("link", LINKS)
def test_saving(link):
    model = BinomialRegression.fit(*SEPARATED, link=link, firth=True)
    saved = model.to_dict()
    assert saved["firth"] is True and saved["schema"] == 8
    back = surpyval.from_dict(saved)
    assert back.firth and back.maximum == model.maximum
    for method in ("wald", "lr"):
        np.testing.assert_allclose(
            back.param_cb(2, method=method), model.param_cb(2, method=method)
        )
    plain = BinomialRegression.fit(*OVERLAPPING, link=link).to_dict()
    assert "firth" not in plain and plain["schema"] < 8


def test_an_aliased_column_and_a_frame():
    import pandas as pd

    y, m, Z = SEPARATED
    frame = pd.DataFrame({"y": y, "m": m, "a": Z[:, 0], "b": Z[:, 1]})
    frame["twice"] = 2 * frame["b"]
    options = {"failures_col": "y", "demands_col": "m", "firth": True}
    model = BinomialRegression.fit_from_df(frame, Z_cols=["a", "b"], **options)
    direct = BinomialRegression.fit(y, m, Z, firth=True)
    np.testing.assert_array_equal(model.params, direct.params)
    with pytest.warns(UserWarning, match="aliased"):
        both = BinomialRegression.fit_from_df(
            frame, Z_cols=["a", "b", "twice"], **options
        )
    np.testing.assert_allclose(both.params[:3], direct.params, rtol=1e-9)
    assert np.isnan(both.params[3])


def test_firth_is_a_flag():
    with pytest.raises(ValueError, match="firth must be True"):
        BinomialRegression.fit(*OVERLAPPING, firth="logit")
