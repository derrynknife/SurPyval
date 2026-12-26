"""BinomialRegression: failures out of demands with covariates.

R's ``glm`` is the reference (tests/reference/test_binomial_regression.py);
this file checks the package's own rules on it: the fit without
covariates is the binomial's, counts equal repetition, row order and a
covariate's unit and origin do not matter, aliasing, missing values,
refusals that say what to do, the bounds' consistency, the bootstrap's
seed, shapes, and saving.
"""

import itertools
import pickle
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import surpyval
import surpyval as sp
from surpyval import BinomialRegression
from surpyval.univariate.trials_maximum import separated_columns

Y = np.array([1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5])
M = np.array([120, 95, 140, 110, 80, 100, 130, 90, 150, 105, 85, 115])
TEMP = np.array([20, 25, 30, 35, 40, 45, 20, 25, 30, 35, 40, 45.0])
TYPE = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1.0])
Z = np.column_stack([TEMP, TYPE])
LINKS = ("logit", "probit", "cloglog")


@pytest.fixture(scope="module", params=LINKS)
def model(request):
    return BinomialRegression.fit(Y, M, Z, link=request.param)


# -- the fit ------------------------------------------------------------------


@pytest.mark.parametrize("link", LINKS)
def test_without_covariates_is_the_binomial_fit(link):
    model = BinomialRegression.fit(Y, M, link=link)
    p = Y.sum() / M.sum()
    assert_allclose(model.failure_probability(), p, rtol=1e-12)
    binomial = sp.Bernoulli.fit([1, 0], n=[Y.sum(), M.sum() - Y.sum()])
    assert_allclose(model.failure_probability(), binomial.params[0])
    if link == "logit":
        # var(logit p) = 1 / (N p (1 - p)), the delta method's of
        # Bernoulli's p (1 - p) / N.
        var_p = binomial.covariance()[0, 0]
        assert_allclose(
            model.covariance()[0, 0], var_p / (p * (1 - p)) ** 2, rtol=1e-10
        )


def test_counts_equal_repetition(model):
    # A row split into two of the same covariates: the same fit and
    # bounds (the likelihood's constant changes, as R's does).
    y = np.r_[Y, 0]
    m = np.r_[M, 0]
    y[0], y[-1] = 1, 0
    m[0], m[-1] = 70, 50
    split = BinomialRegression.fit(y, m, np.vstack([Z, Z[0]]), link=model.link)
    assert_allclose(split.params, model.params, rtol=1e-9)
    assert_allclose(split.covariance(), model.covariance(), rtol=1e-8)
    assert_allclose(
        split.cb([30, 1], method="lr"),
        model.cb([30, 1], method="lr"),
        rtol=1e-8,
    )


def test_row_order_does_not_matter(model):
    order = np.random.default_rng(3).permutation(Y.size)
    again = BinomialRegression.fit(
        Y[order], M[order], Z[order], link=model.link
    )
    assert_allclose(again.params, model.params, rtol=1e-10)


@pytest.mark.parametrize(
    "scale, origin", [(1e-6, 0.0), (1 / 731, 0.0), (731.0, 0.0), (1.0, 1e3)]
)
def test_covariate_scale_and_origin_do_not_matter(model, scale, origin):
    moved = np.column_stack([TEMP * scale + origin, TYPE])
    again = BinomialRegression.fit(Y, M, moved, link=model.link)
    assert_allclose(again.params[1], model.params[1] / scale, rtol=1e-8)
    assert_allclose(again.log_likelihood, model.log_likelihood, rtol=1e-12)
    new = np.array([[50.0, 1.0], [20.0, 0.0]])
    new_moved = np.column_stack([new[:, 0] * scale + origin, new[:, 1]])
    assert_allclose(
        again.failure_probability(new_moved),
        model.failure_probability(new),
        rtol=1e-8,
    )
    assert_allclose(
        again.cb(new_moved, method="lr"),
        model.cb(new, method="lr"),
        rtol=1e-7,
    )


def test_aliased_column():
    Zd = np.column_stack([TEMP, TYPE, 2 * TEMP])
    with pytest.warns(UserWarning, match=r"column\(s\) 2 of Z cannot"):
        model = BinomialRegression.fit(Y, M, Zd)
    plain = BinomialRegression.fit(Y, M, Z)
    assert np.isnan(model.params[3])
    assert model.aliased.tolist() == [2]
    assert_allclose(model.params[:3], plain.params, rtol=1e-10)
    assert np.isnan(model.standard_errors()[3])
    with pytest.warns(UserWarning, match="was not estimated"):
        assert np.all(np.isnan(model.param_cb(3)))
    assert_allclose(
        model.failure_probability([30, 1, 999]),
        plain.failure_probability([30, 1]),
    )


def test_bound_on_an_aliased_coefficient_says_so():
    """#1936: a bound on an aliased coefficient is nan by every method,
    with one warning naming it and saying what to do (it was nan with no
    warning), in the shape the method gives an estimated coefficient; a
    method the model does not offer is refused first, by name (it was
    answered nan)."""
    Zd = np.column_stack([TEMP, TYPE, 2 * TEMP])
    with pytest.warns(UserWarning, match="cannot"):
        model = BinomialRegression.fit(Y, M, Zd)
    for method in ("wald", "lr", "parametric_bootstrap"):
        kwargs = {"random_state": 0, "n_boot": 50}
        if method != "parametric_bootstrap":
            kwargs = {}
        for bound in ("two-sided", "lower", "upper"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                got = model.param_cb(
                    "coef_2", bound=bound, method=method, **kwargs
                )
                want = model.param_cb(
                    "coef_1", bound=bound, method=method, **kwargs
                )
            assert np.all(np.isnan(got))
            assert type(got) is type(want) and np.shape(got) == np.shape(want)
            texts = [str(w.message) for w in caught]
            assert len(texts) == 1, texts
            assert texts[0].startswith(
                "The coefficient 'coef_2' was not estimated"
            ), texts[0]
    with pytest.raises(ValueError, match="'method'") as refused:
        model.param_cb("coef_2", method="nonsense")
    with pytest.raises(ValueError, match="'method'") as estimated:
        model.param_cb("coef_1", method="nonsense")
    assert str(refused.value) == str(estimated.value)
    with pytest.raises(ValueError, match="bound"):
        model.param_cb("coef_2", bound="both")


def test_missing_rows_are_left_out_with_one_warning():
    y = np.r_[Y, np.nan]
    m = np.r_[M, 50]
    Zm = np.vstack([Z, [np.nan, 0]])
    Zm[0, 0] = np.nan
    with pytest.warns(UserWarning, match="2 of 13 rows"):
        model = BinomialRegression.fit(y, m, Zm)
    plain = BinomialRegression.fit(Y[1:], M[1:], Z[1:])
    assert_allclose(model.params, plain.params)
    assert np.isnan(model.failure_probability([np.nan, 1]))


def test_fit_from_df_is_fit():
    df = pd.DataFrame({"f": Y, "d": M, "temp": TEMP, "type": TYPE})
    model = BinomialRegression.fit_from_df(
        df, failures_col="f", demands_col="d", Z_cols=["temp", "type"]
    )
    assert model.parameter_names == ["intercept", "temp", "type"]
    assert_allclose(model.params, BinomialRegression.fit(Y, M, Z).params)
    new = pd.DataFrame({"type": [1.0, 0.0], "temp": [50.0, 20.0]})
    assert_allclose(
        model.failure_probability(new),
        model.failure_probability([[50, 1], [20, 0]]),
    )


# -- refusals -----------------------------------------------------------------


@pytest.mark.parametrize(
    "y, m, z, match",
    [
        ([0, 0, 0], [10, 20, 30], None, "no row has a failure.*Bernoulli"),
        ([10, 20], [10, 20], None, "every demand failed"),
        ([0, 0, 3, 5], [10, 10, 10, 10], [0, 0, 1, 1], "separate the rows"),
        ([3, 11], [10, 10], None, "failures must be whole numbers from 0"),
        ([1.5, 2], [10, 10], None, "failures must be whole numbers"),
        ([1, 2], [0, 10], None, "demands must be whole numbers of at least"),
        ([1, 2], [10, 10, 10], None, "one entry per row"),
        ([1, 2], [10, 10], [[1, 2, 3]], "Z must have one row per row"),
    ],
)
def test_refusals_say_what_to_do(y, m, z, match):
    with pytest.raises(ValueError, match=match):
        BinomialRegression.fit(y, m, z)


def test_bad_options():
    model = BinomialRegression.fit(Y, M, Z)
    with pytest.raises(ValueError, match="link must be one of"):
        BinomialRegression.fit(Y, M, Z, link="log")
    with pytest.raises(ValueError, match="'method' must be one of"):
        model.cb([30, 1], method="exact")
    with pytest.raises(ValueError, match="on must be one of"):
        model.cb([30, 1], on="Hf")
    with pytest.raises(ValueError, match="bound must be one of"):
        model.param_cb("coef_0", bound="both")
    with pytest.raises(ValueError, match="name must be one of"):
        model.param_cb("temp")
    with pytest.raises(ValueError, match="Z must have 2 column"):
        model.failure_probability([1, 2, 3])
    with pytest.raises(ValueError, match="Z is needed"):
        model.failure_probability()
    with pytest.raises(
        ValueError, match="Z_cols entry 'temp' is not a column"
    ):
        BinomialRegression.fit_from_df(
            pd.DataFrame({"failures": Y, "demands": M}), Z_cols=["temp"]
        )


# -- bounds -------------------------------------------------------------------


@pytest.mark.parametrize("method", ["wald", "lr", "parametric_bootstrap"])
def test_bounds_behave(model, method):
    new = np.array([[20.0, 0.0], [50.0, 1.0]])
    kw = (
        {"random_state": 4, "n_boot": 300}
        if method == "parametric_bootstrap"
        else {}
    )
    p = model.failure_probability(new)
    two = model.cb(new, method=method, **kw)
    assert two.shape == (2, 2)
    assert np.all((two[:, 0] < p) & (p < two[:, 1]))
    assert np.all((two > 0) & (two < 1))
    lower = model.cb(new, method=method, bound="lower", alpha_ci=0.1, **kw)
    upper = model.cb(new, method=method, bound="upper", alpha_ci=0.1, **kw)
    # A one-sided bound at 0.1 is an end of the two-sided one at 0.2.
    two_20 = model.cb(new, method=method, alpha_ci=0.2, **kw)
    assert_allclose(lower, two_20[:, 0], rtol=1e-6)
    assert_allclose(upper, two_20[:, 1], rtol=1e-6)
    wide = model.cb(new, method=method, alpha_ci=0.01, **kw)
    assert np.all(wide[:, 0] <= two[:, 0]) and np.all(wide[:, 1] >= two[:, 1])
    # Reliability over 10 demands and the linear predictor are the same
    # bounds carried through their functions.
    rel = model.cb(new, demands=10, on="reliability", method=method, **kw)
    assert_allclose(rel[:, ::-1], (1 - two) ** 10, rtol=1e-10)
    for alias, name in (
        ("R", "reliability"),
        ("sf", "reliability"),
        ("F", "failure_probability"),
        ("ff", "failure_probability"),
    ):
        assert_allclose(
            model.cb(new, on=alias, method=method, **kw),
            model.cb(new, on=name, method=method, **kw),
            rtol=0,
        )
    eta = model.cb(new, on="linear_predictor", method=method, **kw)
    assert np.all(eta[:, 0] < model.linear_predictor(new))
    coef = model.param_cb("coef_0", method=method, **kw)
    assert coef[0] < model.params[1] < coef[1]


def test_bootstrap_seeds():
    model = BinomialRegression.fit(Y, M, Z)
    a = model.cb(
        [30, 1], method="parametric_bootstrap", n_boot=50, random_state=7
    )
    b = model.cb(
        [30, 1], method="parametric_bootstrap", n_boot=50, random_state=7
    )
    assert_allclose(a, b, rtol=0)
    np.random.seed(11)
    c = model.cb([30, 1], method="parametric_bootstrap", n_boot=50)
    np.random.seed(11)
    d = model.cb([30, 1], method="parametric_bootstrap", n_boot=50)
    assert_allclose(c, d, rtol=0)


def test_bootstrap_counts_refits_with_no_finite_maximum():
    # Two failures in 400 demands: many replicates have none.
    model = BinomialRegression.fit([1, 1], [200, 200])
    with pytest.warns(UserWarning, match=r"of 200 bootstrap refits had no"):
        lo, hi = model.cb(
            method="parametric_bootstrap", n_boot=200, random_state=1
        )
    assert lo < 1e-6 < model.failure_probability() < hi


def test_wald_and_lr_agree_with_much_data():
    rng = np.random.default_rng(5)
    z = np.linspace(-1, 1, 40)
    m = np.full(40, 2000)
    y = rng.binomial(m, 1 / (1 + np.exp(-(-2 + 0.5 * z))))
    model = BinomialRegression.fit(y, m, z)
    assert_allclose(
        model.cb(0.3, method="lr"), model.cb(0.3, method="wald"), rtol=2e-3
    )


# -- shapes and saving --------------------------------------------------------


def test_shapes():
    one = BinomialRegression.fit(Y, M, TEMP)
    assert np.ndim(one.failure_probability(30)) == 0
    assert one.failure_probability([30, 40]).shape == (2,)
    assert one.failure_probability([[30], [40], [50]]).shape == (3,)
    assert one.cb(30).shape == (2,)
    assert one.cb([30, 40], bound="lower").shape == (2,)
    two = BinomialRegression.fit(Y, M, Z)
    assert np.ndim(two.failure_probability([30, 1])) == 0
    assert two.cb([[30, 1], [40, 0]]).shape == (2, 2)
    plain = BinomialRegression.fit(Y, M)
    assert np.ndim(plain.failure_probability()) == 0
    assert plain.failure_probability(demands=[1, 10]).shape == (2,)


def test_saving_round_trips(model):
    back = sp.from_json(model.to_json())
    assert back.link == model.link
    assert_allclose(back.params, model.params, rtol=0)
    assert_allclose(
        back.cb([50, 1], method="lr"), model.cb([50, 1], method="lr")
    )
    again = pickle.loads(pickle.dumps(model))
    assert_allclose(again.covariance(), model.covariance(), rtol=0)


def test_summary_and_repr(model):
    table = model.summary()
    assert list(table.index) == ["intercept", "coef_0", "coef_1"]
    assert_allclose(table["se"], model.standard_errors())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = repr(model)
    assert "Binomial Regression" in text and model.link in text


def test_weights_are_refused_naming_the_models_that_take_them():
    from surpyval.utils.weights import WeightedRefusal

    with pytest.raises(WeightedRefusal) as caught:
        sp.BinomialRegression.fit([3, 6], [100, 100], w=[1.0, 2.0])
    message = str(caught.value)
    assert message.startswith("BinomialRegression.fit does not take weights")
    assert "WeibullPH" in message
    df = pd.DataFrame({"failures": [3, 6], "demands": [100, 100], "w": [1, 2]})
    with pytest.raises(WeightedRefusal, match=r"fit_from_df .*\(w_col\)"):
        sp.BinomialRegression.fit_from_df(df, w_col="w")


def test_bootstrap_is_refused_naming_the_parametric_bootstrap():
    # (#1730, the maintainer, 12 Dec 2026) 'bootstrap' is the case
    # bootstrap everywhere, not built here; until v0.34 it named this
    # model's simulation from the fit, 'parametric_bootstrap'.
    model = BinomialRegression.fit(Y, M, Z)
    kw = {"n_boot": 50, "random_state": 7}
    for name, call in (
        ("cb", lambda how: model.cb([30, 1], method=how, **kw)),
        ("param_cb", lambda how: model.param_cb(1, method=how, **kw)),
    ):
        with pytest.raises(ValueError, match="case bootstrap") as err:
            call("bootstrap")
        assert f".{name} has no bootstrap bound" in str(err.value)
        assert "Use method='parametric_bootstrap'" in str(err.value)
        assert np.all(np.isfinite(call("parametric_bootstrap")))


# -- a one-sided likelihood-ratio bound above one half (#1832) --------------


@pytest.fixture(scope="module")
def one_sided_model():
    return BinomialRegression.fit(
        [3, 6, 11], [100, 100, 100], [10.0, 20.0, 30.0]
    )


def _lr_bound(model, what, alpha_ci, bound):
    if what == "param":
        return float(
            model.param_cb(
                "coef_0", alpha_ci=alpha_ci, bound=bound, method="lr"
            )
        )
    return float(
        model.cb(
            30.0,
            demands=10,
            on=what,
            alpha_ci=alpha_ci,
            bound=bound,
            method="lr",
        )
    )


@pytest.mark.parametrize(
    "what", ["param", "reliability", "failure_probability", "linear_predictor"]
)
@pytest.mark.filterwarnings("ignore:alpha_ci is the significance level")
@pytest.mark.parametrize("alpha_ci", [0.8, 0.95])
def test_issue_1832_lr_one_sided_above_half_is_the_other_side(
    one_sided_model, what, alpha_ci
):
    # The signed root of the deviance reaches z(1 - alpha_ci), negative
    # above one half: the lower bound at 0.8 is the upper at 0.2.
    m = one_sided_model
    assert_allclose(
        _lr_bound(m, what, alpha_ci, "lower"),
        _lr_bound(m, what, 1 - alpha_ci, "upper"),
        rtol=1e-12,
    )
    assert_allclose(
        _lr_bound(m, what, alpha_ci, "upper"),
        _lr_bound(m, what, 1 - alpha_ci, "lower"),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "what, alpha_ci, expected",
    [
        # Pinned before the fix of #1832: unchanged at or below one half.
        ("param", 0.05, (0.01910652309713743, 0.12298760552939861)),
        ("param", 0.2, (0.04285370894584569, 0.09563749609461646)),
        ("reliability", 0.05, (0.16211287146887066, 0.4949105199007496)),
        ("reliability", 0.2, (0.2278478086143661, 0.40206899137738517)),
    ],
)
def test_issue_1832_lr_one_sided_at_or_below_half_unchanged(
    one_sided_model, what, alpha_ci, expected
):
    got = [
        _lr_bound(one_sided_model, what, alpha_ci, b)
        for b in ("lower", "upper")
    ]
    assert_allclose(got, expected, rtol=1e-9)


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
def test_the_maximum_is_proven_and_what_separates_is_named(link):
    """The fit is proven to be the maximum. Of three covariates the one
    whose rows without it had no failures is named, in a refusal of its own
    kind."""
    from surpyval.utils.no_maximum import NoFiniteMaximumError

    rng = np.random.default_rng(3)
    Z = rng.normal(size=(12, 3)).round(2)
    Z[:, 1] = np.arange(12) % 2
    m = np.full(12, 40)
    y = rng.binomial(m, 0.2) + 1
    model = surpyval.BinomialRegression.fit(y, m, Z, link=link)
    assert model.maximum == "verified" and 0 <= model.maximum_gap < 1e-12
    back = surpyval.from_dict(model.to_dict())
    assert back.maximum == "verified"
    y[Z[:, 1] == 1] = 0
    with pytest.raises(NoFiniteMaximumError, match="covariate.s. 'coef_1' "):
        surpyval.BinomialRegression.fit(y, m, Z, link=link)


# -- a separation is proven, or not said --------------------------------------


def _one_each(z, y, link="logit"):
    return BinomialRegression.fit(y, np.ones(len(y)), z, link=link)


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("overlap", [1e-6, 1e-8, 1e-9, 1e-12])
def test_rows_that_overlap_by_a_hair_have_a_maximum(overlap, link):
    """The dose without a failure is above one that failed, by less than a
    linear programme can tell: 1e-9 of it was refused as separated. With
    ``p = P(failure)`` the best slope ``b`` has ``b`` times the overlap
    small, so the two rows at 2 are as likely as one with a failure in
    two."""
    dose = [0, 1, 2 + overlap, 2, 3, 4]
    model = _one_each(dose, [0, 0, 0, 1, 1, 1], link)
    assert 5 < model.params[1] < 40
    assert_allclose(model.log_likelihood, -2 * np.log(2), atol=1e-4)
    assert_allclose(model.failure_probability([2.0]), 0.5, atol=1e-4)


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("gap", [0.0, 1e-12, 1e-9, 1e-6, 1.0])
def test_separated_rows_are_refused_however_small_the_gap(gap, link):
    dose = [0, 1, 2, 2 + gap, 3, 4]
    with pytest.raises(ValueError, match="separate the rows"):
        _one_each(dose, [0, 0, 0, 1, 1, 1], link)


@pytest.mark.parametrize("hair", [0.0, 1e-9])
def test_a_combination_that_is_no_round_number_separates(hair):
    """``z1 + z2 / 3`` is 1 at two failures and at a success between them,
    and tells the others apart; neither column does alone. With the success
    past the failures by 1e-9 there is a maximum."""
    z = np.array([[1, 0], [0, 3], [2, -3], [0, 0], [3, -9], [2, 0], [0, 9.0]])
    y = np.array([0, 1, 1, 0, 0, 1, 1])
    for k in range(2):
        assert np.isfinite(_one_each(z[:, k], y).params).all()
    z[0, 0] += hair
    if hair:
        model = _one_each(z, y)
        assert_allclose(model.params[2] / model.params[1], 1 / 3, rtol=0.2)
        return
    for less in (0.0, 1e-9):
        z[0, 0] -= less
        with pytest.raises(ValueError, match="separate the rows"):
            _one_each(z, y)


def _null(rows, k):
    """The direction that the ``rows`` do not move, or ``None`` where they
    leave none or more than one, in fractions."""
    M, pivots = [list(r) for r in rows], []
    for j in range(k):
        r = len(pivots)
        at = next((i for i in range(r, len(M)) if M[i][j]), None)
        if at is None:
            continue
        M[r], M[at] = M[at], M[r]
        M[r] = [v / M[r][j] for v in M[r]]
        for i in range(len(M)):
            if i != r:
                M[i] = [a - M[i][j] * b for a, b in zip(M[i], M[r])]
        pivots.append(j)
    free = [j for j in range(k) if j not in pivots]
    if len(free) != 1:
        return None
    d = [Fraction(int(j == free[0])) for j in range(k)]
    for i, j in enumerate(pivots):
        d[j] = -M[i][free[0]]
    return d


def _exactly_separated(y, m, Z):
    """Albert and Anderson's condition, tried on every extreme direction."""
    X = [[Fraction(1), *(Fraction(repr(float(v))) for v in z)] for z in Z]
    sides = [1 if a == 0 else -1 if a == b else 0 for a, b in zip(y, m)]
    for rows in itertools.combinations(X, len(X[0]) - 1):
        d = _null(rows, len(X[0]))
        if d is None:
            continue
        moves = [sum(a * b for a, b in zip(x, d)) for x in X]
        for way in (1, -1):
            if any(moves) and all(
                v == 0 if s == 0 else v * way * s <= 0
                for v, s in zip(moves, sides)
            ):
                return True
    return False


def test_no_sample_is_called_wrongly():
    """400 small samples whose rows tie, or nearly do: exactly those that
    are separated are said to be."""
    called, there = [], []
    for seed in range(400):
        rng = np.random.default_rng([20261225, 51, seed])
        n, p = int(rng.integers(4, 9)), int(rng.integers(1, 4))
        hair = rng.integers(-2, 3, (n, p)) * (rng.random((n, p)) < 0.4)
        Z = rng.integers(0, 4, (n, p)) + 10.0 ** -rng.integers(7, 13) * hair
        Z = np.round(Z, 13)
        X = np.c_[np.ones(n), np.round(Z)]
        if np.linalg.matrix_rank(X) <= p:
            continue
        m = rng.integers(1, 3, n)
        score = Z @ (rng.integers(-2, 3, p) + rng.choice([0, 1 / 3], p))
        y = np.where(score > np.median(score), m, 0)
        y = np.where(rng.random(n) < 0.2, rng.integers(0, m + 1), y)
        if not y.any() or np.all(y == m):
            continue
        found = separated_columns(y * 1.0, m * 1.0, Z, np.zeros(n))
        called.append(found is not None)
        there.append(_exactly_separated(y, m, Z))
    called, there = np.array(called), np.array(there)
    assert min(there.sum(), (~there).sum()) > 50
    np.testing.assert_array_equal(called, there)


@pytest.mark.parametrize(
    "y, z",
    [
        ([0, 1, 1, 0, 1, 0], [[2, -1], [2, -1 + 2e-16]] + [[3, -2]] * 4),
        (
            [0, 1, 1, 0, 1, 1],
            [[1, 0], [3, -2], [2, -1], [0, 1], [3, -2 + 4e-16], [0, 1]],
        ),
    ],
)
def test_a_separation_by_the_last_digit_is_found(y, z):
    """Rows on the line ``z1 + z2 = 1`` but for one, a hair above it, that
    failed: the sum separates them. What a direction raises was summed in
    doubles, which lost the hair."""
    y, m, z = np.array(y, dtype=float), np.ones(6), np.array(z, dtype=float)
    assert _exactly_separated(y, m, z)
    assert separated_columns(y, m, z, np.zeros(6)).tolist() == [0, 1]
