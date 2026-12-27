"""The Wald bound on the mean of an additive hazards model fitted with
``center=True`` (#1957).

On a baseline on the whole line (Gumbel, Logistic, Normal) a centred
fit's Wald ``mean_cb`` read each mean as ``int_0^inf S dt`` alone, which
is not the model's mean there: the bound was ``[nan, nan]`` or of width
1e15 at rows with a mean, finite and negative at rows without one, and a
row's bound depended on the rows asked with it. Each mean is now
:meth:`mean`'s, of the model at the parameters with its baseline at the
fit's centre, as the uncentred bound already read it.

On every additive hazards baseline, a row whose mean is not defined at
the estimate (``mean()`` is ``nan``: ``h_0(x) + beta'(Z - center)``
turns negative somewhere, so the model is no distribution there) has a
``nan`` bound, said in one warning (principle 13), as the bootstrap
bound does (#1939).

The reference is the delta method worked out here: the mean by direct
quadrature of ``t f(t)`` with ``f = (h_0 + b) exp(-H)``, from scipy's
baseline, its gradient by central differences, and the fit's
covariance.
"""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtri

import surpyval as sp
from surpyval.univariate.regression import _prediction

# The conformance registry's additive hazards fixture, written out.
X = [2.669, 3.021, 7.214, 6.186, 1.931, 2.893, 7.15, 6.086, 16.977, 2.701,
     7.052, 6.03, 14.778, 2.41, 6.9, 5.988, 14.092, 1.948, 6.664, 5.943,
     13.779, 1.059, 6.311, 5.878, 13.614, 12.799, 5.781, 5.777, 13.511,
     11.882]  # fmt: skip
C = [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1,
     0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0]  # fmt: skip
N = [1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]  # fmt: skip
Z = np.column_stack([np.arange(30) % 2, np.round(np.linspace(2, 0, 30), 3)])
ROWS = np.array([[0.0, 1.8], [1.0, 1.5], [0.0, 1.0]])

# The baselines in surpyval's parametrisation (Gumbel is the smallest
# extreme value distribution).
BASE = {
    "GumbelAH": lambda p: stats.gumbel_l(loc=p[0], scale=p[1]),
    "LogisticAH": lambda p: stats.logistic(loc=p[0], scale=p[1]),
    "NormalAH": lambda p: stats.norm(loc=p[0], scale=p[1]),
}
WHOLE_LINE = sorted(BASE)
NOT_DEFINED = "the mean is not defined at the estimate"


@pytest.fixture(scope="module")
def centred():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            name: getattr(sp, name).fit(x=X, Z=Z, c=C, n=N, center=True)
            for name in WHOLE_LINE + ["WeibullAH", "GammaAH", "LogNormalAH"]
        }


def _mean(name, params, b):
    """The mean life where ``beta'(z - center)`` is ``b``, by quadrature
    of ``t f(t)`` from where the cumulative hazard reaches 0; ``nan``
    where ``b < 0`` (the hazard turns negative before 0)."""
    if b < 0:
        return np.nan
    d = BASE[name](params[:2])

    def H(t):
        return b * t - d.logsf(t)

    def tf(t):
        # t (h_0 + b) exp(-H), written without 0 / 0 in the tails
        return t * (np.exp(d.logpdf(t) - b * t) + b * np.exp(-H(t)))

    lo = -1.0
    while H(lo) > 0:
        lo *= 2
    start = brentq(H, lo, 0.0, xtol=1e-14, rtol=1e-15)
    edges = [start, 0.0, 5.0, 10.0, 20.0, 40.0, np.inf]
    with np.errstate(over="ignore"):
        return sum(
            quad(tf, a, e, epsabs=1e-13, epsrel=1e-12, limit=500)[0]
            for a, e in zip(edges[:-1], edges[1:])
        )


def _wald(name, model, z):
    """The two-sided 95% delta-method interval on the mean at ``z``."""
    p = np.asarray(model.params, dtype=float)
    dz = np.asarray(z, dtype=float) - np.asarray(model.center, dtype=float)

    def mean_at(q):
        return _mean(name, q, float(np.dot(q[2:], dz)))

    grad = np.empty(p.size)
    for i in range(p.size):
        h = 1e-5 * max(1.0, abs(p[i]))
        up, down = p.copy(), p.copy()
        up[i] += h
        down[i] -= h
        grad[i] = (mean_at(up) - mean_at(down)) / (2 * h)
    m = mean_at(p)
    se = np.sqrt(grad @ model.covariance() @ grad)
    return m, m + ndtri(0.975) * se * np.array([-1.0, 1.0])


def _row_with(model, effect):
    """The row ``[0, z]`` at which ``beta'(Z - center)`` is ``effect``."""
    b, mid = np.asarray(model.params[2:]), np.asarray(model.center)
    return np.array([0.0, mid[1] + (effect + b[0] * mid[0]) / b[1]])


def _cb(model, rows, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = np.asarray(model.mean_cb(rows, **kwargs), dtype=float)
    said = [str(w.message) for w in caught if NOT_DEFINED in str(w.message)]
    return got, said


@pytest.mark.parametrize("name", WHOLE_LINE)
def test_centred_wald_mean_bound_is_the_delta_method(name, centred):
    # Row [1, 1.5] has a mean on each of the three fits; before #1957 its
    # bound was [nan, nan], silently.
    model = centred[name]
    z = ROWS[1]
    m, want = _wald(name, model, z)
    np.testing.assert_allclose(m, model.mean(z), rtol=1e-9)
    got, said = _cb(model, z)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    assert got[0] < model.mean(z) < got[1]
    assert said == []


def test_centred_normal_bound_just_inside_brackets_its_mean(centred):
    # NormalAH has a mean where the effect is just above 0 (5.56e-4, as it
    # was at row 0 before #2190 moved the fit); the bound there was
    # [-5.0e14, 5.0e14] asked with the other rows and [nan, nan] alone.
    model = centred["NormalAH"]
    row = _row_with(model, 5.56e-4)
    got, _ = _cb(model, np.vstack([row, ROWS[1:]]))
    mean = model.mean(row)
    assert np.isfinite(mean)
    assert got[0, 0] < mean < got[0, 1]
    assert got[0, 1] - got[0, 0] < 10.0


@pytest.mark.parametrize("name", WHOLE_LINE)
def test_a_rows_bound_does_not_depend_on_the_other_rows(name, centred):
    model = centred[name]
    together, _ = _cb(model, ROWS)
    for i, row in enumerate(ROWS):
        alone, _ = _cb(model, row)
        np.testing.assert_array_equal(alone, together[i])


@pytest.mark.parametrize(
    "name, rows",
    [
        ("GumbelAH", [0, 2]),
        ("LogisticAH", [0, 2]),
        ("NormalAH", [0, 2]),
        ("WeibullAH", [0, 2]),
        ("GammaAH", [0, 2]),
        ("LogNormalAH", [2]),
    ],
)
def test_a_row_with_no_mean_has_a_nan_bound_said_in_a_warning(
    name, rows, centred
):
    # A row with a missing covariate is nan too, but it is no row whose
    # mean is undefined: it is not counted.
    asked = np.vstack([ROWS, [[np.nan, 1.0]]])
    model = centred[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        undefined = np.isnan(model.mean(asked))
    assert np.flatnonzero(undefined).tolist() == rows + [3]
    for bound in ("two-sided", "lower"):
        got, said = _cb(model, asked, bound=bound)
        assert np.all(np.isnan(got[undefined]))
        assert np.all(np.isfinite(got[~undefined]))
        assert len(said) == 1, said
        assert said[0].startswith(
            f"mean_cb(method='wald'): {NOT_DEFINED} at {len(rows)} of the 4 "
            "covariate rows"
        )
        assert "beta'(Z - center)" in said[0]


# The restricted mean needs no part of the life before 0, so it serves
# where the hazard h_0 + beta'(Z - center) is negative before 0 alone:
# h_0(0) + beta'(Z - center) >= 0 (the whole-line hazards increase). At
# row [0, 1.8] on the centred GumbelAH and LogisticAH that is 0.0190 and
# 0.0143; at row [0, 1] it is -0.0130, -0.0235 and -0.0202 (Gumbel,
# Logistic, Normal), where the hazard is negative past 0 too.
RMST = "use rmst_cb(tau, Z)"
PH = "fit a proportional hazards model ({}PH)"


@pytest.mark.parametrize(
    "name, asked, names_rmst",
    [
        ("GumbelAH", [[0.0, 1.8]], True),
        ("LogisticAH", [[0.0, 1.8]], True),
        ("GumbelAH", [[0.0, 1.0]], False),
        ("LogisticAH", [[0.0, 1.0]], False),
        ("NormalAH", [[0.0, 1.0]], False),
        # every row counted must have its negative part before 0
        ("GumbelAH", [[0.0, 1.8], [0.0, 1.0]], False),
        ("WeibullAH", [[0.0, 1.0]], False),
    ],
)
def test_the_warning_names_rmst_cb_only_where_it_serves(
    name, asked, names_rmst, centred
):
    model = centred[name]
    params = model._eval_params()
    rows_c = np.asarray(asked) - model.center
    h_at_0 = model.model.hf(0.0, rows_c, *params)
    if name in WHOLE_LINE:
        assert bool(np.all(h_at_0 >= 0)) == names_rmst
    _, said = _cb(model, np.asarray(asked))
    assert len(said) == 1, said
    base = name[:-2]
    if names_rmst:
        assert RMST in said[0] and "PH" not in said[0]
    else:
        assert PH.format(base) in said[0] and "rmst_cb" not in said[0]


@pytest.mark.parametrize("name", WHOLE_LINE + ["WeibullAH"])
def test_uncentred_bounds_with_a_mean_everywhere_say_nothing(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(x=X, Z=Z, c=C, n=N)
    got, said = _cb(model, ROWS)
    assert np.all(np.isfinite(got)) and said == []


# A Wald bound that reaches parameters where the mean is not defined
# (#1973, the maintainer, 21 Dec 2026). The mean exists while q = inf h_0
# + beta'(Z - center) >= 0 (inf h_0 is 0, or the exponential's rate); a
# warning says where the interval of q at the level and side asked goes
# below 0. At the NormalAH centred row where q = 5.56e-4, its standard
# error is far larger (about 0.03), and the mean's upper bound
# (cov(q, m) < 0) pairs with its lower side.
EDGE = "the bound reaches parameters where the mean is not defined"


def _edge(model, rows, bound="two-sided"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = np.asarray(model.mean_cb(rows, bound=bound), dtype=float)
    return got, [str(w.message) for w in caught if EDGE in str(w.message)]


def _fit(name, center=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(x=X, Z=Z, c=C, n=N, center=center)


@pytest.mark.parametrize("bound", ["two-sided", "upper"])
def test_a_bound_past_where_the_mean_exists_warns(bound, centred):
    model = centred["NormalAH"]
    got, said = _edge(model, _row_with(model, 5.56e-4), bound)
    assert np.all(np.isfinite(got))
    assert said == [
        "mean_cb(method='wald'): at 1 of the 1 covariate rows the bound "
        "reaches parameters where the mean is not defined (the {} of "
        "beta'(Z - center) at this level goes below 0, where the additive "
        "hazard h_0(x) + beta'(Z - center) turns negative); there it "
        "extends the mean's linear approximation past where the mean "
        "exists, and its coverage is not known: treat it as approximate, "
        "or fit a proportional hazards model (NormalPH).".format(
            "interval" if bound == "two-sided" else "one-sided interval"
        )
    ]


def test_a_bound_inside_where_the_mean_exists_is_quiet(centred):
    # GumbelAH centred [1, 1.5]: q = 0.0507, far from 0 at its se.
    got, said = _edge(centred["GumbelAH"], ROWS[1])
    assert np.all(np.isfinite(got)) and said == []
    # NormalAH centred [1, 1.5]: the two-sided interval of q reaches
    # -0.0029, the one-sided one only 0.0064, so only two-sided warns.
    assert len(_edge(centred["NormalAH"], ROWS[1])[1]) == 1
    assert _edge(centred["NormalAH"], ROWS[1], "upper")[1] == []


@pytest.mark.parametrize(
    "row, bound, warns",
    [
        ([0.0, 1.8], "upper", True),
        ([0.0, 1.8], "lower", False),
        # cov(q, m) > 0 here: the mean's lower bound pairs with q's lower
        # side
        ([0.0, 0.1], "upper", False),
        ([0.0, 0.1], "lower", True),
    ],
)
def test_a_one_sided_bound_is_checked_on_its_own_side(row, bound, warns):
    got, said = _edge(_fit("NormalAH"), row, bound)
    assert np.isfinite(got)
    assert len(said) == int(warns), said
    if warns:
        assert "one-sided interval of beta'Z" in said[0]


def test_the_exponentials_limit_is_its_rate():
    # The exponential's mean exists while failure_rate + beta'Z >= 0. At
    # [0, 1.8] the interval of beta'Z alone goes below 0 but that of
    # failure_rate + beta'Z does not; at [0, 0.1] it does.
    model = _fit("ExponentialAH")
    assert _edge(model, [0.0, 1.8])[1] == []
    got, said = _edge(model, [[0.0, 1.8], [0.0, 0.1]])
    assert np.all(np.isfinite(got)) and len(said) == 1
    assert said[0].startswith(
        "mean_cb(method='wald'): at 1 of the 2 covariate rows"
    )
    assert "the interval of failure_rate + beta'Z at this level" in said[0]
    assert "(ExponentialPH)" in said[0]


def test_nan_rows_warned_rows_and_plain_rows_each_said_once(centred):
    # GumbelAH centred: [0, 1.8] has no mean, the bound at [1, 0.7]
    # reaches past where it exists, [1, 1.5] is plain.
    asked = np.array([[0.0, 1.8], [1.0, 0.7], [1.0, 1.5]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = np.asarray(centred["GumbelAH"].mean_cb(asked), dtype=float)
    said = [str(w.message) for w in caught]
    assert np.all(np.isnan(got[0])) and np.all(np.isfinite(got[1:]))
    assert len(said) == 2, said
    assert sum(NOT_DEFINED in s and "at 1 of the 3" in s for s in said) == 1
    assert sum(EDGE in s and "at 1 of the 3" in s for s in said) == 1


# Every additive hazards baseline is checked or warned. The baseline is
# read by its class: AH(Gauss) is the Normal model and AH(Galton) the
# LogNormal one under other names.
def _fit_ah(dist):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.AH(getattr(sp, dist)).fit(x=X, Z=Z, c=C, n=N)


@pytest.mark.parametrize(
    "alias, family", [("Gauss", "Normal"), ("Galton", "LogNormal")]
)
def test_a_baseline_under_another_name_is_checked_as_its_family(alias, family):
    rows = np.asarray(
        [[0.0, 1.8], [1.0, 1.5], [0.0, 1.0], [0.0, 0.1], [1.0, 0.0]]
    )
    got, said = _edge(_fit_ah(alias), rows)
    want, said_family = _edge(_fit_ah(family), rows)
    np.testing.assert_array_equal(got, want)
    assert said == said_family and len(said) == 1
    assert f"({family}PH)" in said[0]


# An end of the support where each baseline's hazard is 0 (or tends to
# it), and how many of the fixture's 8 rows its interval of beta'Z goes
# below 0 at.
ZERO_FLOOR = {
    "Weibull": (1e-12, 5),
    "LogNormal": (1e-12, 5),
    "Normal": (-1e3, 5),
    "Gumbel": (-1e3, 4),
    "Logistic": (-1e3, 5),
    "GumbelLEV": (-1e3, 5),
    # x / sigma^2
    "Rayleigh": (1e-12, 8),
    # behaves as beta / x at infinity
    "LogLogistic": (1e12, 6),
    "InverseGaussian": (1e-12, 5),
    "BirnbaumSaunders": (1e-12, 5),
}


def test_every_zero_floor_baseline_is_tested():
    assert set(ZERO_FLOOR) == set(_prediction._ZERO_FLOOR)


@pytest.mark.parametrize("dist", sorted(ZERO_FLOOR))
def test_a_baseline_whose_least_hazard_is_0_is_checked_against_0(dist):
    end, count = ZERO_FLOOR[dist]
    model = _fit_ah(dist)
    assert model._hazard_floor(np.asarray(model.params))[0] == "zero"
    params = np.asarray(model.params)[: model.k_dist]
    with np.errstate(all="ignore"):
        assert 0 <= model.distribution.hf(end, *params) < 1e-9
    rows = np.asarray(
        [[0.0, 1.8], [1.0, 1.5], [0.0, 1.0], [1.0, 0.7],
         [0.0, 0.1], [1.0, 0.0], [0.0, 0.6], [1.0, 1.2]]
    )  # fmt: skip
    got, said = _edge(model, rows)
    assert np.all(np.isfinite(got)) and len(said) == 1
    assert said[0].startswith(
        f"mean_cb(method='wald'): at {count} of the 8 covariate rows"
    )
    assert "the interval of beta'Z at this level" in said[0]
    # The PH model of the family, or of the PH factory (#1992)
    named = f"{dist}PH" if hasattr(sp, f"{dist}PH") else f"PH({dist})"
    assert said[0].endswith(f"a proportional hazards model ({named}).")


INCREASING = ["Gumbel", "GumbelLEV", "Logistic", "Normal"]


def test_every_increasing_whole_line_baseline_is_tested():
    assert INCREASING == sorted(_prediction._INCREASING_WHOLE_LINE)


@pytest.mark.parametrize("dist", INCREASING)
def test_an_increasing_whole_line_baseline_names_rmst_cb(dist):
    # beta'Z = -h_0(0) / 2: negative before 0 alone; -3 h_0(0): past 0.
    model = _fit_ah(dist)
    h = float(model.model.hf(0.0, np.zeros((1, 2)), *model.params)[0])
    for b, serves in ((-0.5 * h, True), (-3.0 * h, False)):
        _, said = _cb(model, [0.0, b / model.params[3]])
        assert len(said) == 1
        assert (RMST in said[0]) == serves


def test_a_gompertz_baseline_is_checked_against_its_rate():
    # The Gompertz hazard rate exp(shape x), with shape >= 0 here, is
    # least at 0: q = rate + beta'Z, the rate's uncertainty included.
    model = _fit_ah("Gompertz")
    assert model.params[0] >= 0
    rows = np.asarray([[0.0, 1.8], [1.0, 1.5], [1.0, 0.0]])
    got, said = _edge(model, rows)
    assert np.all(np.isfinite(got)) and len(said) == 1
    assert "the interval of rate (the hazard at 0) + beta'Z" in said[0]
    assert said[0].endswith("a proportional hazards model (PH(Gompertz)).")


def test_a_baseline_whose_least_hazard_is_not_known_says_so():
    model = _fit_ah("GeneralizedGamma")
    assert model._hazard_floor(np.asarray(model.params))[0] == "unknown"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = np.asarray(model.mean_cb(ROWS), dtype=float)
    said = [str(w.message) for w in caught if "mean_cb" in str(w.message)]
    assert np.all(np.isfinite(got)) and len(said) == 1
    assert said[0] == (
        "mean_cb(method='wald'): at 3 of the 3 covariate rows, whether the "
        "bound reaches parameters where the mean is not defined (where the "
        "additive hazard h_0(x) + beta'Z turns negative) was not checked: "
        "the least value of the GeneralizedGamma baseline's hazard is not "
        "known here. Where it does, the bound extends the mean's linear "
        "approximation past where the mean exists and its coverage is not "
        "known: treat it as approximate, or fit a proportional hazards "
        "model (PH(GeneralizedGamma))."
    )


def test_a_gamma_with_shape_below_1_is_checked_against_its_rate():
    # Its hazard falls to the rate: the mean exists while rate + beta'Z
    # >= 0.
    rng = np.random.default_rng(1)
    z = np.repeat([0.0, 1.0], 40)
    x = rng.gamma(0.6, 1 / 0.3, 80) * np.where(z == 1, 0.8, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.GammaAH.fit(x=x, Z=z.reshape(-1, 1))
    assert model.params[0] < 1
    assert _edge(model, [0.0])[1] == []
    got, said = _edge(model, [-0.5])
    assert np.isfinite(got).all() and len(said) == 1
    assert "the interval of the rate (beta) + beta'Z at this level" in said[0]
