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


def test_centred_normal_bound_at_row_0_brackets_its_mean(centred):
    # NormalAH has a mean at row 0 (7.392); its bound was [-5.0e14,
    # 5.0e14] asked with the other rows and [nan, nan] alone.
    model = centred["NormalAH"]
    got, _ = _cb(model, ROWS)
    mean = model.mean(ROWS[0])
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
        ("NormalAH", [2]),
        ("WeibullAH", [2]),
        ("GammaAH", [2]),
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
# row [0, 1.8] on the centred GumbelAH and LogisticAH that is 0.0195 and
# 0.0134; at row [0, 1] it is -0.0128, -0.0255 and -0.0151 (Gumbel,
# Logistic, Normal), where the hazard is negative past 0 too.
RMST = "use rmst_cb(tau, Z)"
PH = "fit a proportional hazards model (e.g. {}PH)"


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
