"""``Parametric.covariance``'s checks and offset row, and
``Parametric.log_likelihood_at``, against the likelihoods written out here
with mpmath, not with the package's own functions."""

import json
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.conformance import registry as reg
from surpyval.univariate.parametric.parametric import Parametric
from surpyval.utils.no_maximum import fit_anyway

mpmath = pytest.importorskip("mpmath")
mpf = mpmath.mpf


def _weibull_log_likelihood(rows, a, b, gamma=0.0, p=1.0, f0=0.0):
    """The log-likelihood of ``rows`` of ``(kind, times, n, window)``, a
    Weibull after an offset, with a share ``p`` that can fail and ``f0``
    failed at 0, from its definition."""
    a, b, gamma, p, f0 = (mpf(float(v)) for v in (a, b, gamma, p, f0))

    def cdf(t):
        if t == mpmath.inf:
            return mpf(1)
        y = mpf(t) - gamma
        rest = -mpmath.expm1(-((y / a) ** b)) if y > 0 else mpf(0)
        return f0 + (p - f0) * rest

    def density(t):
        if t == 0:
            return f0
        y = mpf(t) - gamma
        hazard = b / a * (y / a) ** (b - 1)
        return (p - f0) * hazard * mpmath.exp(-((y / a) ** b))

    total = mpf(0)
    for kind, times, n, window in rows:
        if kind == 0:
            mass = density(times)
        elif kind == 1:
            mass = 1 - cdf(times)
        elif kind == -1:
            mass = cdf(times)
        else:
            mass = cdf(times[1]) - cdf(times[0])
        if window is not None:
            low, high = window
            before = cdf(low) if low is not None else mpf(0)
            mass /= (cdf(high) if high is not None else mpf(1)) - before
        total += n * mpmath.log(mass)
    return float(total)


# kinds, times, counts and windows: exact, right-, left- and
# interval-censored rows, left, right and doubly truncated ones
ROWS = [
    (0, 24.0, 1, None),
    (0, 27.5, 2, None),
    (0, 31.0, 1, (22.0, None)),
    (0, 33.0, 1, (None, 45.0)),
    (0, 36.0, 1, (21.0, 50.0)),
    (0, 29.0, 1, None),
    (1, 34.0, 3, None),
    (1, 30.0, 1, (22.5, None)),
    (-1, 26.0, 2, None),
    (2, (25.0, 32.0), 2, None),
    (2, (28.0, 30.0), 1, (21.0, None)),
]


def _as_columns(rows):
    x = [t if isinstance(t, tuple) else (t, t) for _, t, _, _ in rows]
    window = [w or (None, None) for *_, w in rows]
    return dict(
        x=np.array(x),
        c=[k for k, *_ in rows],
        n=[n for _, _, n, _ in rows],
        tl=[-np.inf if w[0] is None else w[0] for w in window],
        tr=[np.inf if w[1] is None else w[1] for w in window],
    )


def _quiet(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def test_log_likelihood_at_against_the_definition():
    model = _quiet(sp.Weibull.fit, **_as_columns(ROWS), offset=True)
    sets = np.array([[10.0, 2.0], [14.0, 3.5], [8.0, 0.9]])
    offsets = np.array([15.0, 18.0, 20.0])
    want = [
        _weibull_log_likelihood(ROWS, *s, gamma=g)
        for s, g in zip(sets, offsets)
    ]
    got = model.log_likelihood_at(sets, gamma=offsets)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    # relative to the fit, one set, and one offset for all
    one = model.log_likelihood_at(sets[0], gamma=15.0, relative=True)
    assert isinstance(one, float)
    np.testing.assert_allclose(one, want[0] - model.log_likelihood)
    np.testing.assert_allclose(
        model.log_likelihood_at(sets, gamma=15.0)[0], want[0], rtol=1e-12
    )
    # after the first failure: impossible data
    assert model.log_likelihood_at(sets[0], gamma=24.5) == -np.inf


def test_log_likelihood_at_with_shares():
    rows = [(0, 0.0, 3, None)]
    rows += [(0, float(t), 1, None) for t in (2, 4, 5, 7, 9, 12)]
    rows += [(1, 30.0, 6, None)]
    model = _quiet(sp.Weibull.fit, **_as_columns(rows), lfp=True, zi=True)
    assert model.covariance_names == ["alpha", "beta", "lfp_p", "f0"]
    full = [8.0, 1.5, 0.7, 0.2]
    want = _weibull_log_likelihood(rows, 8.0, 1.5, p=0.7, f0=0.2)
    np.testing.assert_allclose(model.log_likelihood_at(full), want)
    # the distribution's parameters alone keep the model's own shares
    want = _weibull_log_likelihood(rows, 8.0, 1.5, p=model.lfp_p, f0=model.f0)
    np.testing.assert_allclose(model.log_likelihood_at(full[:2]), want)


def test_log_likelihood_at_with_weights():
    """The weights enter scaled to average 1 over the units."""
    x, w = np.array([3.0, 5.0, 8.0, 11.0]), np.array([0.5, 2.0, 1.0, 1.5])
    model = sp.Weibull.fit(x, w=w)
    want = sum(
        v / w.mean() * _weibull_log_likelihood([(0, t, 1, None)], 7.0, 1.8)
        for t, v in zip(x, w)
    )
    np.testing.assert_allclose(model.log_likelihood_at([7.0, 1.8]), want)


def _parametric_cases():
    return [
        name
        for name, case in reg.CASE_BY_NAME.items()
        if case.model_class.endswith(".Parametric")
    ]


@pytest.mark.parametrize("name", _parametric_cases())
def test_at_the_estimates_it_is_the_fits_own(name):
    """Every parametric model of the conformance suite; one with no
    likelihood refuses as ``log_likelihood`` does."""
    model = reg.fitted(reg.CASE_BY_NAME[name])
    assert isinstance(model, Parametric)
    try:
        want = model.log_likelihood
    except ValueError as refusal:
        with pytest.raises(ValueError, match=str(refusal)[:30]):
            model.log_likelihood_at(model.params)
        return
    for params in (model.params, model._estimates()):
        got = model.log_likelihood_at(params)
        np.testing.assert_allclose(got, want, rtol=1e-12)
        at_zero = model.log_likelihood_at(params, relative=True)
        assert abs(at_zero) <= 1e-12 * max(1.0, abs(want))


def test_log_likelihood_at_after_a_round_trip():
    model = sp.Weibull.fit([3.0, 5.0, 8.0, 11.0], c=[0, 0, 0, 1])
    saved = json.loads(json.dumps(model.to_dict(with_data=True)))
    back = Parametric.from_dict(saved)
    assert back.log_likelihood_at([7, 2]) == model.log_likelihood_at([7, 2])


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda m: m.log_likelihood_at([[7, 2], [-7, 2]]), "Row 1 of"),
        (lambda m: m.log_likelihood_at([7, 2, 3]), "2 entries"),
        (lambda m: m.log_likelihood_at(np.ones((1, 1, 2))), "3 dimensions"),
        (lambda m: m.log_likelihood_at([7, 2], gamma=1.0), "no gamma"),
        (lambda m: m.log_likelihood_at([[7, 2]] * 3, gamma=[1, 2]), "got 2"),
        (lambda m: m.covariance(offset=True), "needs a model fitted with"),
    ],
)
def test_refusals(call, match):
    model = sp.Weibull.fit([3.0, 5.0, 8.0, 11.0])
    with pytest.raises(ValueError, match=match):
        call(model)


def test_a_model_without_data_refuses():
    with pytest.raises(ValueError, match="fit with data"):
        sp.Weibull.from_params([10, 2]).log_likelihood_at([10, 2])


# --- the covariance --------------------------------------------------------
def _inverse_information(log_likelihood, at):
    """The inverse of minus the Hessian of ``log_likelihood`` at ``at``,
    each second derivative by mpmath in 40 digits."""
    k = len(at)
    with mpmath.workdps(40):
        point = tuple(mpf(float(v)) for v in at)
        info = mpmath.matrix(k, k)
        for i in range(k):
            for j in range(i, k):
                order = [0] * k
                order[i] += 1
                order[j] += 1
                value = -mpmath.diff(log_likelihood, point, tuple(order))
                info[i, j] = info[j, i] = value
        inverse = info**-1
        return np.array(
            [[float(inverse[i, j]) for j in range(k)] for i in range(k)]
        )


def test_covariance_with_the_offsets_row():
    """The inverse of the three-parameter Weibull's observed information,
    its log-likelihood written out here."""
    x = 20 + sp.Weibull.random(150, 10.0, 4.0, random_state=3)
    model = sp.Weibull.fit(x, offset=True)
    assert model.beta > 2

    def log_likelihood(a, b, g):
        return sum(
            mpmath.log(b / a)
            + (b - 1) * mpmath.log((mpf(t) - g) / a)
            - ((mpf(t) - g) / a) ** b
            for t in x
        )

    want = _inverse_information(log_likelihood, [*model.params, model.gamma])
    got = model.covariance(offset=True)
    np.testing.assert_allclose(got, want, rtol=2e-4)
    # the others' variances allow for the offset's uncertainty, and the
    # offset's is that of its Wald bound
    held = np.diag(model.covariance())
    assert np.all(np.diag(got)[:2] > held)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = model.param_cb("gamma", method="wald")
    half = 1.959963984540054 * np.sqrt(got[2, 2])
    np.testing.assert_allclose((high - low) / 2, half, rtol=1e-10)


def test_covariance_is_the_closed_form_of_an_exponential():
    x, c = [3.0, 5.0, 8.0, 11.0, 12.0], [0, 0, 0, 1, 1]
    model = sp.Exponential.fit(x, c=c)
    # rate 3 / 39: its variance rate^2 / 3
    np.testing.assert_allclose(model.covariance(), [[(3 / 39) ** 2 / 3]])


@pytest.mark.parametrize(
    "fit, match",
    [
        (
            lambda x: sp.Exponential.fit(x, offset=True),
            "positive at its threshold",
        ),
        (
            lambda x: sp.Weibull.fit(x, offset=True, fixed={"beta": 1.5}),
            "shape beta is above 2",
        ),
    ],
)
def test_no_offset_row_where_it_is_not_regular(fit, match):
    model = _quiet(fit, 20 + sp.Weibull.random(60, 10, 1.5, random_state=1))
    with pytest.raises(ValueError, match=match) as refused:
        model.covariance(offset=True)
    assert "covariance() gives the other parameters'" in str(refused.value)
    assert model.covariance().shape == (len(model.params),) * 2


def test_a_covariance_that_is_no_covariance_is_refused():
    """The conformance suite's Beta4, whose likelihood has no maximum: the
    inverse of its information has negative variances."""
    model = reg.fitted(reg.CASE_BY_NAME["Beta4"])
    assert model.maximum == "no finite maximum"
    for call in (model.covariance, model.standard_errors):
        with pytest.raises(ValueError, match="not positive definite"):
            call()


@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
def test_the_check_does_not_depend_on_the_unit(unit):
    """A usable covariance is given whatever the unit of time, held
    parameters' rows of 0 aside, and an indefinite one is refused."""
    x = unit * sp.Weibull.random(40, 10, 2, random_state=5)
    model = sp.Weibull.fit(x)
    assert np.all(np.isfinite(model.standard_errors()))
    held = sp.Weibull.fit(x, fixed={"beta": 2.0}).covariance()
    assert held[0, 0] > 0 and not held[1].any()
    model._covariance = np.array(model._covariance)
    model._covariance[0, 1] = model._covariance[1, 0] = 1.01 * np.sqrt(
        model._covariance[0, 0] * model._covariance[1, 1]
    )
    with pytest.raises(ValueError, match="not positive definite"):
        model.covariance()
    model._covariance[0, 0] = np.nan
    with pytest.raises(ValueError, match="no finite inverse"):
        model.covariance()


def test_a_fit_at_no_maximum_says_so_with_its_covariance():
    rng = np.random.default_rng(4)
    x = 50 + rng.exponential(5, 40)
    # (refused outright, but for a caller that asks for the fit anyway)
    with fit_anyway():
        model = _quiet(sp.Normal.fit, x, tl=50.0)
    assert model.maximum == "no finite maximum"
    for call in (model.covariance, model.standard_errors):
        with pytest.warns(UserWarning, match="not at a maximum") as said:
            call()
        assert len(said) == 1 and said[0].filename == __file__
        assert "method='lr'" in str(said[0].message)
    model.maximum = "unverified"
    with pytest.warns(UserWarning, match="did not reach a point shown"):
        model.covariance()


@pytest.mark.parametrize(
    "maximum", ["verified", "not proven", "local maximum", "unknown"]
)
def test_an_ordinary_fit_says_nothing(maximum):
    model = sp.Weibull.fit([3.0, 5.0, 8.0, 11.0])
    model.maximum = maximum
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.covariance()
        model.standard_errors()


def test_a_curvature_taken_by_steps_is_said(monkeypatch):
    """Where the exact second derivatives are ``nan`` the fit takes them
    by finite differences: close to the exact ones, and said."""
    from surpyval.univariate.parametric.fitters import mle

    x = [3.0, 5.0, 8.0, 11.0, 14.0, 20.0]
    exact = sp.Weibull.fit(x).covariance()

    def no_hessian(fun):
        return lambda u, *args: np.full((len(u), len(u)), np.nan)

    # (a direct fit has its covariance by a formula)
    monkeypatch.setattr(mle, "_without_a_search", lambda model: None)
    monkeypatch.setattr(mle, "hessian", no_hessian)
    model = _quiet(sp.Weibull.fit, x, offset=False, fixed=None)
    with pytest.warns(UserWarning, match="taken by finite differences"):
        got = model.covariance()
    np.testing.assert_allclose(got, exact, rtol=1e-4)
