"""Likelihood-ratio bounds of the growth models at extreme levels (#1864).

A bound on a function of the parameters is the extreme of the function
over the likelihood-ratio region. A Goel-Okumoto region runs out, as ``b
-> 0`` with ``a b`` held, along a valley to the model's limit, a constant
rate (a homogeneous Poisson process, rate ``c = a b``); where that limit
is inside the region, the extreme of the intensity is the limit's own
bound at the critical value (``PathLimit``, a ``LimitFit`` of the
recurrent models' region). The search had stopped on the region's
boundary where the intensity was still rising along it, with no warning:
the two-sided upper bound on ``iif(50)`` at ``alpha_ci = 9e-11`` was
0.29468, below the 0.30435 at ``1e-9``.

The reference here is the limit's bound in closed form: the rate ``c``
with ``2 (n_ll(c) - n_ll_hat) = crit``, ``n_ll(c) = c S - n log c`` for
``n`` failures over a total exposure ``S``, which is

    c = (n / S) * -W_{-1}(-(S / n) exp(-K / n)),  K = n_ll_hat + crit / 2,

the ``-1`` branch of Lambert's W (Corless et al. 1996), worked in mpmath
at 40 digits from the fit's own negative log-likelihood and the package's
critical value, so it is the same on every platform. Between the fit and
the limit the bound at ``1e-6`` is a point of the region inside the
valley, which only the ladder's monotonicity checks.

Every growth model's intensity, cumulative intensity and MTBF bounds are
then checked to move outward as the level shrinks, ``1e-6`` to ``1e-12``.
"""

import warnings

import numpy as np
import pytest

from surpyval._likelihood_ratio.search import critical_value
from surpyval.tests.conformance import registry as reg

LADDER = (1e-6, 1e-8, 1e-9, 1.1e-10, 1e-10, 9e-11, 1e-11, 1e-12)
#: The levels at which the Goel-Okumoto fixture's limit (its deviance
#: from the fit is 16.985) decides the upper bound on ``iif(50)``.
AT_THE_LIMIT = LADDER[1:]


def _fit(name):
    case = reg.CASE_BY_NAME[name]
    return case.fit(case.data())


def _limit_upper(model, alpha_ci, bound):
    """The constant-rate limit's upper bound on its rate, in closed form
    (the module's docstring), for the Goel-Okumoto fixture: 25 failures
    of three systems each observed to 60. (mpmath is a test extra, not
    a dependency: the installed suite runs without it, and these tests
    are skipped there.)"""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(40):
        n, exposure = mp.mpf(25), mp.mpf(180)
        nll_hat = mp.mpf(float(model._neg_ll(np.asarray(model.params))))
        K = nll_hat + mp.mpf(critical_value(alpha_ci, bound)) / 2
        w = mp.lambertw(-(exposure / n) * mp.exp(-K / n), -1).real
        return float(-w * n / exposure)


def test_the_fixture_is_the_one_the_reference_is_worked_for():
    case = reg.CASE_BY_NAME["GoelOkumoto"]
    data = case.data()
    failures = np.asarray(data["c"]) == 0
    assert failures.sum() == 25
    assert np.asarray(data["x"])[~failures].tolist() == [60.0] * 3


@pytest.mark.parametrize("alpha_ci", AT_THE_LIMIT)
@pytest.mark.parametrize("bound", ["two-sided", "upper"])
def test_goel_okumoto_intensity_bound_is_the_limits(alpha_ci, bound):
    model = _fit("GoelOkumoto")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        iif = np.asarray(
            model.iif_cb([50.0], alpha_ci=alpha_ci, method="lr", bound=bound)
        ).reshape(-1)[-1]
    assert iif == pytest.approx(_limit_upper(model, alpha_ci, bound), rel=1e-9)


@pytest.mark.parametrize("alpha_ci", AT_THE_LIMIT)
def test_goel_okumoto_mtbf_bound_is_the_limits(alpha_ci):
    # (one side of a two-sided bound, the reciprocal of the intensity's)
    model = _fit("GoelOkumoto")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mtbf = np.asarray(
            model.mtbf_cb([50.0], alpha_ci=alpha_ci, method="lr")
        ).reshape(-1)[0]
    reference = 1.0 / _limit_upper(model, alpha_ci, "two-sided")
    assert mtbf == pytest.approx(reference, rel=1e-9)


#: The members' greatest ``iif(50)`` over the region at ``1e-6``, worked
#: in mpmath at 40 digits from the Goel-Okumoto likelihood written out
#: (``n log(a b) - b sum(t) - a sum(1 - e^{-b T})``): at each ``b`` the
#: region's interval in ``a`` (the likelihood is concave in ``a``) has its
#: upper end solved, where the intensity is greatest, and that maximised
#: over ``log b`` (a grid of 201 points on [-12, -2], then golden
#: sections). At this level the limit is inside the region (deviance
#: 16.985) but its own bound is lower, so the bound is the members' (it
#: was 0.21661350 one-sided on ``dev``, a point of the valley short of
#: it, with no warning).
MEMBERS_AT_1E6 = {"upper": 0.216614505607924, "two-sided": 0.225721490086727}


@pytest.mark.parametrize("bound", ["upper", "two-sided"])
def test_goel_okumoto_intensity_bound_at_1e6_is_the_members_extreme(bound):
    model = _fit("GoelOkumoto")
    reference = MEMBERS_AT_1E6[bound]
    assert _limit_upper(model, 1e-6, bound) < reference
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        iif = np.asarray(
            model.iif_cb([50.0], alpha_ci=1e-6, method="lr", bound=bound)
        ).reshape(-1)[-1]
    # (the reference's maximum is the exact likelihood's; the fit's is 5e-9
    # of deviance from it, which moves the bound by about 1e-9 of itself)
    assert iif == pytest.approx(reference, rel=1e-8)


@pytest.mark.parametrize("bound", ["two-sided", "upper"])
def test_goel_okumoto_faults_left_run_off_where_the_limit_is_inside(bound):
    # The constant rate's least negative log-likelihood is n - n log(n /
    # S), at c = n / S (25 failures over an exposure of 180): its
    # deviance from the fit is below the critical value at 1e-6 and above
    # it at 0.01. Where it is inside, the region holds members as near
    # the limit as any, along b -> 0 with a b held near c, and their
    # faults left, (c / b) e^{-b T}, run off to infinity; where it is
    # not, the bound is finite. (Without the limit as a candidate the
    # 1e-6 bound was 1.0133e307, where the members' search stopped.)
    model = _fit("GoelOkumoto")
    n, exposure = 25.0, 180.0
    limit_nll = n - n * np.log(n / exposure)
    deviance = 2.0 * (limit_nll - model._neg_ll(np.asarray(model.params)))
    assert critical_value(0.01, bound) < deviance < critical_value(1e-6, bound)
    found = {}
    for alpha_ci in (0.01, 1e-6):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cb = model.remaining_faults_cb(
                60.0, alpha_ci=alpha_ci, method="lr", bound=bound
            )
        found[alpha_ci] = float(np.asarray(cb).reshape(-1)[-1])
    assert np.isfinite(found[0.01])
    assert found[1e-6] == np.inf


def _ladder(name, function, bound):
    """The bounds (rows of ``[lower, upper]``, or one side) on
    ``function(50)`` across ``LADDER``, each from a fit of its own, and
    the levels whose call warned."""
    rows, warned = [], []
    for alpha_ci in LADDER:
        model = _fit(name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cb = getattr(model, function + "_cb")(
                [50.0], alpha_ci=alpha_ci, method="lr", bound=bound
            )
        rows.append(np.asarray(cb, dtype=float).reshape(-1))
        if any("likelihood-ratio" in str(w.message) for w in caught):
            warned.append(alpha_ci)
    return np.array(rows), warned


GROWTH = (
    "GoelOkumoto",
    "YamadaDelayedS",
    "InflectionS",
    "MusaOkumoto",
    "RayleighDefects",
    "EffortClock",
    "ChangePoint",
    "CoxLewis",
    "CrowAMSAA",
    "Duane",
)


@pytest.mark.parametrize("function", ["iif", "cif", "mtbf"])
@pytest.mark.parametrize("name", GROWTH)
def test_growth_bounds_move_out_as_the_level_shrinks(name, function):
    rows, warned = _ladder(name, function, "two-sided")
    assert not warned
    assert np.all(np.isfinite(rows[:, 0]))
    lower, upper = rows[:, 0], rows[:, 1]
    # (to the searches' tolerance, 1e-9 of the bound)
    assert np.all(np.diff(lower) <= 1e-9 * lower[1:]), lower
    assert np.all(np.diff(upper) >= -1e-9 * upper[1:]), upper


@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_goel_okumoto_one_sided_bounds_move_out(bound):
    for function in ("iif", "mtbf"):
        rows, warned = _ladder("GoelOkumoto", function, bound)
        assert not warned
        side = rows[:, 0] if bound == "upper" else -rows[:, 0]
        assert np.all(np.diff(side) >= -1e-9 * np.abs(side[1:])), side


#: The most lines of the package's code fitting a growth model's limit
#: may run (``surpyval.tests._work``): four times the most measured, the
#: YamadaDelayedS's 141,454 (ChangePoint 133,738, EffortClock 53,492,
#: the others about 20,000). Its Nelder-Mead had run to its 20,000
#: iterations on the rounding of the likelihood at members 1e-16 from the
#: limit, three times over (about 120,000 likelihoods, 30 to 110 s), at
#: every level and whether or not the limit is in the region (#1879).
LIMIT_FIT_LINES = 600_000


@pytest.mark.parametrize("name", GROWTH[:7])
def test_the_limit_is_fitted_within_its_budget(name):
    from surpyval.recurrent.parametric._bounds import lr_region
    from surpyval.tests._work import counted_work

    region = lr_region(_fit(name))
    with counted_work(max_lines=LIMIT_FIT_LINES):
        fits = region._lr_limit_fits()
    assert len(fits) == 1


def test_a_limit_whose_likelihood_overflows_has_no_wald_scale():
    # A member computed in Python floats that overflows beside the
    # limit's fit (``float ** 2``) leaves the limit without a Wald scale,
    # which its searches go on without; it is not dropped by an
    # OverflowError out of the Hessian (#1879's CI run: an overflow in a
    # likelihood raised through a bound).
    from surpyval.recurrent.parametric._bounds import PathLimit

    limit = object.__new__(PathLimit)

    def neg_ll(lim):
        return float(np.asarray(lim, float)[0]) ** 1000

    limit.neg_ll = neg_ll
    assert limit._covariance(np.array([2.0])) is None


@pytest.mark.parametrize("call", ["iif_cb", "param_cb"])
def test_a_limit_fit_stopped_at_its_cap_warns(call, monkeypatch):
    # Starved (one iteration a run), the limit's fit stops short of its
    # least negative log-likelihood; a bound that takes the limit as a
    # candidate then says so, never a silent number (principle 13).
    from surpyval.recurrent.parametric import _bounds

    monkeypatch.setattr(_bounds, "_LIMIT_MAXITER", 1)
    model = _fit("GoelOkumoto")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if call == "iif_cb":
            value = model.iif_cb([50.0], alpha_ci=0.05, method="lr")
        else:
            value = model.param_cb("b", alpha_ci=0.05, method="lr")
    said = [
        str(w.message) for w in caught if "stopped after" in str(w.message)
    ]
    assert said, [str(w.message) for w in caught]
    assert "iterations each" in said[0] and "method='wald'" in said[0]
    assert np.all(np.isfinite(np.asarray(value, float)) | np.isnan(value))


def test_a_settled_limit_fit_does_not_warn():
    model = _fit("GoelOkumoto")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.iif_cb([50.0], alpha_ci=0.05, method="lr")


def _change_point_expected_events_upper(model, crit):
    """The upper end of the profile-likelihood interval of the expected
    events in ``(60, 80]`` of the ``ChangePoint`` fixture, independently
    of the likelihood-ratio searches: the expected events are ``a`` times
    ``g(b, r) = G(80) - G(60)`` (the Goel-Okumoto mean on the change-point
    clock), so at a value ``v`` the profile is the model's negative
    log-likelihood at ``a = v / g`` minimised over ``(log b, r)`` by
    Nelder-Mead, walked out from the fit (each value's minimum the next
    one's start) and its first crossing of ``crit`` solved by ``brentq``."""
    from scipy.optimize import brentq, minimize

    p = np.asarray(model.params, dtype=float)
    nll_hat = float(model._neg_ll(p))
    dist = model.dist

    def g(b, r):
        q = np.array([1.0, b, r])
        return float(
            dist.cif(np.array([80.0]), *q)[0]
            - dist.cif(np.array([60.0]), *q)[0]
        )

    def profile(v, start):
        def nll(z):
            gg = g(np.exp(z[0]), z[1])
            if not gg > 0:
                return np.inf
            return float(model._neg_ll(np.array([v / gg, np.exp(z[0]), z[1]])))

        best = None
        for s in (
            start,
            [start[0] - 1.0, start[1]],
            [start[0] + 1.0, start[1]],
        ):
            res = minimize(
                nll,
                s,
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
            )
            if best is None or res.fun < best.fun:
                best = res
        return 2.0 * (best.fun - nll_hat), list(best.x)

    v_hat = p[0] * g(p[1], p[2])
    start = [np.log(p[1]), p[2]]
    grid = np.linspace(v_hat, 1.6, 13)
    starts, below = {}, v_hat
    for v in grid:
        d, start = profile(v, start)
        starts[v] = start
        if d >= crit:
            return brentq(
                lambda w: profile(w, starts[below])[0] - crit,
                below,
                v,
                xtol=1e-12,
            )
        below = v
    raise AssertionError("the profile did not cross crit by 1.6")


def test_change_point_expected_events_99_upper_is_the_profile_crossing():
    # #1922: on dev the 99% upper bound on the expected events in
    # (60, 80] was 1.175126, 21% short of the region's extreme and
    # unwarned; the band search with its checks reaches the profile's
    # first crossing, 1.4927655.
    from scipy.stats import chi2

    model = _fit("ChangePoint")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cb = model.expected_events_cb(60, 80, method="lr", alpha_ci=0.01)
    reference = _change_point_expected_events_upper(
        model, float(chi2.ppf(0.99, 1))
    )
    assert reference == pytest.approx(1.4927655, rel=1e-6)
    assert float(cb[1]) == pytest.approx(reference, rel=1e-6)


def test_a_release_time_at_its_floor_is_checked():
    # The release time is never before the end of the test (40 for the
    # EffortClock fixture), so it is flat there: its 80% one-sided lower
    # bound is 40, a point of the region where psi does not move to the
    # probes' resolution, and checked, not warned (the review of #1895).
    model = _fit("EffortClock")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = model.release_time_cb(
            5.0, 10.0, 180.0, method="lr", alpha_ci=0.2, bound="lower"
        )
    assert float(lower) == pytest.approx(40.0, rel=1e-12)
