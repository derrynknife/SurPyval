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

import re
import warnings

import mpmath as mp
import numpy as np
import pytest
from scipy.stats import chi2, norm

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
    of three systems each observed to 60."""
    mp.mp.dps = 40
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
    # 1e-6 bound was 1.0133e307, where the members' search stopped.) The
    # open side says so (#1863); the finite one is silent.
    model = _fit("GoelOkumoto")
    n, exposure = 25.0, 180.0
    limit_nll = n - n * np.log(n / exposure)
    deviance = 2.0 * (limit_nll - model._neg_ll(np.asarray(model.params)))
    assert critical_value(0.01, bound) < deviance < critical_value(1e-6, bound)
    # The open side's level: above it the region stops short of the limit
    level = (
        chi2.sf(deviance, 1)
        if bound == "two-sided"
        else norm.sf(np.sqrt(deviance))
    )
    found = {}
    for alpha_ci in (0.01, 1e-6):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cb = model.remaining_faults_cb(
                60.0, alpha_ci=alpha_ci, method="lr", bound=bound
            )
        if alpha_ci == 0.01:
            assert not caught, [str(w.message) for w in caught]
        else:
            _assert_open_upper(caught, deviance, alpha_ci, bound, level)
        found[alpha_ci] = float(np.asarray(cb).reshape(-1)[-1])
    assert np.isfinite(found[0.01])
    assert found[1e-6] == np.inf


@pytest.mark.parametrize("bound", ["two-sided", "upper"])
@pytest.mark.parametrize("name", ["GoelOkumoto", "EffortClock", "ChangePoint"])
def test_faults_left_is_silent_at_ordinary_levels_and_open_at_1e6(name, bound):
    # The models whose faults left run off on their constant-rate limit:
    # at 80% to 99% the region stops short of it (the limit's deviance is
    # 16.99, 15.68 and 6.639: the change point's is just above the 0.01
    # two-sided critical value, 6.635), and the bound is finite and
    # silent; at 1e-6 it reaches it, and the open side warns (#1863).
    model = _fit(name)
    for alpha_ci in (0.2, 0.1, 0.05, 0.01):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cb = model.remaining_faults_cb(
                60.0, alpha_ci=alpha_ci, method="lr", bound=bound
            )
        assert np.all(np.isfinite(cb)), (alpha_ci, cb)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cb = model.remaining_faults_cb(
            60.0, alpha_ci=1e-6, method="lr", bound=bound
        )
    assert float(np.asarray(cb).reshape(-1)[-1]) == np.inf
    # the limit's deviance as the warning gives it: below the critical
    # value, and above the 0.01 one (so the level it names is below 0.01)
    found = re.search(
        r"deviance from the fit, ([0-9.e+-]+),", str(caught[0].message)
    )
    assert found, [str(w.message) for w in caught]
    deviance = float(found.group(1))
    assert critical_value(0.01, bound) < deviance < critical_value(1e-6, bound)
    level = (
        chi2.sf(deviance, 1)
        if bound == "two-sided"
        else norm.sf(np.sqrt(deviance))
    )
    _assert_open_upper(caught, deviance, 1e-6, bound, level)


def _assert_open_upper(caught, deviance, alpha_ci, bound, level):
    """The warnings ``caught`` are one open upper side's (#1863): a
    ``RuntimeWarning`` saying what happened (no upper end: the region
    reaches the limit, whose deviance is below the critical value, and
    ``inf`` is returned) and what to do (the level above which the bound
    is finite; ``method='wald'`` or ``method='bootstrap'``)."""
    assert caught, "the open side did not warn"
    for w in caught:
        m = str(w.message)
        assert issubclass(w.category, RuntimeWarning), (w.category, m)
        assert "has no upper end" in m, m
        assert f"deviance from the fit, {deviance:.6g}" in m, m
        assert f"critical value {critical_value(alpha_ci, bound):.4g}" in m
        assert "inf is returned" in m, m
        assert f"alpha_ci above {level:.3g} ({bound})" in m, m
        assert "method='wald'" in m and "method='bootstrap'" in m, m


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
