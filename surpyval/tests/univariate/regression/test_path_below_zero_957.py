"""#957: on a baseline defined below 0 (Normal, Gumbel, Logistic) a
CovariatePath is integrated below 0 too: back to each time asked about
before 0, and, for proportional hazards and odds, back to -inf."""

import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp
from surpyval import CovariatePath, StepSchedule
from surpyval.univariate.regression import tvc_path


def _fit(name):
    rng = np.random.default_rng(1)
    Z = rng.binomial(1, 0.5, (300, 1)).astype(float)
    x = rng.normal(3, 2, 300) - 0.8 * Z[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(x, Z)


def _sine(u):
    return 0.5 + 0.5 * np.sin(np.asarray(u, dtype=float) / 2)


SINE = CovariatePath.from_callable(_sine)
TIMES = np.array([-2.0, 0.0, 1.5, 4.0])


def _hazard(m, u, z):
    return float(np.ravel(m.hf(np.array([u]), [z]))[0])


def _quad(f, a, b):
    return quad(f, a, b, epsabs=0, epsrel=1e-12, limit=500)[0]


@pytest.mark.parametrize("name", ["NormalPH", "LogisticPO", "GumbelPH"])
def test_ph_and_po_integrate_a_formula_from_minus_inf(name):
    m = _fit(name)
    ref = [
        np.exp(-_quad(lambda u: _hazard(m, u, _sine(u)), -np.inf, t))
        for t in TIMES
    ]
    np.testing.assert_allclose(m.sf_tvc(TIMES, SINE), ref, rtol=1e-10)


def test_additive_hazards_integrate_back_to_a_time_before_zero():
    m = _fit("NormalAH")
    H0 = float(np.ravel(m.Hf(np.array([0.0]), [0.0]))[0])
    ref = [
        np.exp(-(H0 + _quad(lambda u: _hazard(m, u, _sine(u)), 0, t)))
        for t in TIMES
    ]
    np.testing.assert_allclose(m.sf_tvc(TIMES, SINE), ref, rtol=1e-10)


def test_aft_ages_back_to_a_time_before_zero():
    m = _fit("NormalAFT")
    params, center = m._eval_params(), m.center

    def rate(u):
        z = m._centred(np.array([[_sine(u)]]), center)
        return float(m._tvc_rate(z, params)[0])

    psi = np.array([_quad(rate, 0, t) for t in TIMES])
    ref = np.exp(-m._aft_H0(psi))
    np.testing.assert_allclose(m.sf_tvc(TIMES, SINE), ref, rtol=1e-10)


@pytest.mark.parametrize(
    "name", ["NormalPH", "LogisticPO", "NormalAH", "NormalAFT"]
)
def test_given_an_age_before_zero(name):
    m = _fit(name)
    x = np.array([-0.5, 1.0, 3.0])
    np.testing.assert_allclose(
        m.sf_tvc(x, SINE, given=-1.0),
        m.sf_tvc(x, SINE) / m.sf_tvc(-1.0, SINE),
        rtol=1e-9,
    )


@pytest.mark.parametrize("name", ["NormalPH", "NormalAFT", "NormalAH"])
def test_a_constant_formula_gives_cb(name):
    m = _fit(name)
    flat = CovariatePath.from_callable(lambda u: 0 * np.asarray(u) + 1.0)
    np.testing.assert_allclose(
        m.cb_tvc(TIMES, flat), m.cb(TIMES, [1.0]), rtol=1e-6
    )


@pytest.mark.parametrize("name", ["NormalPH", "LogisticPO", "NormalAFT"])
def test_the_mean_along_a_formula(name):
    m = _fit(name)

    def sf(t):
        return float(m.sf_tvc([t], SINE)[0])

    ref = _quad(sf, 0, np.inf) - _quad(lambda t: 1 - sf(t), -np.inf, 0)
    np.testing.assert_allclose(m.mean_tvc(SINE), ref, rtol=1e-8)


def test_a_path_through_points_starts_at_its_first_point():
    late = CovariatePath.from_points([-3, 5], [0.0, 1.0])
    aft = _fit("NormalAFT")
    assert np.isfinite(aft.sf_tvc([-2.0, 1.0], late)).all()
    with pytest.raises(ValueError, match="starts at -3"):
        aft.sf_tvc([-4.0], late)
    ph = _fit("NormalPH")
    with pytest.raises(ValueError, match="back to -inf"):
        ph.sf_tvc([1.0], late)
    # Given an age at or after its start, it is enough.
    assert np.isfinite(ph.sf_tvc([1.0], late, given=-2.0)).all()


def test_a_hazard_that_does_not_die_away_going_back_is_refused():
    m = _fit("LogisticPH")
    beta, sigma = m.params[-1], m.params[1]
    k = np.sign(beta) * 3 / (abs(beta) * sigma)
    grows = CovariatePath.from_callable(lambda u: -k * np.asarray(u))
    with pytest.raises(ValueError, match="does not die away"):
        m.sf_tvc([1.0], grows)


def test_a_schedule_and_its_path_agree_before_zero():
    m = _fit("NormalPH")
    steps = StepSchedule.from_changepoints(
        [-np.inf, -2.0, 1.0], [[1.0], [0.0], [1.0]]
    )
    jumps = CovariatePath.from_callable(
        lambda u: np.where(
            (np.asarray(u) > -2) & (np.asarray(u) <= 1), 0.0, 1.0
        ),
        breakpoints=[-2.0, 1.0],
    )
    np.testing.assert_allclose(
        m.sf_tvc(TIMES, jumps), m.sf_tvc(TIMES, steps), rtol=1e-10
    )


# #1664: a periodic path whose period is short against the time over which
# the hazard dies away going back from 0. The integral from -inf is taken
# one period at a time; it used to lay every period's breakpoints out to
# the baseline's time scale (about 5 GiB for the first case below).


def _long_baseline():
    # A Normal baseline on a time scale of about 10^6 hours.
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (300, 1))
    x = rng.normal(1e6, 2e5, 300) - 1e5 * Z[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.NormalPH.fit(x, Z)


def _fast_steps(period, at):
    # 0 for the first ``at`` of each period, 1 for the rest.
    return CovariatePath.from_points(
        [0, at, at, period], [0.0, 0.0, 1.0, 1.0], period=period
    )


def _steps_closed_form(m, period, at):
    # H(0) along _fast_steps from -inf: per period the exact increments of
    # H(u | z) at the constant covariate, summed over every period while
    # the hazard counts. The pieces at 1 telescope to H(0 | 1).
    def H(u, z):
        return np.ravel(m.Hf(u, [z]))

    at0 = H(np.zeros(1), 1.0)[0]
    total, n, block = 0.0, 0, 2 * 10**6
    while True:
        starts = -(np.arange(n, n + block, dtype=float) + 1) * period
        total += np.sum(
            (H(starts + at, 0.0) - H(starts, 0.0))
            - (H(starts + at, 1.0) - H(starts, 1.0))
        )
        n += block
        if H(starts[-1:], 1.0)[0] < 1e-17 * at0:
            return at0 + total


def _by_every_period(m, path, span):
    # The hazard integrated from -span to 0 by the panel quadrature on
    # every period's breakpoints, 10^5 periods at a time to keep within
    # the panel limit.
    from surpyval.univariate.regression.tvc_path import (
        integrate_panels,
        mirrored,
    )

    period = path.period
    pattern = np.unique(np.concatenate([[0.0, period], mirrored(path)._knots]))
    base = m._path_panel_terms(path)

    def terms(a, b):
        return base(-b, -a)

    total, n = 0.0, int(round(span / period))
    for j0 in range(0, n, 10**5):
        starts = period * np.arange(j0, min(n, j0 + 10**5), dtype=float)
        edges = np.unique(np.add.outer(starts, pattern))
        res = integrate_panels(terms, edges, 1e-12)
        total += float(np.sum(res["value"]))
    return total


_UNDER_A_CAP = """
import resource, sys, warnings
import numpy as np
from surpyval.tests.univariate.regression import test_path_below_zero_957 as t

m = t._long_baseline()
path = t._fast_steps(0.1, 0.03)
with open("/proc/self/status") as status:
    size = [int(s.split()[1]) for s in status if s.startswith("VmSize")][0]
cap = size * 1024 + 2**30
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
with warnings.catch_warnings():
    warnings.simplefilter("error")
    H = m.Hf_tvc([0.0, 10.0], path)
    sf = m.sf_tvc([10.0], path)
print(repr(float(H[0])), repr(float(H[1])), repr(float(sf[0])))
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs /proc and RLIMIT_AS"
)
def test_issue_1664_a_fast_periodic_path_within_a_memory_cap():
    # A period of 0.1 on a baseline of about 10^6 hours, in a process
    # allowed 1 GiB more than it holds after the fit: it needed 5 GiB.
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_UNDER_A_CAP)],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    H0, H10, sf10 = (float(v) for v in out.stdout.split())
    m = _long_baseline()
    ref = _steps_closed_form(m, 0.1, 0.03)
    np.testing.assert_allclose(H0, ref, rtol=1e-9)
    assert H0 < H10 < 2 * H0
    np.testing.assert_allclose(sf10, np.exp(-H10), rtol=1e-12)


@pytest.mark.parametrize("name", ["NormalPH", "LogisticPO", "GumbelPH"])
def test_issue_1664_a_fast_path_matches_the_quadrature_of_every_period(name):
    # A ramp up and down every 0.001 on a baseline that dies away over
    # tens of time units going back: about 10^5 periods count.
    m = _fit(name)
    tri = CovariatePath.from_points(
        [0, 0.0005, 0.001], [0.0, 1.0, 0.0], period=0.001
    )
    ref = _by_every_period(m, tri, 120.0)
    np.testing.assert_allclose(m.Hf_tvc([0.0], tri), [ref], rtol=1e-9)
    # A time before 0 is the part from -inf less the part from it to 0.
    H = m.Hf_tvc([-1.0, 0.0], tri)
    np.testing.assert_allclose(
        H[0], H[1] - _by_every_period(m, tri, 1.0), rtol=1e-9
    )


# H(0) along the period-10 sine below before #1664, to the digits printed.
BEFORE_1664 = 1.654574587042088e-06


def test_issue_1664_an_answer_that_was_right_does_not_move():
    # A period of 10 on the same long baseline. The breakpoints were
    # already left out here (too many for a stretch), and the answer was
    # right: it moves by no more than the quadrature's accuracy target.
    m = _long_baseline()
    sine = CovariatePath.from_callable(
        lambda u: 0.5 + 0.5 * np.sin(2 * np.pi * np.asarray(u) / 10),
        period=10,
    )
    ref = _by_every_period(m, sine, 2e6)
    H = m.Hf_tvc([0.0], sine)[0]
    np.testing.assert_allclose(H, ref, rtol=1e-9)
    np.testing.assert_allclose(H, BEFORE_1664, rtol=1e-9)


def test_issue_1664_cb_tvc_along_a_fast_flat_path_is_cb():
    # The delta method on the periods' kept meshes: a path flat at 1 is
    # the model at 1.
    m = _fit("NormalPH")
    flat = CovariatePath.from_points([0, 0.001], [1.0, 1.0], period=0.001)
    np.testing.assert_allclose(
        m.cb_tvc(TIMES, flat), m.cb(TIMES, [1.0]), rtol=1e-6
    )


@pytest.mark.parametrize(
    "name",
    [
        "NormalPH",
        "GumbelPH",
        "LogisticPH",
        "NormalPO",
        "GumbelPO",
        "LogisticPO",
    ],
)
def test_issue_1664_a_fast_step_path_matches_its_closed_form(name):
    # Steps every 0.001 on a baseline that dies away over tens of time
    # units going back from 0. Along a step path H(0) from -inf is a sum of
    # exact increments of H(u | z) at the constant covariate, one per
    # piece, over every period that counts (no quadrature). Before #1664
    # the breakpoints were left out of the tail integral here and H(0) was
    # off by 1e-6 to 2.5e-6 (relative) in every family.
    m = _fit(name)
    period, at = 1e-3, 3e-4
    steps = _fast_steps(period, at)

    def H(u, z):
        return np.ravel(m.Hf(u, [z]))

    starts = -(np.arange(2 * 10**5, dtype=float) + 1) * period
    assert H(starts[-1:], 1.0)[0] < 1e-17 * H(np.zeros(1), 1.0)[0]
    ref = H(np.zeros(1), 1.0)[0] + np.sum(
        (H(starts + at, 0.0) - H(starts, 0.0))
        - (H(starts + at, 1.0) - H(starts, 1.0))
    )
    np.testing.assert_allclose(m.Hf_tvc([0.0], steps), [ref], rtol=1e-11)


@pytest.mark.parametrize(
    "call, counts",
    [
        # (-3 is before 0; by t = 40 the part from -inf is a smaller share
        # of the cumulative hazard than the target)
        (lambda m, t, z: m.Hf_tvc(t, z), "at 2 of the 3 query time"),
        (lambda m, t, z: m.sf_tvc(t, z), "at 2 of the 3 query time"),
        (lambda m, t, z: m.cb_tvc(t, z), "at 2 of the 3 query time"),
        (lambda m, t, z: m.qf_tvc(0.01, z), "at 1 of the 1 query time"),
    ],
    ids=["Hf_tvc", "sf_tvc", "cb_tvc", "qf_tvc"],
)
def test_issue_1866_the_periods_from_minus_inf_reaching_their_limit_warns(
    call, counts, monkeypatch
):
    # The part from -inf takes more periods until its last end correction
    # is below the target. With the panel limit lowered it cannot take the
    # second step it needs here, and the answer says so.
    monkeypatch.setattr(tvc_path, "_TAIL_KNOTS", 40)
    m = _fit("GumbelPH")
    steps = _fast_steps(0.5, 0.15)
    t = np.array([-3.0, 0.0, 40.0])

    def run():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = call(m, t, steps)
        return out, [w for w in caught if "accuracy" in str(w.message)]

    exact, caught = run()
    assert caught == []
    monkeypatch.setattr(tvc_path, "_PANEL_CAP", 640)
    out, caught = run()
    assert len(caught) == 1, [str(w.message) for w in caught]
    message = str(caught[0].message)
    assert caught[0].category is RuntimeWarning
    assert caught[0].filename == __file__
    assert counts in message
    assert "before 0 as the limit of 160 panels allows" in message
    assert "longer period" in message
    # The stated error covers the real one.
    stated = float(message.split("relative error ")[1].split(")")[0])
    assert 1e-10 < stated < 1e-6
    np.testing.assert_allclose(out, exact, rtol=stated)


def test_issue_1866_mean_tvc_warns_once_for_the_periods_limit(monkeypatch):
    # mean_tvc asks at late times too, which need more panels than the
    # lowered limit: it is lowered inside the part from -inf only.
    from surpyval.univariate.regression._tvc_evaluation import (
        TVCEvaluationMixin,
    )

    full = TVCEvaluationMixin._tvc_tail_by_periods

    def limited(self, *args):
        with monkeypatch.context() as patch:
            patch.setattr(tvc_path, "_PANEL_CAP", 640)
            return full(self, *args)

    monkeypatch.setattr(tvc_path, "_TAIL_KNOTS", 40)
    monkeypatch.setattr(TVCEvaluationMixin, "_tvc_tail_by_periods", limited)
    m = _fit("GumbelPH")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.mean_tvc(_fast_steps(0.5, 0.15))
    assert len(caught) == 1, [str(w.message) for w in caught]
    assert caught[0].filename == __file__
    assert "summing as many periods before 0" in str(caught[0].message)
