"""Cumulative incidences of causes that have failures at ages that are no
floating-point number (#2396): a Weibull of shape 0.001 and scale 1 has 38%
of them before 1e-323, and a tenth of its units outlive 1e308.

The references are integrals over the log of the age in 40 digits (mpmath), or
closed forms: causes whose hazards are proportional have constant shares of
all failures.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import (
    ParametricCompetingRisks,
    ParametricCompetingRisksRegression,
)
from surpyval.univariate.competing_risks import _assembly as assembly
from surpyval.univariate.competing_risks._early_ages import (
    Early,
    EarlyAges,
    _line,
)
from surpyval.univariate.competing_risks.regression import (
    _shared_frailty_engine as frailty,
)

W = sp.Weibull.from_params
#: What the module leaves to the plain integral can change so much (its
#: ``_COUNTS_FROM``); most of these are right to 1e-15.
CLOSE = 1e-13


def together(*causes):
    return ParametricCompetingRisks.from_fitted(dict(enumerate(causes)))


@pytest.fixture(autouse=True)
def no_warning():
    """None of these integrals is short of its accuracy."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.mark.parametrize("shape", [0.001, 0.003, 0.005, 0.01, 0.02, 0.05])
@pytest.mark.parametrize("scales", [(10.0, 5.0), (10.0, 5.0, 300.0)])
def test_proportional_hazards_have_constant_shares(shape, scales):
    model = together(*(W([a, shape]) for a in scales))
    rate = np.array(scales) ** -shape
    t = np.array([1e-250, 1e-9, 3.0, 1e200, np.inf])
    for k, share in enumerate(rate / rate.sum()):
        np.testing.assert_allclose(
            model.cif(t, k), share * model.ff(t), rtol=CLOSE
        )


#: The causes, and the chance of each by an age of 3
KNOWN = [
    (
        [W([10, 0.001]), W([5, 0.003])],
        [0.54220182370630648, 0.32209230528404397],
    ),
    (
        [W([10, 0.001]), W([5, 0.5])],
        [0.63120154681964417, 0.19904249627305415],
    ),
    (
        [W([10, 0.001]), W([5, 0.003]), W([3, 0.01])],
        [0.52822274792245871, 0.28900917567863124, 0.13284467640819635],
    ),
    (
        [W([10, 0.001], gamma=2.0), W([5, 0.002], gamma=2.0)],
        [0.50662543211420909, 0.35729103413214094],
    ),
    (
        [W([10, 0.001], gamma=2.0), W([5, 0.002], gamma=1.0)],
        [0.23297984099892183, 0.63112467117118392],
    ),
    (
        [W([10, 0.001], lfp_p=0.6), W([5, 0.002], lfp_p=0.8)],
        [0.31905304255149389, 0.37380098865975915],
    ),
    (
        [
            W([10, 0.001], hr=2.5),
            sp.LogLogistic.from_params([5, 0.002], hr=0.5),
        ],
        [0.86159408800512031, 0.080173322377636859],
    ),
    (
        [sp.LogLogistic.from_params([10, 0.001]), W([5, 0.002])],
        [0.41071767214762418, 0.40504384273049308],
    ),
    (
        [sp.LogNormal.from_params([1, 900.0]), W([5, 0.002])],
        [0.36047195489445491, 0.4554164994053076],
    ),
    (
        [sp.ExpoWeibull.from_params([10, 0.002, 0.4]), W([5, 0.001])],
        [0.58557666685781539, 0.35255489585694356],
    ),
    (
        [
            sp.ExpoWeibull.from_params([0.46317, 0.035712, 0.41781]),
            sp.LogLogistic.from_params([1.37552, 0.003069]),
        ],
        [0.46766625037860042577, 0.45185046433613316824],
    ),
]


@pytest.mark.parametrize("causes, chances", KNOWN)
def test_against_integrals_in_40_digits(causes, chances):
    model = together(*causes)
    got = [model.cif(3.0, k) for k in range(len(causes))]
    np.testing.assert_allclose(got, chances, rtol=CLOSE)


@pytest.mark.parametrize(
    "causes",
    [
        *(causes for causes, _ in KNOWN),
        [sp.Gamma.from_params([0.001, 1.0]), W([5, 0.002])],
        [W([10, 0.001], f0=0.1), W([5, 0.002], f0=0.2)],
        [W([10, 0.001], f0=0.1, lfp_p=0.7), W([5, 0.002], lfp_p=0.8)],
        [W([10, 0.001], lfp_p=0.5, hr=2.0), W([5, 0.002])],
        [W([10, 0.001]), sp.Normal.from_params([5, 3]), W([5, 0.002])],
        [W([10, 0.001]), sp.Poisson.from_params([3]), W([5, 0.002])],
        [W([1e-9, 0.001]), W([5e12, 0.002])],
        [W([10, 1e-6]), W([5, 2e-6])],
    ],
)
def test_the_causes_add_up_to_all_failures(causes):
    model = together(*causes)
    t = np.array([2.5, 3.0, 1e6, np.inf])
    if any(m.dist.name == "Poisson" for m in causes):
        t = t[:2]  # (the counts to a late time take seconds)
    total = sum(model.cif(t, k) for k in range(len(causes)))
    np.testing.assert_allclose(total, model.ff(t), rtol=CLOSE)
    # and each time as if it were alone
    assert model.cif(t, 0)[1] == model.cif(3.0, 0)


def test_the_regression():
    rng = np.random.default_rng(1)
    x, e = rng.weibull(1.2, 60) * 10, rng.choice(["a", "b"], 60)
    Z = rng.integers(0, 2, (60, 1)).astype(float)
    for dist in (sp.WeibullPH, sp.WeibullAFT):
        model = ParametricCompetingRisksRegression.fit(x, Z, e, model=dist)
        model.models["a"].params = np.array([10.0, 0.002, 0.5])
        model.models["b"].params = np.array([5.0, 0.002, -0.4])
        t = np.array([1e-9, 3.0, np.inf])
        for z in ([0.0], [1.0]):
            rates = [model.models[k].Hf([3.0], [z])[0] for k in ("a", "b")]
            for k, rate in zip(("a", "b"), rates):
                np.testing.assert_allclose(
                    model.cif(t, z, k),
                    rate / sum(rates) * model.ff(t, z),
                    rtol=CLOSE,
                )


@pytest.mark.parametrize("time", [3.0, 1e307, np.inf])
@pytest.mark.parametrize("theta", [0.0, 0.7, 3.0])
def test_with_a_shared_frailty(theta, time):
    """Proportional hazards keep their shares whatever the frailty. By an
    infinite time some units have next to none, and have outlived ages at
    which any other has failed."""
    for shape in (0.001, 0.02, 0.3):
        curves = frailty.Curves(
            [sp.Weibull] * 2,
            [np.array([10.0, shape]), np.array([5.0, shape])],
            np.array([[0.5], [-0.3]]),
        )
        mix, rows = frailty.Population(theta), np.ones((1, 1))
        t, eta = np.array([time]), np.array([0.5, -0.3])
        failed = 1.0
        if time < np.inf:
            H = mix.cumulative(curves.all_causes(t, eta))
            failed = -np.expm1(-H)[0]
        rates = np.exp(eta) * np.array([10.0, 5.0]) ** -shape
        for k, share in enumerate(rates / rates.sum()):
            got, short = curves.incidence(k, t, rows, mix)
            assert not short.any()
            assert got[0] == pytest.approx(share * failed, rel=CLOSE)


def test_ordinary_causes_are_left_as_they_were(monkeypatch):
    """To the last digit: the new integrand is not asked."""

    def refused(self, p):
        raise AssertionError("asked")

    monkeypatch.setattr(EarlyAges, "__call__", refused)
    for causes in (
        [W([10, 0.5]), W([5, 0.3])],
        [W([10, 0.05]), W([5, 0.04])],
        [W([10, 2.0], gamma=3.0), W([5, 0.8], gamma=3.0)],
        [sp.LogNormal.from_params([2, 1.5]), sp.Gamma.from_params([0.3, 0.1])],
    ):
        together(*causes).cif([1e-3, 3.5, 40.0, np.inf], 0)
    # Among times of which some need it the others are as they were
    monkeypatch.undo()
    model = together(W([10, 0.028]), W([5, 0.028]))
    t = np.array([1e-300, 3.0])
    mixed = model.cif(t, 0)
    monkeypatch.setattr(EarlyAges, "of", lambda *args: None)
    plain = model.cif(t, 0)
    assert mixed[1] == plain[1] and mixed[0] != plain[0]
    # and among times of which some need it, only those are asked for
    early = EarlyAges((0.1, 0.9), (1e-14, 1e-12), None, None, None)
    np.testing.assert_array_equal(
        early.matters(np.array([0.05, 0.5, 0.95])), [True, False, True]
    )


def test_a_cause_that_is_on_no_line_is_left_with_its_warning():
    x = np.array([1.0, 2.0, 3.0, 50.0, 60.0, 70.0])
    mixture = sp.MixtureModel.fit(x, dist=sp.Weibull, m=2)

    def cause(failure):
        return Early(0.0, failure, None, None)

    assert _line(cause(mixture.ff)) is None
    bent = cause(
        lambda t: 0.3 * W([1, 0.001]).ff(t) + 0.7 * W([9, 0.01]).ff(t)
    )
    straight = cause(W([10, 0.001]).ff)
    assert _line(bent) is None and _line(straight) is not None
    for own, other in ((bent, straight), (straight, bent)):
        assert EarlyAges.of(own, lambda: [other], np.array([0.5])) is None
    assert assembly.EarlyAges is EarlyAges


def test_a_law_that_leaves_its_line_is_not_followed_past_the_largest_age():
    """A power of the age next to 0, and another law later on."""
    line = W([10, 0.001])

    def cause(failure):
        return Early(0.0, failure, None, None)

    straight = cause(line.ff)
    leaves = cause(lambda t: line.ff(np.minimum(t, 1e100)))
    for own, other in ((leaves, straight), (straight, leaves)):
        found = EarlyAges.of(own, lambda: [other], np.array([1.0]))
        assert found.ends[0] > 0.4 and found.ends[1] == np.inf
    found = EarlyAges.of(straight, lambda: [straight], np.array([1.0]))
    assert found.ends[1] == pytest.approx(line.ff(1e290), rel=1e-12)
