"""PH and PO regressions whose baseline is searched at ``Z = 0``, with a
covariate far from there: a calendar year, a temperature in kelvin."""

import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _far_start
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError


def sample(k, mean, sd=1.0, n=60, slope=0.5):
    """Lives with a covariate of the ``mean`` and ``sd`` given, and one of 0
    and 1; those over 130 are still running there."""
    rng = np.random.default_rng([71, k, int(mean)])
    Z = np.c_[rng.normal(mean, sd, n), rng.integers(0, 2, n)]
    life = 100 * rng.weibull(rng.choice([1.0, 1.8, 3.0]), n)
    x = life * np.exp(-slope * rng.normal() * (Z[:, 0] - mean) / sd) + 0.1
    return np.minimum(x, 130.0), Z, (x > 130).astype(int)


def quietly(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


def odds_neg_ll(dist, x, Z, c, params):
    """Of a PO model, from its definition and the baseline's functions."""
    phi = np.exp(Z @ params[2:])
    log_F, log_S, log_f = (
        f(x, *params[:2]) for f in (dist.log_ff, dist.log_sf, dist.log_df)
    )
    log_D = np.logaddexp(log_F, np.log(phi) + log_S)
    rows = np.where(c == 0, log_f - 2 * log_D, log_S - log_D)
    return -np.sum(np.log(phi) + rows)


#: Fits some of which ended at a lower peak, with next to no effect of the
#: covariate, and the mean of that.
LOWER = [
    ("PO", "Weibull", 200),
    ("PO", "LogNormal", 200),
    ("PO", "Normal", 40),
    ("PO", "Gamma", 200),
    ("PO", "Gumbel", 200),
    ("PH", "Normal", 200),
    ("PH", "LogLogistic", 200),
]


@pytest.mark.parametrize("kind, name, mean", LOWER)
def test_the_higher_peak_is_found(kind, name, mean, monkeypatch):
    dist = getattr(sp, name)
    fitter = getattr(sp, kind)(dist)
    higher = 0
    for k in range(8):
        x, Z, c = sample(k, mean)
        model = quietly(fitter, x, Z, c=c)
        with monkeypatch.context() as patch:
            patch.setattr(_far_start, "_FAR", {})
            alone = quietly(fitter, x, Z, c=c)
        # never lower than the first start's answer, and the likelihood said
        # is the likelihood
        assert model.neg_ll() <= alone.neg_ll() + 1e-9
        if kind == "PO":
            got = odds_neg_ll(dist, x, Z, c, np.asarray(model.params))
            assert model.neg_ll() == pytest.approx(got, rel=1e-9)
        higher += model.neg_ll() < alone.neg_ll() - 0.1
    assert higher >= 1


@pytest.mark.parametrize("kind", ["PO", "PH"])
def test_covariates_near_0_are_searched_once(kind, monkeypatch):
    """A second start is not asked for, so nothing moves."""
    fitter = getattr(sp, kind)(sp.LogNormal)
    x, Z, c = sample(1, 2.0)
    model = quietly(fitter, x, Z, c=c)
    monkeypatch.setattr(
        _far_start, "_member", lambda *_: pytest.fail("a second start")
    )
    again = quietly(fitter, x, Z, c=c)
    assert again.params.tolist() == model.params.tolist()


def test_what_is_far():
    Z = np.array([[1.0, 5.0], [3.0, 5.0], [2.0, 5.0]])
    far = _far_start.is_far
    # (a constant column has no spread to be far in)
    assert not far(PROPORTIONAL_ODDS, Z)
    assert far(PROPORTIONAL_ODDS, Z + [2.0, 0.0])
    assert not far(PROPORTIONAL_HAZARD, Z + [2.0, 0.0])
    assert far(PROPORTIONAL_HAZARD, Z - [12.0, 0.0])
    # (the baseline of every AFT moves with its covariates)
    assert not far(ACCELERATED_FAILURE_TIME, Z + [1e3, 0.0])


@pytest.mark.parametrize(
    "kind, name", [("PO", "Weibull"), ("PO", "LogNormal"), ("PH", "LogNormal")]
)
def test_a_year_that_cannot_be_fitted_at_0_says_so(kind, name):
    """Where the baseline at Z = 0 that fits the data is out of floating
    point's reach, the fit says to have it at the means, which is better."""
    fitter = getattr(sp, kind)(getattr(sp, name))
    told = 0
    for k in range(10):
        x, Z, c = sample(k, 2010.0, sd=5.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = fitter.fit(x, Z, c=c)
        said = [
            str(w.message) for w in caught if "center=True" in str(w.message)
        ]
        centred = quietly(fitter, x, Z, c=c, center=True)
        behind = model.neg_ll() - centred.neg_ll()
        if said:
            told += 1
            assert model.maximum == "unverified"
            assert "a covariate is far from 0" in said[0]
        elif kind == "PO" and model.maximum in ("verified", "not proven"):
            # (a PH baseline at Z = 0 can be in its upper tail, where it is
            # another model than the centred one, at its maximum 5 behind it)
            assert behind < 2.5
    # (a LogNormalPH's peak can be held, and is found)
    assert told >= 1 if kind == "PO" else told == 0


@pytest.mark.parametrize("mean, sd", [(200.0, 1.0), (2010.0, 5.0)])
def test_the_size_of_the_weights_says_nothing(mean, sd):
    for k in range(4):
        x, Z, c = sample(k, mean, sd=sd)
        w = np.random.default_rng(k).uniform(0.5, 1.5, x.size)
        sizes = (1.0, 1e-3, 1e3)
        fits = [quietly(sp.WeibullPO, x, Z, c=c, w=v * w) for v in sizes]
        assert len({m.maximum for m in fits}) == 1
        if fits[0].maximum == "not proven":
            values = [m.neg_ll() / v for m, v in zip(fits, sizes)]
            np.testing.assert_allclose(values, values[0], rtol=1e-8)


def test_a_start_that_is_given_is_the_only_one(monkeypatch):
    x, Z, c = sample(1, 200.0)
    best = quietly(sp.WeibullPO, x, Z, c=c)
    monkeypatch.setattr(
        _far_start, "_member", lambda *_: pytest.fail("a second start")
    )
    model = quietly(sp.WeibullPO, x, Z, c=c, init=best.params)
    assert model.neg_ll() == pytest.approx(best.neg_ll(), abs=1e-6)
    quietly(sp.WeibullPO, x, Z, c=c, center=True)


def _told(fitter, x, Z, **given):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z, **given)
    return model, " ".join(str(w.message) for w in caught)


def _of_a_date(seed, slope, odds):
    """Lives whose log is linear in a date in days, over a year: ``slope``
    above 0 and the life is longer the later."""
    rng = np.random.default_rng(seed)
    z = 738000.0 + rng.integers(0, 365, 60)
    if odds:
        error = rng.logistic(size=60)
    else:
        error = np.log(-np.log(rng.random(60)))
    x = 100 * np.exp((error + slope * (z - 738182)) / 2) + 0.01
    return np.round(x, 2), z


def test_a_ph_fit_at_its_maximum_is_not_doubted():
    # The hazard falls as the covariate rises, so the baseline at Z = 0 is in
    # its upper tail, where no GumbelLEV is close to a Gumbel: that the Gumbel
    # regression is 30 better says nothing. (With center=True it is 28 worse.)
    rng = np.random.default_rng(3)
    z = np.round(rng.normal(30, 1, 100), 2)
    g = np.log(-np.log(rng.random(100)))
    x = np.round(10 + g + 0.7 * (z - 30), 2)
    model, said = _told(sp.PH(sp.GumbelLEV), x, z)
    assert model.maximum == "not proven" and not said
    assert model.neg_ll() == pytest.approx(182.6589, abs=1e-4)


@pytest.mark.parametrize("slope", [0.005, -0.005])
@pytest.mark.parametrize(
    "kind, name",
    [
        ("PO", "Weibull"),
        ("PO", "LogNormal"),
        ("PO", "Gumbel"),
        ("PH", "LogNormal"),
        ("PH", "LogLogistic"),
    ],
)
def test_a_date_does_not_make_an_estimate_infinite(kind, name, slope):
    # They said "No finite maximum ... a covariate separates the events from
    # the survivors"
    fitter = getattr(sp, kind)(getattr(sp, name))
    for seed in (0, 4, 10):
        x, z = _of_a_date(seed, slope, odds=kind == "PO")
        model, said = _told(fitter, x, z)
        assert model.maximum != "no finite maximum"
        assert "separates" not in said
        if model.maximum == "unverified":
            # center=True is advised where it is better, and only there
            centred = quietly(fitter, x, z, center=True)
            better = centred.neg_ll() < model.neg_ll()
            assert ("center=True" in said) == better


def test_a_ph_peak_with_a_baseline_that_begins_before_the_first_failure():
    # The cumulative hazard is as (log t - m)^2, m a little before the first
    # failure; 133.864 is a lower peak.
    x = [31.4, 38.2, 45.1, 49.8, 55.6, 61.3, 64.2, 70.7, 77.9, 83.4]
    x += [88.8, 97.1, 104.6, 112.3, 121.7, 133.9, 148.2, 166.5, 190.8, 236.1]
    z = 200 + np.array(
        [-1.6, -0.9, -1.3, -0.4, -1.1, -0.2, -0.7, 0.1, -0.5, 0.3]
        + [-0.1, 0.6, 0.0, 0.9, 0.4, 1.2, 0.7, 1.5, 1.1, 1.9]
    )
    model = quietly(sp.PH(sp.LogNormal), x, z)
    starts = [
        quietly(sp.PH(sp.LogNormal), x, z, init=[m, s, b])
        for m, s, b in (
            (3.4, 1e-60, -1.4),
            (4.6, 0.6, -0.01),
            (6.0, 1.5, 0.01),
        )
    ]
    assert model.maximum == "not proven"
    assert model.neg_ll() <= min(m.neg_ll() for m in starts) + 1e-6


def _years(slope):
    """Lives of log-logistic errors, by the year"""
    rng = np.random.default_rng(10)
    z = rng.integers(1995, 2025, 60) * 1.0
    error = rng.logistic(size=60) + slope * (z - 2010)
    return np.round(100 * np.exp(error / 2) + 0.01, 2), z, np.zeros(60)


def _small(seed):
    """20 to 80 lives, a quarter of them censored, at a covariate about 0
    (seeds 0 and 1 modulo 4), 30 or 300"""
    rng = np.random.default_rng([90210, seed])
    n = int(rng.choice([20, 40, 80]))
    z = rng.normal(size=n).round(2)
    error = [
        rng.logistic(size=n),
        rng.normal(size=n),
        -rng.gumbel(size=n),
    ][seed % 3]
    x = np.exp(2 + 0.6 * error - 0.5 * z)
    end = np.quantile(x, 0.75)
    far = [0.0, 0.0, 30.0, 300.0][seed % 4]
    return np.minimum(x, end), z + far, (x > end) * 1


F_INSIDE = ("GeneralizedGamma", "LogLogistic")


@pytest.mark.parametrize(
    "kind, name, inner, sample, center",
    [
        # The one with a third shape stopped 2.5 below the Weibull
        ("PO", "ExpoWeibull", ("Weibull",), _years(0.08), None),
        ("PO", "ExpoWeibull", ("Weibull",), _years(-0.08), None),
        ("PO", "GeneralizedGamma", ("Weibull",), _years(0.08), None),
        ("PO", "GeneralizedGamma", ("Weibull",), _years(-0.08), None),
        # The GeneralizedF stopped 0.28 to 1.4 below the GeneralizedGamma
        ("PH", "GeneralizedF", F_INSIDE, _small(8), False),
        ("PH", "GeneralizedF", F_INSIDE, _small(2), True),
        ("PO", "GeneralizedF", F_INSIDE, _small(5), False),
        pytest.param(
            *("AFT", "GeneralizedF", F_INSIDE, _small(0), False),
            marks=pytest.mark.slow,
        ),
    ],
)
def test_a_family_is_no_worse_than_the_one_it_contains(
    kind, name, inner, sample, center
):
    x, z, c = sample
    how = {} if center is None else {"center": center}
    fits = [
        quietly(getattr(sp, kind)(getattr(sp, one)), x, z, c=c, **how)
        for one in (name, *inner)
    ]
    assert fits[0].neg_ll() <= min(m.neg_ll() for m in fits[1:]) + 1e-6


def test_a_generalized_f_leaves_the_log_logistic():
    # Its gradient in Q is 0 at a Q of exactly 0, where the search stayed, at
    # 203.500 and 211.253
    for seed, highest in ((9, 203.29742), (21, 210.61599)):
        x, z, c = _small(seed)
        model = quietly(sp.PO(sp.GeneralizedF), x, z, c=c, center=False)
        assert model.neg_ll() <= highest + 1e-4


def test_the_ways_a_family_contains_another():
    x = np.array([1.0, 3.0, 8.0, 20.0, 50.0])
    for name, kinds in _far_start._CONTAINED.items():
        for inner, own in (pair for pairs in kinds.values() for pair in pairs):
            at = (9.0, 1.7) if inner != "GeneralizedGamma" else (2.0, 0.6, 0.4)
            np.testing.assert_allclose(
                getattr(sp, name).sf(x, *own(*at)),
                getattr(sp, inner).sf(x, *at),
                rtol=1e-10,
            )


def test_a_family_of_one_parameter_finds_the_higher_peak_or_says_so():
    # With a year it is at a scale of 1e-26, and was missed by 3.6; with a
    # date it is at one that no double holds, and that is said
    rng = np.random.default_rng([18, 0])
    z = rng.integers(1995, 2025, 60) * 1.0
    error = rng.logistic(size=60)
    x = 100 * np.exp((error - 0.08 * (z - 2010)) / 2) + 0.01
    model = quietly(sp.PO(sp.Rayleigh), np.round(x, 2), z)
    assert model.neg_ll() == pytest.approx(341.187, abs=1e-3)
    rng = np.random.default_rng([10, 0])
    z = rng.integers(738000, 738365, 60) * 1.0
    error = rng.logistic(size=60)
    x = 100 * np.exp((error - 2.4 / 365 * (z - 738182.5)) / 2) + 0.01
    model, said = _told(sp.PO(sp.Rayleigh), np.round(x, 2), z)
    assert model.maximum == "unverified"
    assert model.neg_ll() < 341.782
    assert "in log-likelihood: use PO(LogLogistic)" in said


def test_a_bootstraps_refits_have_one_start(monkeypatch):
    x, Z, c = sample(3, 200.0)
    model = quietly(sp.WeibullPO, x, Z, c=c)
    monkeypatch.setattr(
        _far_start, "_member", lambda *_: pytest.fail("a second start")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        band = model.cb(
            [50.0], Z[0], method="bootstrap", n_boot=8, random_state=1
        )
    assert np.all(np.isfinite(band))


def test_a_scale_near_1e200_does_not_end_in_a_linalg_error():
    # The start out there has a scale whose square no double holds: numpy's
    # norm of the Hessian raised "SVD did not converge"
    x = [129.31, 8.89, 58.41, 0.84, 2.31, 317.5, 26.36, 125.94, 95.07, 3.08]
    x += [15.36, 118.7, 7.63, 10.84, 29.36, 48.77, 40.84, 111.85, 28.76, 9.51]
    z = np.array([22, 15, 20, 19, 19, 24, 20, 24, 19, 19, 22, 22, 15, 18, 23])
    z = 2000.0 + np.append(z, [24, 17, 22, 20, 16])
    model = quietly(sp.PH(sp.LogLogistic), x, z)
    assert model.neg_ll() == pytest.approx(100.716424, abs=1e-5)


NOBODY_X = [12, 25, 31, 48, 55, 70, 83, 96, 110] + [150] * 7
NOBODY_C = [0] * 10 + [1] * 6


@pytest.mark.parametrize("add", [30, 2023, -500])
@pytest.mark.parametrize(
    "kind, name",
    [
        ("PO", "Weibull"),
        ("PO", "LogNormal"),
        ("PH", "LogNormal"),
        ("PH", "LogLogistic"),
    ],
)
def test_a_level_without_a_failure_is_said_however_it_is_coded(
    kind, name, add
):
    # Coded 0/1 these data are refused; as the years 2023 and 2024 they
    # passed as "no effect", 9 below what a coefficient that runs off gives
    fitter = getattr(sp, kind)(getattr(sp, name))
    z = np.repeat([0.0, 1.0], [10, 6])
    with pytest.raises(NoFiniteMaximumError):
        fitter.fit(NOBODY_X, z, c=NOBODY_C)
    model, said = _told(fitter, NOBODY_X, z + add, c=NOBODY_C)
    limit = {"PO": 51.1667, "PH": 50.3601}[kind]
    if model.maximum == "no finite maximum":
        assert "a covariate separates the events from the survivors" in said
    else:
        # (or it is where the family itself has as high a peak)
        assert model.neg_ll() < limit + 0.01


def test_a_covariate_of_millions_takes_no_longer():
    # The way to Z = 0 was walked in 243,419 steps: 98 s
    rng = np.random.default_rng(5)
    z = 5e6 + rng.integers(0, 10, 25)
    x = np.round(100 * rng.weibull(1.0, 25) + 1, 2)
    calls = []
    real = _far_start.root

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_far_start, "root", counted)
        quietly(sp.PO(sp.Exponential), x, z)
    assert 0 < len(calls) < 500


@pytest.mark.parametrize("name", ["Weibull", "LogNormal"])
def test_a_lower_peak_with_a_level_of_1000_is_said(name):
    # "Not proven" with next to no effect, 2 to 4 below what the family does
    rng = np.random.default_rng([34, 1])
    u = rng.integers(0, 2, 80) * 1.0
    error = rng.logistic(size=80)
    x = np.round(50 * np.exp((error - 0.7 * u) / 1.7) + 0.01, 2)
    fitter = sp.PO(getattr(sp, name))
    best = quietly(fitter, x, u + 200).neg_ll()
    model, said = _told(fitter, x, u + 1000)
    if model.neg_ll() > best + 0.1:
        assert model.maximum == "unverified"
        assert "a covariate is far from 0" in said


NEVER_BACK = """
import numpy as np
import surpyval as sp

x = [0.143141, 0.0762894, 0.218157, 2.88752, 2.14705, 0.123498]
Z = [
    [-10.015184588397629, 0.01],
    [-10.01574353255932, 0.0],
    [-10.01306419434511, 0.01],
    [-9.98341138827338, 0.0],
    [-9.998290756109636, 0.01],
    [-10.005192924400552, 0.01],
]
model = sp.PH(sp.LogLogistic).fit(x, Z, n=[1, 2, 2, 1, 1, 3])
print(model.maximum, float(model.neg_ll()))
"""


def test_a_hessian_that_overflows_does_not_hang():
    # In a process of its own: the pseudo-inverse of a matrix with an
    # infinity in it could stay in LAPACK, which nothing interrupts
    root = str(Path(sp.__file__).resolve().parents[1])
    paths = [root, *filter(None, [os.environ.get("PYTHONPATH")])]
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", textwrap.dedent(NEVER_BACK)],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(paths)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    maximum, neg_ll = out.stdout.split()
    assert maximum == "unverified"
    assert float(neg_ll) == pytest.approx(-3.42902, abs=1e-4)
