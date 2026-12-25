"""Fits with zeros (``zi=True``) that are proven to be the maximum
(``fitters.share_proof``), and zeros that leave none."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)


def quiet_fit(dist, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(*args, **kwargs)


@pytest.mark.parametrize(
    "name, params",
    [
        ("Weibull", (10.0, 2.0)),
        ("LogNormal", (2.0, 0.6)),
        ("LogLogistic", (10.0, 2.0)),
        ("Exponential", (0.1,)),
        ("Rayleigh", (8.0,)),
        ("InverseGaussian", (10.0, 30.0)),
    ],
)
def test_zeros_that_split_off_are_proven(name, params):
    """Exact failures, running units and (but for the InverseGaussian)
    intervals, beside zeros: the best share is a count, and the rest is the
    fit without them."""
    dist = getattr(surv, name)
    x = np.asarray(dist.qf(np.linspace(0.02, 0.98, 30), *params))
    c = (x > 14).astype(int)
    low = np.minimum(x, 14)
    high = low.copy()
    if name != "InverseGaussian":
        c[::7], high[::7] = 2, low[::7] + 1.5
    zeros = np.zeros(6)
    model = quiet_fit(
        dist,
        np.c_[np.r_[zeros, low], np.r_[zeros, high]],
        c=np.r_[zeros, c].astype(int),
        zi=True,
    )
    alone = quiet_fit(dist, np.c_[low, high], c=c)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    assert model.f0 == pytest.approx(6 / 36, abs=1e-6)
    assert model.params == pytest.approx(alone.params, rel=1e-4)
    share = 6 * np.log(6 / 36) + 30 * np.log(30 / 36)
    assert model.neg_ll() == pytest.approx(alone.neg_ll() - share, abs=1e-6)


@pytest.mark.parametrize("name, power", [("Exponential", 1), ("Rayleigh", 2)])
@pytest.mark.parametrize("zeros", [0, 5])
def test_a_linear_hazard_is_proven_with_units_found_failed(name, power, zeros):
    """Against a grid over the rate and the share."""
    failed, running, by = [2.0, 3.0, 7.0, 11.0], [9.0, 12.0], [1.0, 6.0]
    x = [*failed, *running, *by, *([0.0] * zeros)]
    c = [0] * 4 + [1] * 2 + [-1] * 2 + [0] * zeros
    model = quiet_fit(getattr(surv, name), x, c=c, zi=True)
    assert model.maximum == "verified"

    def value(rate, f0):
        def H(t):
            return rate * np.asarray(t)[:, None] ** power

        with np.errstate(all="ignore"):
            out = np.sum(
                np.log((1 - f0) * power * rate)
                + (power - 1) * np.log(np.array(failed))[:, None]
                - H(failed),
                axis=0,
            )
            out = out + np.sum(np.log(1 - f0) - H(running), axis=0)
            out = out + np.sum(np.log(1 - (1 - f0) * np.exp(-H(by))), axis=0)
            return out + (zeros * np.log(f0) if zeros else 0.0)

    rate, f0 = np.meshgrid(np.geomspace(1e-4, 3, 1500), np.linspace(0, 1, 401))
    found = value(rate.ravel(), f0.ravel())
    best = np.max(found[np.isfinite(found)])
    own = model.params[0] if power == 1 else 0.5 / model.params[0] ** 2
    top = float(value(np.array([own]), np.array([model.f0]))[0])
    assert top - 0.01 < best <= top + PROVEN_WITHIN
    assert -model.neg_ll() == pytest.approx(top, abs=1e-9)


def test_a_unit_that_entered_late_says_nothing_of_the_zeros():
    x = np.array([0, 0, 3, 5, 8, 9, 6, 7.0])
    c = np.array([0, 0, 0, 0, 0, 1, 0, 0])
    tl = np.array([-np.inf] * 6 + [2.0, 4.0])
    model = quiet_fit(surv.Weibull, x, c=c, tl=tl, zi=True)
    rest = quiet_fit(surv.Weibull, x[2:], c=c[2:], tl=tl[2:])
    assert model.maximum == rest.maximum == "verified"
    # Two of the six that were seen from the start
    assert model.f0 == pytest.approx(2 / 6, abs=1e-6)
    assert model.params == pytest.approx(rest.params, rel=1e-5)
    of_zeros = 2 * np.log(1 / 3) + 4 * np.log(2 / 3)
    assert model.neg_ll() == pytest.approx(rest.neg_ll() - of_zeros, abs=1e-6)


def test_a_share_of_zeros_that_is_given_is_no_hindrance():
    x = [0, 0, 3, 5, 8, 9.0]
    model = quiet_fit(surv.Weibull, x, zi=True, fixed={"f0": 0.4})
    alone = quiet_fit(surv.Weibull, x[2:])
    assert model.maximum == "verified" and model.f0 == 0.4
    assert model.params == pytest.approx(alone.params, rel=1e-5)
    both = quiet_fit(surv.Weibull, x, zi=True, fixed={"f0": 0.4, "beta": 2.0})
    assert both.maximum == "verified" and both.beta == 2


#: Two units failed at 0, and every other one entered late
LATE = dict(
    x=[0, 0, 3, 5, 8, 9],
    c=[0, 0, 0, 0, 0, 1],
    tl=[-np.inf, -np.inf, 1, 1, 2, 2],
)


@pytest.mark.parametrize("options", [{}, {"lfp": True}])
def test_zeros_beside_late_entries_alone_are_refused(options):
    says = "f0, the share that fails at 0, tends to 1.*seen from the start"
    for dist in (surv.Weibull, surv.Exponential, surv.Gamma):
        with pytest.raises(NoFiniteMaximumError, match=says):
            dist.fit(**LATE, zi=True, **options)
    # One unit running at 1 that was seen from the start is enough
    data = {
        k: [*v, extra] for (k, v), extra in zip(LATE.items(), (1, 1, -np.inf))
    }
    model = quiet_fit(surv.Weibull, **data, zi=True, **options)
    assert model.f0 == pytest.approx(2 / 3, abs=1e-5)


def test_a_given_share_goes_through_beside_late_entries():
    model = quiet_fit(surv.Weibull, **LATE, zi=True, fixed={"f0": 0.3})
    rest = {k: v[2:] for k, v in LATE.items()}
    alone = quiet_fit(surv.Weibull, **rest)
    assert model.f0 == 0.3 and np.isfinite(model.neg_ll())
    assert model.params == pytest.approx(alone.params, rel=1e-4)


def test_a_refit_of_zeros_beside_late_entries_says_so_itself():
    with quiet_maximum_warnings():
        model = surv.Weibull.fit(**LATE, zi=True)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize(
    "dist, data, options",
    [
        # A unit only known to have failed by some age may be a zero
        (surv.Weibull, dict(c=[0, 0, 0, -1, 0, 1]), {}),
        # A window from the start that ends holds the zeros
        (surv.LogNormal, dict(tr=60.0), {}),
        # A limited share as well
        (surv.Weibull, dict(c=[0, 0, 0, 0, 0, 1]), dict(lfp=True)),
        # A family that is not proven without zeros
        (surv.Gamma, dict(c=[0, 0, 0, 0, 0, 1]), {}),
    ],
)
def test_the_rest_is_not_proven(dist, data, options):
    model = quiet_fit(dist, [0, 0, 3, 5, 8, 9], **data, **options, zi=True)
    assert model.maximum != "verified" and model.maximum_gap is None


def test_zeros_beside_a_limited_share_with_no_maximum_are_refused():
    says = "time .5. is consistent with every unit that failed"
    with pytest.raises(NoFiniteMaximumError, match=says):
        surv.Weibull.fit([0, 5, 5, 9], c=[0, 0, 0, 1], lfp=True, zi=True)


@pytest.mark.parametrize(
    "dist, data, says",
    [
        (surv.Gompertz, dict(x=[0, 5, 5, 4], c=[0, 0, 0, 1]), "time .5."),
        (surv.Exponential, dict(x=[0, 5, 6], c=[0, 1, 1]), "known to have"),
        (
            surv.InverseGaussian,
            dict(x=[0, 5, 6, 60, 70], c=[0, 0, 0, 1, 1]),
            "infinite mean",
        ),
    ],
)
def test_zeros_do_not_hide_that_there_is_no_maximum(dist, data, says):
    with pytest.raises(NoFiniteMaximumError, match=says):
        dist.fit(**data, zi=True)


def test_a_limit_to_beat_counts_the_zeros():
    """An InverseGaussian with intervals: its infinite mean is a limit to
    beat, in the likelihood of every row."""
    xl, xr = [5, 6, 60, 70, 7], [5, 6, np.inf, np.inf, 9]
    plain = surv.SurpyvalData(xl=xl, xr=xr)
    zeros = surv.SurpyvalData(xl=[0, 0, *xl], xr=[0, 0, *xr])
    alone = read_data(surv.InverseGaussian, plain).limit
    both = read_data(surv.InverseGaussian, zeros, zi=True).limit
    share = 2 * np.log(2 / 7) + 5 * np.log(5 / 7)
    assert both.what == alone.what
    assert both.log_likelihood == pytest.approx(alone.log_likelihood + share)
