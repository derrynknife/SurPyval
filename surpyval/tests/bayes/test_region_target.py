"""The shared target made from a fitted model's likelihood region
(``surpyval.bayes.region``): the priors are on the parameters reported,
whatever coordinates the region works in, and a region in other
coordinates than it is said to be in is refused."""

import numpy as np
import pytest
from scipy import integrate

import surpyval as sp
from surpyval.bayes.region import RegionTarget
from surpyval.multistate import PanelMultiState
from surpyval.multistate._panel_bounds import _Closed, region
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion

X = np.array([2.0, 5.0, 7.0, 11.0])


def _log_rate_region(gradient=False, shift=0.0):
    """The exponential likelihood of ``X`` in the log of its rate."""

    def neg_ll(u):
        return -(X.size * u[0] - np.exp(u[0]) * X.sum()) + shift

    def grad(u):
        return np.array([-X.size + np.exp(u[0]) * X.sum()])

    rate = X.size / X.sum()
    return LikelihoodRegion(
        neg_ll,
        [np.log(rate)],
        ["log rate"],
        [(None, None)],
        set(),
        None,
        neg_ll_grad=grad if gradient else None,
    )


def _target(gradient=False, **changes):
    given = dict(
        names=["rate"],
        bounds=[(0, None)],
        to_region=np.log,
        estimates=[X.size / X.sum()],
    )
    given.update(changes)
    return RegionTarget(
        sp.Exponential.fit(X), _log_rate_region(gradient), **given
    )


@pytest.mark.parametrize("gradient", [False, True])
def test_the_prior_is_on_the_reported_parameter(gradient):
    # Gamma(a, b) on the rate and exponential lives: Gamma(a + n, b + sum x)
    prior = {"rate": sp.Gamma.from_params([2.0, 10.0])}
    model = sp.bayes.fit_target(_target(gradient), prior, method="grid")
    exact = sp.Gamma.from_params([2.0 + X.size, 10.0 + X.sum()])
    p = [0.025, 0.5, 0.975]
    assert np.allclose(
        model.posterior.quantile("rate", p), exact.qf(p), rtol=1e-3
    )
    # the evidence, by its closed form, holds the prior's Jacobian too
    from scipy.special import gammaln

    n, s = X.size, X.sum()
    log_z = (
        2 * np.log(10.0)
        - gammaln(2.0)
        + gammaln(2.0 + n)
        - (2.0 + n) * np.log(10.0 + s)
    )
    assert model.log_evidence == pytest.approx(log_z, abs=1e-5)


def test_the_gradient_is_carried_to_the_reported_parameter():
    target = _target(True)
    rate = np.array([0.3])
    assert target.log_lik_gradient(rate) == pytest.approx(
        X.size / rate - X.sum(), rel=1e-6
    )
    assert _target(False).log_lik_gradient(rate) is None


def test_a_region_in_other_coordinates_than_said_is_refused():
    # the trap: the estimates are of the rate, the region is in its log
    with pytest.raises(ValueError, match="works in other coordinates"):
        _target(to_region=lambda r: np.log(r) + 0.1)
    with pytest.raises(ValueError, match="needs the names, bounds"):
        RegionTarget(
            sp.Exponential.fit(X), _log_rate_region(), to_region=np.log
        )
    # (a likelihood that is no number at the estimates agrees with nothing)
    for shift in (3.0, np.nan):
        with pytest.raises(ValueError, match="not the same likelihood"):
            RegionTarget(
                sp.Exponential.fit(X),
                _log_rate_region(shift=shift),
                names=["rate"],
                bounds=[(0, None)],
                to_region=np.log,
                estimates=[X.size / X.sum()],
            )


VISITS = dict(
    x=[0, 2, 4, 6, 0, 2, 4, 0, 2, 4, 6, 0, 2, 0, 2, 4],
    s=["ok"] * 3
    + ["worn"]
    + ["ok"] * 2
    + ["worn"]
    + ["ok"] * 4
    + ["ok", "worn"]
    + ["ok"] * 2
    + ["worn"],
    i=[1] * 4 + [2] * 3 + [3] * 4 + [4] * 2 + [5] * 3,
    transitions=[("ok", "worn")],
)


def _panel_target(to_region):
    mle = PanelMultiState.fit(**VISITS)
    return mle, RegionTarget(
        mle,
        region(mle, _Closed(mle)),
        names=["rate"],
        bounds=[(0, None)],
        to_region=to_region(mle),
        estimates=mle.params,
    )


def test_a_panel_models_region_is_in_log_rates_per_mean_gap():
    # PanelMultiState's region works in the logs of the intensities times
    # the mean gap between visits (2 here), so a prior on its coordinates
    # would be on another quantity. Two states and one rate: the
    # likelihood is a product of exp(-2 q) for a stay and 1 - exp(-2 q)
    # for a move, and the posterior is one integral.
    mle, target = _panel_target(lambda m: lambda q: np.log(q * m._scale))
    assert mle._scale == pytest.approx(2.0)
    model = sp.bayes.fit_target(
        target, {"rate": sp.Gamma.from_params([3.0, 20.0])}, method="grid"
    )
    stays, moves = 7, 4

    def density(q):
        return (
            q**2
            * np.exp(-20.0 * q - 2 * q * stays)
            * (-np.expm1(-2 * q)) ** moves
        )

    total = integrate.quad(density, 0, 5, epsabs=0, epsrel=1e-11)[0]
    for p, at in zip((0.025, 0.975), model.param_cri("rate")):
        below = integrate.quad(density, 0, at, epsabs=0, epsrel=1e-11)[0]
        assert below / total == pytest.approx(p, abs=1e-4)
    # the log rate without the mean gap, and no map at all, are refused
    with pytest.raises(ValueError, match="other coordinates"):
        _panel_target(lambda m: np.log)
    with pytest.raises(ValueError, match="other coordinates"):
        _panel_target(lambda m: lambda q: q)
    # and so is the region as it is, without saying it has other coordinates
    with pytest.raises(ValueError, match="Give the map to them"):
        RegionTarget(mle, region(mle, _Closed(mle)))
