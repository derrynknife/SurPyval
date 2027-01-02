"""A copula's fit goes to the likeliest value of its parameter along the whole
range: another peak than the one its search started by, or an end that belongs
to the range."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.multivariate import (
    AMH,
    Clayton,
    CopulaRegression,
    Frank,
    Gumbel,
    Joe,
    StudentT,
)
from surpyval.multivariate.parametric.copula.copula import RotatedCopula

WEIBULLS = [surv.Weibull, surv.Weibull]
#: A peak at 0.7812, a dip at 0.85, and the highest at the end, 1
TWO_PLACES = 1e-6 * np.array(
    [
        [22056, 7856],
        [12474, 17932],
        [14697, 15862],
        [7155, 2382],
        [10649, 2159],
        [7448, 5364],
        [4031, 7387],
        [4915, 1989],
        [2402, 7296],
        [1507, 1040],
        [9790, 2977],
        [3387, 29729],
    ]
)


def _along(model, places):
    """The log-likelihood of the copula, less the model's, with the parameter
    at each of ``places`` and the model's margins."""
    family = model.copula
    dims = [
        family._prepare_dim(model.margins[d], *model.data.dimension(d))
        for d in range(2)
    ]
    with np.errstate(all="ignore"):
        here, *values = (
            -float(family.neg_ll(np.atleast_1d(at), dims, model.data.n))
            for at in (model.params, *places)
        )
    return np.nan_to_num(np.array(values), nan=-np.inf) - here


@pytest.mark.parametrize("size", [1.0, 0.99999, 1.00001, 1.3, 1e5])
def test_an_amh_goes_on_to_its_end(size):
    # 0.36 got there by the proof after the search, or not, by the seventh
    # digit of its margins
    model = AMH.fit(size * TWO_PLACES, margins=WEIBULLS)
    assert model.params.tolist() == [1.0]
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert _along(model, [0.7811606])[0] == pytest.approx(-0.112763, abs=1e-5)


@pytest.mark.parametrize("rotation, turned", [(90, 0), (180, None), (270, 1)])
def test_a_rotated_one_too(rotation, turned):
    # (the margins held, and the series seen from its other end)
    margins = [m for m in AMH.fit(TWO_PLACES, margins=WEIBULLS).margins]
    x = TWO_PLACES.copy()
    for d in (0, 1) if turned is None else (turned,):
        x[:, d] = margins[d].qf(margins[d].sf(x[:, d]))
    model = RotatedCopula(AMH, rotation).fit(x, margins=margins)
    assert model.params.tolist() == [1.0]


def test_with_its_margins_fitted_together():
    model = AMH.fit(TWO_PLACES, margins=WEIBULLS, how="MLE")
    apart = AMH.fit(TWO_PLACES, margins=WEIBULLS)
    assert model.neg_ll() <= apart.neg_ll()
    assert np.max(_along(model, np.linspace(-1, 1, 81))) <= 1e-6


def test_a_students_t_that_ran_off_past_a_peak():
    # Of these the likelihood rises towards the Gaussian copula as well, but
    # is higher by 0.5 at a small nu
    x = np.array([[13, 19], [16, 14], [5, 19], [20, 4], [7, 13], [8, 8]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = StudentT.fit(x, margins=WEIBULLS, t=_entered(x, 2.0))
    assert 0.1 < model.params[1] < 5
    assert model.maximum != "no finite maximum"
    places = [
        (rho, nu)
        for rho in np.linspace(-0.95, 0.95, 20)
        for nu in (0.3, 0.6, 0.8, 1.2, 3, 10, 1e3, 1e8)
    ]
    assert np.max(_along(model, places)) <= 1e-6


def _entered(x, at):
    return np.array([[[at, np.inf]] * 2] * len(x))


ENDS = {
    "AMH": (AMH, np.linspace(-1, 1, 101)),
    "Clayton": (Clayton, np.geomspace(1e-3, 40, 60)),
    "Frank": (Frank, np.linspace(-40, 40, 82)),
    "Gumbel": (Gumbel, 1 + np.r_[0, np.geomspace(1e-3, 40, 60)]),
    "Joe": (Joe, 1 + np.r_[0, np.geomspace(1e-3, 40, 60)]),
}


@pytest.mark.parametrize("kind", ["plain", "tied", "running", "late"])
@pytest.mark.parametrize("name", ENDS)
def test_nothing_along_the_range_is_likelier(name, kind):
    family, places = ENDS[name]
    for seed in range(4):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(9, 2))
        z[:, 1] += rng.uniform(-1.5, 1.5) * z[:, 0]
        x, more = np.exp(0.6 * z), {}
        if kind == "tied":
            x = np.ceil(2 * x)
        elif kind == "running":
            most = np.quantile(x, 0.7, axis=0)
            more["c"] = (x > most).astype(int)
            x = np.minimum(x, most)
        elif kind == "late":
            more["t"] = _entered(x, 0.5 * np.min(x))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = family.fit(x, margins=WEIBULLS, **more)
        assert np.max(_along(model, places)) <= 1e-6


def _higher(family, log_likelihood, at):
    return family._higher_elsewhere(
        np.array([at]), lambda params: -log_likelihood(float(params[0]))
    )


def test_what_the_look_along_the_range_takes():
    """Another peak and an end of the range are taken; a rise to a value that
    the range only tends to is not, however high it goes."""

    def peak(x, at, size=1.0):
        return -size * (x - at) ** 2

    assert _higher(Clayton, lambda x: peak(x, 3.0), 3.0) is None
    assert _higher(Clayton, lambda x: peak(x, 0.4) + 0.5 * x * x, 0.8) is None
    two = _higher(
        Clayton, lambda x: max(peak(x, 0.3, 20), 2 + peak(x, 4.0)), 0.3
    )
    assert two == pytest.approx([4.0], abs=1e-6)
    end = _higher(AMH, lambda x: peak(x, 0.0) if x < 0.5 else 3 * x, 0.0)
    assert end.tolist() == [1.0]
    assert _higher(Gumbel, lambda x: -x, 3.0).tolist() == [1.0]
    # (a search that ended beside the end, past the peak)
    past = _higher(AMH, lambda x: peak(x, 0.967), 0.999999999)
    assert past == pytest.approx([0.967], abs=1e-6)


@pytest.mark.parametrize("how", ["IFM", "MLE"])
def test_a_regression_goes_there_too(how):
    """Started on either side of the dip."""
    fits = [
        CopulaRegression.fit(
            TWO_PLACES,
            Z=[None, None],
            copula=AMH,
            margins=WEIBULLS,
            how=how,
            init=init,
        )
        for init in (None, 0.5, 0.95)
    ]
    assert [m.params[0] for m in fits] == [1.0] * 3
    alone = AMH.fit(TWO_PLACES, margins=WEIBULLS, how=how)
    for model in fits:
        assert model.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-6)


#: Two samples whose best answer is on one top with the margins of the first
#: stage and on another once they move too
MOVES_OVER = {
    "failures": (
        [
            [1.297, 1.7002],
            [0.9401, 0.9001],
            [0.2362, 0.1007],
            [0.5386, 3.3134],
            [0.8023, 0.6606],
            [0.8585, 0.7577],
            [0.7656, 0.5837],
            [0.6955, 0.5009],
            [0.3606, 6.9836],
        ],
        [[0, 0]] * 9,
        -15.274941,
    ),
    "running": (
        [
            [1.55536, 3.33],
            [1.55536, 3.42296],
            [1.55536, 3.42296],
            [1.4228, 3.42296],
            [0.775, 0.4368],
            [1.2083, 3.42296],
            [0.5639, 1.8957],
            [0.8576, 1.2331],
            [1.55536, 0.5464],
        ],
        [
            [1, 0],
            [1, 1],
            [1, 1],
            [0, 1],
            [0, 0],
            [0, 1],
            [0, 0],
            [0, 0],
            [1, 0],
        ],
        -18.639403,
    ),
}


@pytest.mark.parametrize("init", [None, [0.95], [-0.5]])
@pytest.mark.parametrize("sample", MOVES_OVER)
def test_margins_fitted_together_are_climbed_from_each_top(sample, init):
    x, c, best = MOVES_OVER[sample]
    x, c = np.array(x), np.array(c)
    model = AMH.fit(x, c=c, margins=WEIBULLS, how="MLE", init=init)
    assert -model.neg_ll() == pytest.approx(best, abs=1e-6)
    assert model.params.tolist() == [1.0]


def test_a_joint_fit_on_its_way_to_nowhere_says_so():
    # The second margin's scale is at 6e4, for 1.9 in its own fit, and the
    # likelihood goes on rising by next to nothing: 0.0035 up to 1e18. Each
    # place on the way is flat enough to pass for a maximum
    x = np.array([[1, 1], [5, 1], [1, 2], [1, 2], [1, 1], [1, 1]], dtype=float)
    c = np.array([[0, 0], [0, 1], [1, 1], [0, 0], [0, 1], [0, 0]])
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = Clayton.fit(x, c=c, margins=WEIBULLS, how="MLE")
    assert model.maximum == "unverified"
    assert model.margins[1].params[0] > 1e3
