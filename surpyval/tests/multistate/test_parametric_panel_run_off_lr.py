"""The likelihood-ratio bounds of a parametric multi-state fit to states
seen at visits where a transition's hazard runs to 0 (#1749).

The likelihood-ratio set is the parameters of the closed space whose
deviance is within the chi-squared(1) quantile (Cox and Hinkley 1974,
section 9.3). A hazard that runs to 0 has its maximum on the edge of
``[0, inf)``: for an Exponential transition (as a regression's baseline
too) that edge is the rate 0, the model without the transition, and the
set includes it and the rates above it within the quantile. Each bound
here is checked against that definition by this test's own search: the
deviance at each end, the model's likelihood maximised over every rate on
``[0, inf)`` (SLSQP from several starts) with the probability (or the
length of stay) held there, is the quantile, and is above it a little
past each end. With constant hazards the probabilities are the matrix
exponential's, and the lengths of stay its integral (the corner of the
exponential of the block matrix ``[[Q, I], [0, 0]]``; Van Loan 1978).

A family whose hazard reaches 0 only as a limit no member reaches (a
Weibull's) has no point of its space there: the likelihood-ratio bound
is refused, pointing to the bootstrap.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import chi2

from surpyval import Exponential, ExponentialPH
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
)
from surpyval.multistate.parametric_panel import _AtZero
from surpyval.tests.multistate.test_parametric_panel_cycles import (
    STATES,
    TM,
    _markov_visits,
)

CRIT = chi2.ppf(0.95, 1)
DEAD = STATES.index("dead")


@pytest.fixture(scope="module")
def visits():
    # healthy -> dead runs to 0 on these visits (2 moves seen)
    return _markov_visits(20, 7)


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


def _Q(rates):
    Q = np.zeros((3, 3))
    for (a, b), q in zip(TM.transitions, rates):
        Q[STATES.index(a), STATES.index(b)] = q
    return Q - np.diag(Q.sum(axis=1))


def _occupancy(rates, t):
    return expm(_Q(rates) * t)[0, DEAD]


def _stay(rates, t):
    # int_0^t expm(Q s) ds, the top-right block of expm([[Q, I], [0, 0]] t)
    block = np.zeros((6, 6))
    block[:3, :3] = _Q(rates)
    block[:3, 3:] = np.eye(3)
    return expm(block * t)[0, 3 + DEAD]


def _deviance_at(nll, top, value, f, start, box, bump):
    """2 (max log likelihood - its max with f(params) = value), the
    parameters on ``box`` (the rates on [0, inf)), from several starts
    about ``start`` (half with the run-off rate, at ``bump``, off its
    edge)."""
    rng = np.random.default_rng(0)
    best = np.inf
    for k in range(6):
        x0 = np.array(start, dtype=float) * np.exp(
            rng.normal(0.0, 0.3, len(start))
        )
        if k % 2:
            x0[bump] += 0.02
        res = _quiet(
            lambda: minimize(
                nll,
                x0,
                method="SLSQP",
                bounds=box,
                constraints=[{"type": "eq", "fun": lambda r: f(r) - value}],
                options={"ftol": 1e-12, "maxiter": 400},
            )
        )
        if abs(f(res.x) - value) < 1e-8:
            best = min(best, res.fun)
    return 2.0 * (best - top)


RATES = [(0.0, None)] * 4
HD = TM.transitions.index(("healthy", "dead"))


def _plain(visits):
    model = _quiet(
        lambda: ParametricPanelMultiState.fit(
            **visits, transitions=TM, dist=Exponential
        )
    )
    assert model.maximum == "no finite maximum"
    lik, base = model._panel_likelihood(), model._models()

    def nll(rates):
        rates = np.maximum(rates, 0.0)
        return float(
            lik.neg_ll(
                [
                    _AtZero() if r == 0 else m.with_params([r])
                    for m, r in zip(base, rates)
                ]
            )
        )

    edge = np.array([m.params[0] for m in base])
    edge[HD] = 0.0
    return model, nll, edge


def test_occupancy_lr_bound_is_the_closed_space_profile(visits):
    model, nll, edge = _plain(visits)
    top = nll(edge)
    # The model's probabilities are the matrix exponential's
    np.testing.assert_allclose(
        model.occupancy([2.0, 4.0], "dead", 0, "healthy"),
        [_occupancy(edge, 2.0), _occupancy(edge, 4.0)],
        rtol=1e-8,
    )
    got = _quiet(
        lambda: model.cb(
            [2.0, 4.0], "dead", s=0, from_state="healthy", method="lr"
        )
    )
    for t, ends in zip((2.0, 4.0), got):

        def f(r, t=t):
            return _occupancy(np.maximum(r, 0.0), t)

        for end, past in ((ends[0], 0.98), (ends[1], 1.02)):
            assert _deviance_at(
                nll, top, end, f, edge, RATES, HD
            ) == pytest.approx(CRIT, abs=1e-4)
            assert (
                _deviance_at(nll, top, end * past, f, edge, RATES, HD) > CRIT
            )


def test_length_of_stay_lr_bound_is_the_closed_space_profile(visits):
    model, nll, edge = _plain(visits)
    top = nll(edge)
    np.testing.assert_allclose(
        model.length_of_stay([4.0], "dead", 0, "healthy"),
        [_stay(edge, 4.0)],
        rtol=1e-6,
    )
    lo, hi = _quiet(
        lambda: model.length_of_stay_cb(
            [4.0], "dead", s=0, from_state="healthy", method="lr"
        )
    )[0]

    def f(r):
        return _stay(np.maximum(r, 0.0), 4.0)

    for end in (lo, hi):
        assert _deviance_at(
            nll, top, end, f, edge, RATES, HD
        ) == pytest.approx(CRIT, abs=1e-4)


def test_regression_lr_bound_is_the_closed_space_profile(visits):
    # ExponentialPH on every transition, a binary covariate: the rate of a
    # unit with Z = 1 is the baseline rate times exp(beta); at the
    # baseline rate 0 the transition is gone whatever its beta
    Z = (visits["i"] % 2).astype(float)
    model = _quiet(
        lambda: ParametricPanelMultiStateRegression.fit(
            visits["x"],
            Z,
            visits["s"],
            visits["i"],
            transitions=TM,
            model=ExponentialPH,
        )
    )
    assert model.maximum == "no finite maximum"
    lik, base = model._panel_likelihood(), model._models()

    def nll(p):
        p = np.asarray(p, dtype=float).reshape(4, 2)
        return float(
            lik.neg_ll(
                [
                    _AtZero() if max(r, 0.0) == 0 else m.with_params([r, b])
                    for m, (r, b) in zip(base, p)
                ]
            )
        )

    edge = np.concatenate([m.params for m in base])
    edge[2 * HD] = 0.0
    top = nll(edge)

    def f(p):
        p = np.asarray(p, dtype=float).reshape(4, 2)
        return _occupancy(np.maximum(p[:, 0], 0.0) * np.exp(p[:, 1]), 4.0)

    lo, hi = _quiet(
        lambda: model.cb(
            [4.0], [1.0], "dead", s=0, from_state="healthy", method="lr"
        )
    )[0]
    np.testing.assert_allclose(
        f(edge),
        model.occupancy([4.0], [1.0], "dead", 0, "healthy")[0],
        rtol=1e-8,
    )
    box = [(0.0, None), (None, None)] * 4
    for end in (lo, hi):
        assert _deviance_at(
            nll, top, end, f, edge, box, 2 * HD
        ) == pytest.approx(CRIT, abs=1e-4)


@pytest.mark.parametrize("dist", ["Weibull", "Gompertz"])
def test_a_family_with_a_shape_refuses_lr(visits, dist):
    # A shape lets the hazard concentrate as it grows (a step from 0 to
    # certain at some time, in the limit), and the likelihood-ratio set
    # reaches toward that limit, which no member reaches and a search from
    # the edge cannot find (#1760): the Gompertz's rate 0 is a finite edge,
    # and it is refused all the same
    # (the two units seen healthy at one visit and dead at the next are
    # taken out: with them a shape far from 1 does better than no such move)
    import surpyval as sp

    state = np.array(visits["s"])
    i = np.array(visits["i"])
    direct = (
        (state[:-1] == "healthy") & (state[1:] == "dead") & (i[:-1] == i[1:])
    )
    assert direct.sum() == 2
    kept = ~np.isin(i, i[1:][direct])
    model = _quiet(
        lambda: ParametricPanelMultiState.fit(
            **{k: np.asarray(v)[kept] for k, v in visits.items()},
            transitions=TM,
            dist=getattr(sp, dist),
        )
    )
    assert model.maximum == "no finite maximum"
    for call in (
        lambda: model.cb([4.0], "dead", s=0, method="lr"),
        lambda: model.length_of_stay_cb([4.0], "dead", s=0, method="lr"),
    ):
        with pytest.raises(
            ValueError, match="healthy -> dead runs to 0.*method='bootstrap'"
        ):
            call()


def test_a_hazard_of_0_is_read_only_where_the_rate_scales_it():
    # The rate's 0 is the hazard's 0 for an Exponential, and for a
    # regression whose covariates multiply its baseline (PH, AFT); an
    # additive-hazards regression's hazard there is beta'Z, and a
    # Weibull's reaches 0 only as a limit
    import surpyval as sp
    from surpyval.multistate._bounds import zero_at

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    Z = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert zero_at(sp.Exponential.fit(x)) == 0
    assert zero_at(sp.Weibull.fit(x)) is None
    assert zero_at(_quiet(lambda: sp.ExponentialPH.fit(x, Z))) == 0
    assert zero_at(_quiet(lambda: sp.ExponentialAFT.fit(x, Z))) == 0
    assert zero_at(_quiet(lambda: sp.ExponentialAH.fit(x, Z))) is None
