"""Far misclassification and initial-probability logits (#1940).

The likelihood-ratio search reads the parameters, and the likelihood, at
points far from the fit. There a probability's logit can be hundreds:
the emission matrix and the initial probabilities are 0 and 1, and the
likelihood a value or ``inf``, never an exception (``OverflowError`` from
the square of a sum of exponentials, before the softmax was scaled).
"""

import warnings

import numpy as np
import pytest
from scipy.special import expit

from surpyval.multistate._panel_bounds import at_theta
from surpyval.tests.conformance.registry import CASES

FAR = (-1e4, -800.0, -400.0, 360.0, 400.0, 800.0, 1e4)


def _case(name):
    return next(c for c in CASES if c.name == name)


@pytest.fixture(scope="module")
def fitted():
    case = _case("PanelMultiStateRegression[misclassification]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


@pytest.mark.parametrize("logit", FAR)
def test_the_emission_at_a_far_logit_is_0_and_1(fitted, logit):
    hd = fitted._hidden
    r, o = hd.pairs[hd.free[0]]
    E, dE = hd.emission(np.full(hd.n_e, logit))
    assert np.all(np.isfinite(E)) and np.all(np.isfinite(dE))
    np.testing.assert_allclose(E.sum(axis=1), 1.0, rtol=0, atol=1e-15)
    # the row of the estimated misreading holds nothing else: its
    # probability is expit(logit), and the correct reading's the rest
    q = expit(logit)
    np.testing.assert_allclose(E[r, o], q, rtol=1e-14, atol=0)
    np.testing.assert_allclose(E[r, r], expit(-logit), rtol=1e-14, atol=0)
    # (1 - q written so that it is not 0 where q is 1 but for exp(-logit))
    want = q * expit(-logit)
    np.testing.assert_allclose(dE[0, r, o], want, rtol=1e-13, atol=0)


@pytest.mark.parametrize("logit", FAR)
def test_the_reported_probabilities_at_a_far_logit(fitted, logit):
    hd = fitted._hidden
    out = hd.reported(np.full(hd.n, logit))
    # the misreading's probability, then the initial probability of
    # 'ill' against 'healthy'
    np.testing.assert_allclose(out, expit(logit), rtol=1e-14, atol=0)
    pi, dpi = hd.initial(np.full(hd.n_pi, logit))
    assert np.all(np.isfinite(pi)) and np.all(np.isfinite(dpi))
    assert pi.sum() == 1.0


@pytest.mark.parametrize("logit", FAR)
@pytest.mark.parametrize("which", [-2, -1])
def test_params_and_the_likelihood_at_a_far_logit(fitted, logit, which):
    """The points the likelihood-ratio search reads: ``params`` (what a
    bound on a parameter is read from) and the likelihood with its
    gradient, at a far misclassification (-2) or initial (-1) logit."""
    theta = fitted._theta.copy()
    theta[which] = logit
    far = at_theta(fitted, theta)
    params = far.params
    assert np.all(np.isfinite(params))
    np.testing.assert_allclose(params[which], expit(logit), rtol=1e-14)
    lik = fitted._likelihood()
    value, grad = lik(theta)
    assert value == np.inf or np.isfinite(value)
    assert value > fitted._likelihood().fun(fitted._theta)
    assert grad.shape == theta.shape


def test_the_issues_likelihood_ratio_bound_does_not_raise(fitted):
    """#1940's reproducer: the bound is a number or warns. It raised
    OverflowError from params once the search reached a far point. (The
    search takes 30 to 220 s, by numpy build.)"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fitted.param_cb("ill -> healthy: intensity", method="lr")
    out = np.asarray(out, dtype=float)
    assert out.shape == (2,)
    assert np.all(np.isfinite(out)) or caught
    # what the bound is where it is a number: the estimate is inside it
    if np.all(np.isfinite(out)):
        k = fitted.parameter_names.index("ill -> healthy: intensity")
        assert out[0] <= fitted.params[k] <= out[1]


def _several_in_a_row():
    """Four states, with several estimated pairs in one row (and a held
    one beside them), one alone in another, and three estimated initial
    probabilities' logits."""
    from surpyval.multistate._hidden import Hidden
    from surpyval.multistate.transitions import TransitionMatrix

    tm = TransitionMatrix([(0, 1), (1, 2), (2, 3)], states=[0, 1, 2, 3])
    pairs = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (2, 1)]
    held = [np.nan, np.nan, np.nan, np.nan, 0.15, np.nan, np.nan]
    return Hidden(tm, pairs, np.array(held), np.zeros(4), [0, 1, 2, 3])


#: Near and far logits, alike and mixed: the six pairs' (three of row 0,
#: two of row 1, one of row 2), then the three initial ones'.
LOGITS = [
    (0.3, -1.2, 0.8, -2.0, 0.1, 1.5, 0.4, -0.7, 1.1),
    (30.0, 29.0, -3.0, -25.0, 2.0, 35.0, 33.0, 32.5, -8.0),
    (400.0, 399.0, 401.5, -400.0, 400.0, 700.0, 380.0, 381.0, 379.0),
    (800.0, -800.0, 799.0, 1e4, 1e4 - 2.0, -1e4, -1e4, 900.0, 901.0),
    (-800.0, -1e4, -400.0, -720.0, -745.0, 1e4, -800.0, -801.0, -1e4),
]


@pytest.mark.parametrize("logits", LOGITS)
def test_each_row_of_the_derivatives_sums_to_0(logits):
    hd = _several_in_a_row()
    eta_e, eta_pi = hd.split(np.array(logits))
    E, dE = hd.emission(eta_e)
    pi, dpi = hd.initial(eta_pi)
    assert dE.shape == (6, 4, 4) and dpi.shape == (3, 4)
    np.testing.assert_allclose(E.sum(axis=1), 1.0, rtol=0, atol=5e-16)
    np.testing.assert_allclose(pi.sum(), 1.0, rtol=0, atol=5e-16)
    np.testing.assert_allclose(dE.sum(axis=2), 0.0, rtol=0, atol=5e-16)
    np.testing.assert_allclose(dpi.sum(axis=1), 0.0, rtol=0, atol=5e-16)


@pytest.mark.parametrize("logits", LOGITS)
def test_the_derivatives_of_several_pairs_in_a_row_are_exact(logits):
    mp = pytest.importorskip("mpmath")
    hd = _several_in_a_row()
    eta_e, eta_pi = hd.split(np.array(logits))
    E, dE = hd.emission(eta_e)
    pi, dpi = hd.initial(eta_pi)

    def softmax(etas, whole):
        """The first (logit 0) and the others' shares of ``whole``, and
        their derivatives by each logit (one row each)."""
        w = [mp.mpf(1)] + [mp.exp(mp.mpf(float(v))) for v in etas]
        total = mp.fsum(w)
        p = [v / total for v in w]
        d = [
            [whole * p[a] * ((a == b) - p[b]) for a in range(len(w))]
            for b in range(1, len(w))
        ]
        return [whole * v for v in p], d

    with mp.workdps(60):
        expected, dexpected = np.eye(4), np.zeros((6, 4, 4))
        expected[1, 2] = 0.15
        for row, cols, where, whole in (
            (0, [0, 1, 2, 3], [0, 1, 2], mp.mpf(1)),
            (1, [1, 0, 3], [3, 4], 1 - mp.mpf(0.15)),
            (2, [2, 1], [5], mp.mpf(1)),
        ):
            p, d = softmax(eta_e[where], whole)
            expected[row, cols] = [float(v) for v in p]
            for j, by in zip(where, d):
                dexpected[j, row, cols] = [float(v) for v in by]
        p, d = softmax(eta_pi, mp.mpf(1))
        start = [float(v) for v in p]
        dstart = [[float(v) for v in by] for by in d]
    np.testing.assert_allclose(E, expected, rtol=1e-13, atol=1e-300)
    np.testing.assert_allclose(pi, start, rtol=1e-13, atol=1e-300)
    np.testing.assert_allclose(dE, dexpected, rtol=0, atol=5e-16)
    np.testing.assert_allclose(dpi, dstart, rtol=0, atol=5e-16)
