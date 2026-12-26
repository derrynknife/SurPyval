"""The pytensor likelihoods with a unit whose window has next to no chance:
the log survival to a late entry is in the unit's row and in its window, and
beside it the other rows were lost. A unit found failed after such an entry
says nothing, so the likelihood is that of the others."""

import numpy as np
import pytest

import surpyval as sp

pt = pytest.importorskip("pytensor.tensor")
pytensor = pytest.importorskip("pytensor")

from surpyval.pymc import (  # noqa: E402
    log_likelihood,
    mixture_log_likelihood,
)

INF = np.inf
X, C, N = [4.0, 5.0, 5.5, 6.0], [0, 0, 0, 1], [1, 2, 1, 3]
Z = [[0.0], [1.0], [1.0], [0.0]]


def with_late(entry):
    return dict(
        x=[*X, entry + 0.2],
        c=[*C, -1],
        n=[*N, 2],
        tl=[*[-INF] * 4, entry],
    )


def value_and_slopes(term, variables, at):
    out = [term, *pytensor.grad(term, variables)]
    got = pytensor.function(variables, out)(*at)
    return np.concatenate([np.ravel(v) for v in got])


@pytest.mark.parametrize("entry", [24.0, 60.0])
@pytest.mark.parametrize(
    "name, own",
    [
        ("Gumbel", (5.636, 0.792)),
        ("Gumbel", (5.0, 0.3)),
        ("Weibull", (5.0, 12.0)),
        ("Gompertz", (2.0, 1e-3)),
    ],
)
def test_a_unit_that_failed_after_a_late_entry(name, own, entry):
    dist = getattr(sp, name)
    names = dist.parameter_names
    if name == "Weibull" and entry == 24.0:
        entry = 40.0
    variables = [pt.dscalar(p) for p in names]
    params = dict(zip(names, variables))
    late = log_likelihood(dist, **with_late(entry), **params)
    others = log_likelihood(dist, x=X, c=C, n=N, **params)
    ours = value_and_slopes(late, variables, own)
    assert ours == pytest.approx(
        value_and_slopes(others, variables, own), rel=1e-12
    )
    data = sp.SurpyvalData(X, C, N)
    assert -ours[0] == pytest.approx(
        dist._neg_ll_func(data, *own, 0, 0, 1), rel=1e-12
    )


@pytest.mark.parametrize("kind", ["PH", "AFT"])
def test_regressions(kind):
    fitter = getattr(sp, kind)(sp.Gumbel if kind == "PH" else sp.Gompertz)
    names = fitter.dist.parameter_names
    variables = [pt.dscalar(p) for p in [*names, "coef_0"]]
    params = dict(zip([*names, "coef_0"], variables))
    own = (5.0, 0.4, 0.3) if kind == "PH" else (2.0, 1e-3, 0.3)
    late = log_likelihood(fitter, **with_late(60.0), Z=[*Z, [1.0]], **params)
    others = log_likelihood(fitter, x=X, c=C, n=N, Z=Z, **params)
    assert value_and_slopes(late, variables, own) == pytest.approx(
        value_and_slopes(others, variables, own), rel=1e-12
    )


@pytest.mark.parametrize("sigma", [(0.5, 0.9), (0.05, 0.5)])
def test_a_mixture(sigma):
    """The second sigmas put a component's survival to the entry at 0."""
    mu, s = pt.dvector("mu"), pt.dvector("sigma")
    model = dict(weights=np.array([0.4, 0.6]), mu=mu, sigma=s)
    late = mixture_log_likelihood(sp.Gumbel, **with_late(60.0), **model)
    others = mixture_log_likelihood(sp.Gumbel, x=X, c=C, n=N, **model)
    at = [np.array([4.0, 5.6]), np.array(sigma)]
    assert value_and_slopes(late, [mu, s], at) == pytest.approx(
        value_and_slopes(others, [mu, s], at), rel=1e-12
    )


def test_every_kind_of_row_and_both_ends():
    """Against the formulas with 60 digits. A normal life is the same read
    backwards, where the windows end long before the others failed."""
    mpmath = pytest.importorskip("mpmath")
    M = mpmath.mpf
    rows = [
        (4.0, 4.0, 0, 1, -INF, INF),
        (5.0, 5.0, 1, 2, -INF, INF),
        (31.02, 31.02, 0, 1, 31.0, INF),
        (31.0, 31.02, 2, 2, 31.0, INF),
        (31.02, 31.02, 1, 1, 31.0, INF),
        (31.03, 31.03, -1, 1, 31.0, 31.05),
        (31.01, 31.01, 1, 3, 31.0, 31.05),
    ]
    mu, sigma = 5.0, 0.15

    def survival(x):
        if np.isinf(x):
            return M(x < 0)
        return mpmath.erfc((M(x) - M(mu)) / M(sigma) / mpmath.sqrt(2)) / 2

    with mpmath.workdps(60):
        right = 0
        for low, high, c, n, tl, tr in rows:
            if c == 0:
                chance = mpmath.npdf(M(low), M(mu), M(sigma))
            else:
                opens, closes = tl if c == -1 else low, tr if c == 1 else high
                chance = survival(opens) - survival(closes)
            right += n * mpmath.log(chance / (survival(tl) - survival(tr)))
        right = float(right)
    low, high, c, n, tl, tr = (np.array(v) for v in zip(*rows))
    x = [[a, b] if k == 2 else a for a, b, k in zip(low, high, c)]
    back = [[-b, -a] if k == 2 else -a for a, b, k in zip(low, high, c)]
    turned = np.where(np.abs(c) == 1, -c, c)
    for data, centre in (
        (dict(x=x, c=c, n=n, tl=tl, tr=tr), mu),
        (dict(x=back, c=turned, n=n, tl=-tr, tr=-tl), -mu),
    ):
        term = log_likelihood(sp.Normal, mu=centre, sigma=sigma, **data)
        assert float(term.eval()) == pytest.approx(right, rel=1e-9)
