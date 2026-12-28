"""Two proofs that a fit with a frailty is the maximum, by different arguments
and with no code in common, on the same samples: ceilings that each touch the
best log-likelihood at one variance (``utils.frailty_proof``), and chords
between two of them (``frailty._variance_proof``). Seeds were fixed first."""

import numpy as np
import pytest

from surpyval.utils.frailty_proof import (
    Gamma,
    Histories,
    InverseGaussian,
    LogNormal,
    Windows,
    prove,
)

_WHERE = "surpyval.univariate.regression.frailty."
chords = pytest.importorskip(_WHERE + "_variance_proof")
others = pytest.importorskip(_WHERE + "_other_variance_proof")

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
LAWS = {
    "gamma": Gamma,
    "lognormal": LogNormal,
    "inverse_gaussian": InverseGaussian,
}


def sample(rng, single):
    """Units in groups, each watched from age 0 under a power law, with a
    covariate; at most one event each where ``single``. As each proof reads
    them: ``(a, b, coefficient)`` with ``exp(a + b log x + c z)`` the density
    of the expected events over the log of age, and with it the expected
    events themselves."""
    G = int(rng.integers(4, 13))
    group = np.repeat(np.arange(G), rng.integers(1, 4, G))
    m = group.size
    u = rng.gamma(1 / 0.7, 0.7, G) if rng.random() < 0.7 else np.ones(G)
    z, end = rng.normal(size=m), rng.uniform(-1.0, 0.0, m)
    mass = 2.0 * u[group] * np.exp(0.4 * z + 1.3 * end)
    if single:
        age = np.log(rng.exponential(size=m) / (mass / np.exp(1.3 * end)))
        age = age / 1.3
        n, stop = (age <= end).astype(int), np.minimum(age, end)
        unit, at = np.flatnonzero(n), stop[n > 0]
    else:
        n, stop = rng.poisson(mass), end
        unit = np.repeat(np.arange(m), n)
        at = end[unit] + np.log(rng.uniform(size=unit.size)) / 1.3
    D = np.bincount(group, n, minlength=G)
    S = np.array([n.sum(), at.sum(), z[unit].sum()], dtype=float)
    X = np.column_stack([np.ones(m), np.zeros(m), z])
    mine = Histories(
        S,
        D,
        Windows(np.full(m, -np.inf), stop, X, np.ones(m, dtype=int), group),
    )
    theirs = chords.Atoms(
        np.column_stack([np.ones(m), stop, z]),
        np.zeros(m),
        group,
        D,
        S,
        {1: float(n.sum())},
        np.array([0]),
        np.array([True, False, False]),
    )
    return mine, theirs


def moved(phi):
    """From the first's coordinates to the second's."""
    return np.r_[phi[0] - np.log(phi[1]), phi[1:]]


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("law", LAWS)
def test_the_two_proofs_agree(law, single):
    rng = np.random.default_rng(20270105)
    at = np.r_[0.0, np.geomspace(1e-3, 30.0, 25)]
    proven = compared = 0
    for _ in range(16):
        h, atoms = sample(rng, single)
        if h.n.sum() < 4:
            continue
        family = LAWS[law](h)
        with np.errstate(all="ignore"):
            best = family.ceilings(np.tile([0.5, 1.0, 0.0], (at.size, 1)), at)
        if best is None:
            continue
        # The best variance, to the rounding of the likelihood
        k = int(np.argmax(best.value))
        lo, hi = at[max(k - 1, 0)], at[min(k + 1, at.size - 1)]
        for _ in range(60 if k else 0):
            a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
            pair = family.ceilings(best.phi[[k, k]], np.array([a, b])).value
            lo, hi = (a, hi) if pair[1] > pair[0] else (lo, b)
        theta = 0.5 * (lo + hi) if k else 0.0
        phi = family.ceilings(best.phi[[k]], np.array([theta])).phi[0]

        one = prove(family, phi, theta)

        def two(phi, theta):
            with np.errstate(all="ignore"):
                if law == "gamma":
                    return chords.ceiling(atoms, moved(phi), theta)
                return others.cover(atoms, law, moved(phi), theta)

        other = two(phi, theta)
        # Neither proves what the other says is beaten
        assert not (one.gap is not None and other.better is not None)
        assert not (other.gap is not None and one.better is not None)
        proven += one.gap is not None and other.gap is not None
        if one.gap is None or other.gap is None:
            continue
        # A worse point: neither proves it
        off = 1.5 * theta if theta else 0.5
        there = family.ceilings(phi[None], np.array([off]))
        if best.value.max() - there.value[0] > 1e-4:
            assert prove(family, there.phi[0], off).gap is None
            assert two(there.phi[0], off).gap is None
        # The best log-likelihood at each variance, by the solver of each
        if law == "gamma":
            nu = 1.0 / at[1:]
            P, _ = chords._solve_at(atoms, moved(phi), theta, nu, np.inf)
            tops = P + chords._rising(atoms.D, nu)
            less = float(tops[10] - best.value[11])
            gap = tops - best.value[1:] - less
            assert np.all(np.abs(gap) <= 1e-6)
            compared += 1
    assert proven >= 10
    assert compared >= 10 or law != "gamma"
