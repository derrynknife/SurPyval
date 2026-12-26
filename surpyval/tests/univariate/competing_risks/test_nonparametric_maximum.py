"""What the non-parametric competing-risks and multi-state estimates claim of
their maximum, against likelihoods written from the rows on random samples
(seeds fixed before the results were seen)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import MultiState
from surpyval.univariate.competing_risks import CompetingRisks
from surpyval.univariate.competing_risks.nonparametric import _ic_npmle
from surpyval.utils.maximum_proof import PROVEN_WITHIN


def _incidences(model, times, causes):
    """The mass of each cause (a row) at each of the ``times``."""
    cif = np.array([model.cif(times, k) for k in causes])
    return np.diff(np.c_[np.zeros(len(causes)), cif], axis=1)


@pytest.mark.parametrize("seed", range(6))
def test_aalen_johansen_is_the_most_likely_pair_of_incidences(seed):
    rng = np.random.default_rng([500, seed])
    x = rng.integers(1, 8, 16).astype(float)
    tl = np.where(rng.random(16) < 0.5, rng.integers(0, 7, 16), 0.0)
    e = rng.choice(np.array(["a", "b", None], dtype=object), 16)
    keep = tl < x
    x, tl, e = x[keep], tl[keep], e[keep]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = CompetingRisks.fit(x, e, tl=tl, how="Kaplan-Meier")
    none = any("No finite maximum" in str(w.message) for w in caught)
    assert none == (model.maximum == "no finite maximum")
    times = np.arange(1.0, 8.0)
    causes = [k for k in ("a", "b") if k in model.event_idx_map]

    def likely(mass):
        # mass[draw, cause, time], what is left after the last time not in it
        left = 1 - np.cumsum(mass.sum(1), axis=1)
        left = np.c_[np.ones(len(left)), left]
        out = 0
        with np.errstate(all="ignore"):
            for xi, ei, ti in zip(x.astype(int), e, tl.astype(int)):
                top = left[:, xi]
                if ei is not None:
                    top = mass[:, causes.index(ei), xi - 1]
                out = out + np.log(top) - np.log(left[:, ti])
        return out

    mine = _incidences(model, times, causes)[None]
    if none:
        assert not np.isfinite(likely(mine)[0])
        return
    assert (model.maximum, model.maximum_gap) == ("verified", 0.0)
    q = rng.dirichlet(np.full(7 * len(causes) + 1, 0.4), 4000)[:, :-1]
    others = q.reshape(-1, len(causes), 7)
    # (and beside the estimate, which few random ones are)
    near = 0.98 * mine + 0.02 * others
    top = max(np.nanmax(likely(others)), np.nanmax(likely(near)))
    assert top <= likely(mine)[0] + 1e-9
    again = sp.from_dict(model.to_dict())
    assert (again.maximum, again.maximum_gap) == ("verified", 0.0)


def test_incidences_that_end_before_an_entry_have_no_maximum():
    with pytest.warns(UserWarning, match="No finite maximum: every unit at"):
        model = CompetingRisks.fit([1, 3, 5], ["a", "b", "a"], tl=[0, 0, 4])
    assert (model.maximum, model.maximum_gap) == ("no finite maximum", None)


def _windows(rng, N, masked=0.1):
    lo = rng.integers(0, 8, N).astype(float)
    hi = lo + rng.integers(1, 5, N)
    e = rng.choice(np.array(["a", "b", "c"], dtype=object), N)
    e[rng.random(N) < masked] = None
    right = rng.random(N) < 0.2
    hi[right], e[right] = np.inf, None
    return np.c_[lo, hi], e


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("N", [6, 40, 400])
def test_interval_censored_incidences_are_proven(seed, N):
    rng = np.random.default_rng([600, seed, N])
    x, e = _windows(rng, N)
    model = CompetingRisks.fit(x, e, masked="include")
    assert model.maximum == "verified" and model.converged
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    again = sp.from_dict(model.to_dict())
    assert again.maximum_gap == model.maximum_gap
    # A search of its own, over a mass for each cause at each half hour
    at = np.r_[np.arange(0.5, 13), 99.0]
    causes = list(model.event_idx_map)
    held = np.array(
        [
            [(lo < t <= hi) and (k is None or k == c) for c in causes]
            for (lo, hi), k in zip(x, e)
            for t in at
        ]
    ).reshape(N, -1)
    P = rng.dirichlet(np.ones(held.shape[1]), 5)
    for _ in range(300):
        P = P * ((1 / (P @ held.T)) @ held) / N
    best = np.log(P @ held.T).sum(1).max()
    assert best <= model.log_likelihood + model.maximum_gap + 1e-9


def test_a_search_that_stops_short_is_taken_to_the_maximum():
    x, e = _windows(np.random.default_rng(700), 200)
    full = CompetingRisks.fit(x, e, masked="include")
    short = CompetingRisks.fit(x, e, masked="include", max_iter=1)
    assert short.maximum == "verified"
    gap = full.log_likelihood - short.log_likelihood
    assert abs(gap) <= PROVEN_WITHIN


def test_the_ceiling_is_over_any_masses():
    rng = np.random.default_rng(800)
    x, e = _windows(rng, 30)
    s = CompetingRisks.fit(x, e, masked="include")._structure
    K = s.A.shape[1]
    Q = rng.dirichlet(np.full(K, 0.5), 300)
    best = max(_ic_npmle._loglik(s.A, s.n, q) for q in Q)
    best = max(best, _ic_npmle.fit_masses(s).loglik)
    for p in rng.dirichlet(np.ones(K), 50):
        gap = _ic_npmle.most_below(s.A, s.n, p)
        assert best <= _ic_npmle._loglik(s.A, s.n, p) + gap + 1e-9


def test_a_cause_that_was_not_recorded_can_leave_the_masses_free():
    x = [[1, 1], [2, 3], [5, 5]]
    model = CompetingRisks.fit(x, ["a", None, "b"], masked="include")
    assert model.maximum == "verified"
    s = model._structure
    p = _ic_npmle.fit_masses(s).p
    free = _ic_npmle.undetermined(s, p)
    assert (s.lower[free] == 2).all() and free.sum() == 2
    np.testing.assert_allclose(p[free].sum(), 1 / 3)
    # All of that third from one cause is as likely
    q = p.copy()
    q[np.flatnonzero(free)] = [1 / 3, 0]
    assert _ic_npmle._loglik(s.A, s.n, q) == pytest.approx(
        model.log_likelihood, abs=1e-12
    )


def test_a_multi_state_estimate_is_the_most_likely_process():
    rng = np.random.default_rng(900)
    # up -> down -> up, and either to scrapped
    x = [2.0, 5, 7, 3, 6, 4, 9, 9]
    tl = [0.0, 2, 5, 0, 3, 0, 4, 1]
    state = ["up", "down", "up", "up", "down", "up", "down", "up"]
    e = ["down", "up", "scrapped", "down", None, "down", "scrapped", None]
    model = MultiState.fit(x, e, state, tl=tl)
    assert (model.maximum, model.maximum_gap) == ("verified", 0.0)

    def likely(chance):
        # chance[from][to] at each event time
        out = 0.0
        for xi, ti, g, h in zip(x, tl, state, e):
            for j, t in enumerate(model.t):
                if ti < t < xi or (t == xi and h is None):
                    out += np.log1p(-sum(v[j] for v in chance[g].values()))
                elif t == xi:
                    out += np.log(chance[g][h][j])
        return out

    states = model.states
    fitted = {
        g: {
            h: model.dA[:, a, b]
            for b, h in enumerate(states)
            if a != b and model.d[a, b].any()
        }
        for a, g in enumerate(states)
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        best = likely(fitted)
        for _ in range(500):
            moved = {
                g: {
                    h: np.clip(v + rng.normal(0, 0.05, v.size), 0, 1)
                    for h, v in to.items()
                }
                for g, to in fitted.items()
            }
            value = likely(moved)
            assert not value > best + 1e-9
