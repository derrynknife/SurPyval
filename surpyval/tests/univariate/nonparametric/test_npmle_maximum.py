"""What ``Turnbull`` and ``KaplanMeier`` claim of their maximum: the ceilings
of ``_npmle_proof`` against likelihoods written directly from the rows, on
random small samples whose seeds were fixed before the results were seen."""

import itertools
import pickle
import warnings
from fractions import Fraction
from importlib import import_module

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.nonparametric import _npmle_proof as proof
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence
from surpyval.utils.maximum_check import existence
from surpyval.utils.maximum_proof import PROVEN_WITHIN


def _structure(rng, kind):
    """Random supports in windows over a few pieces."""
    K, N = int(rng.integers(2, 9)), int(rng.integers(2, 10))
    ends = np.sort(rng.integers(0, K, (N, 4)), axis=1)
    wl, lo, hi, wh = ends.T
    if kind == "none":
        wl, wh = np.zeros(N, int), np.full(N, K - 1)
    elif kind == "left":
        wh = np.full(N, K - 1)
    elif kind == "right":
        wl = np.zeros(N, int)
    elif kind == "exact":
        hi = lo
    return lo, hi, wl, wh, rng.integers(1, 5, N).astype(float), K


def _direct(lo, hi, wl, wh, n, P):
    """The log-likelihood of each row of ``P``, a sum a unit."""
    out = np.zeros(len(P))
    for a, b, c, d, m in zip(lo, hi, wl, wh, n):
        inside, seen = P[:, a : b + 1].sum(1), P[:, c : d + 1].sum(1)
        out += m * (np.log(inside) - np.log(seen))
    return out


def _search(rows, rng, starts=12, steps=400):
    """The highest likelihood that the EM of the truncated likelihood climbs
    to from random starts, written with matrices from the rows."""
    lo, hi, wl, wh, n, K = rows
    at = np.arange(K)
    A = ((lo[:, None] <= at) & (at <= hi[:, None])).astype(float)
    W = ((wl[:, None] <= at) & (at <= wh[:, None])).astype(float)
    P = rng.dirichlet(np.ones(K), starts)
    for _ in range(steps):
        s, w = P @ A.T, P @ W.T
        d = P * ((n / s) @ A + (n / w).sum(1)[:, None] - (n / w) @ W)
        P = d / d.sum(1)[:, None]
    return P, _direct(lo, hi, wl, wh, n, P)


@pytest.mark.parametrize("seed", range(20))
def test_sums_over_runs_are_the_sums(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    K = int(rng.integers(1, 40))
    lo, hi = rng.integers(0, K, (2, 30))
    hi = np.where(rng.random(30) < 0.5, np.maximum(lo, hi), hi)
    v, w = rng.random(K) * 10.0 ** rng.integers(-9, 3, K), rng.random(30)
    for most in (0, 1000):
        # (by blocks alone, and with the cumulative sums)
        monkeypatch.setattr(proof, "MOST_CUMULATED", most)
        runs = proof.Runs(lo, hi, K)
        assert runs.slack < 100 * np.finfo(float).eps
        for i, total in enumerate(runs.sums(v)):
            exact = sum(map(Fraction, v[lo[i] : hi[i] + 1]), Fraction(0))
            assert abs(Fraction(total) - exact) <= exact * Fraction(runs.slack)
        cover = runs.cover(w)
        highest, least = runs.highest(w), runs.least(v)
        for k in range(K):
            held = w[(lo <= k) & (k <= hi)]
            exact = sum(map(Fraction, held), Fraction(0))
            assert abs(Fraction(cover[k]) - exact) <= (
                exact * Fraction(runs.slack)
            )
            assert highest[k] == max(held, default=0.0)
        for i in range(30):
            assert least[i] == min(v[lo[i] : hi[i] + 1], default=np.inf)


@pytest.mark.parametrize("kind", ["none", "left", "right", "exact", "any"])
@pytest.mark.parametrize("seed", range(4))
def test_no_distribution_is_above_the_ceiling(kind, seed):
    # From any masses, good or bad, the ceiling is over every distribution
    rng = np.random.default_rng([seed, len(kind)])
    offered = 0
    for _ in range(60):
        rows = _structure(rng, kind)
        *data, K = rows
        P, high = _search(rows, rng, 6, 100)
        p = P[0] if rng.random() < 0.5 else rng.dirichlet(np.ones(K))
        gap = proof.prove(*data, p, move=False).gap
        if gap is None:
            continue
        offered += 1
        Q = np.vstack([P, rng.dirichlet(np.full(K, 0.3), 200) + 1e-12])
        best = np.max(_direct(*data, Q))
        assert best <= _direct(*data, p[None])[0] + gap + 1e-9
        assert best >= high.max() - 1e-9
    assert offered >= (60 if kind in ("none", "left", "right") else 5)


@pytest.mark.parametrize("kind", ["none", "left", "right", "exact", "any"])
@pytest.mark.parametrize("seed", range(4))
def test_masses_that_stop_short_are_taken_to_the_maximum(kind, seed):
    rng = np.random.default_rng([100, seed, len(kind)])
    proven = there = 0
    for _ in range(40):
        rows = _structure(rng, kind)
        *data, K = rows
        if npmle_existence(*rows)[0] != "exists":
            continue
        there += 1
        start = _search(rows, rng, 1, 30)[0][0]
        before = _direct(*data, start[None])[0]
        answer = proof.prove(*data, start)
        after = _direct(*data, answer.p[None])[0]
        assert after >= before - 1e-9
        if answer.gap is None:
            assert kind == "any"
            continue
        proven += 1
        assert 0 <= answer.gap <= PROVEN_WITHIN
        _, high = _search(rows, rng)
        assert high.max() <= after + answer.gap + 1e-9
    assert there and (proven == there or kind == "any" and proven)


@pytest.mark.parametrize("seed", range(6))
def test_what_is_left_out_changes_no_maximum(seed):
    rng = np.random.default_rng([200, seed])
    settled = 0
    for _ in range(150):
        rows = _structure(rng, "any")
        *data, K = rows
        if npmle_existence(*rows)[0] != "undetermined":
            continue
        verdict = proof.settle(*rows)
        known = {"exists": True, "not unique": True, "does not exist": False}
        assert proof.has_maximum(*rows)[0] is known.get(verdict)
        settled += verdict != "undetermined"
        P, high = _search(rows, rng, 4, 1000)
        answer = proof.prove(*data, P[0])
        if answer.gap is None or answer.gap > PROVEN_WITHIN:
            continue
        top = _direct(*data, answer.p[None])[0] + answer.gap
        assert high.max() <= top + 1e-9
        seen = [answer.p[a : b + 1].sum() for a, b in zip(*data[2:4])]
        if verdict in ("exists", "not unique") and answer.gap < 1e-9:
            # nothing is gained by taking the mass out of a window
            assert min(seen) > 1e-4
        if verdict == "does not exist":
            assert min(seen) < 1e-4
    assert settled


# 19 units with two peaks: the module docstring's example
TWO_PEAKS = {
    "xl": [3] * 6 + [2] * 7 + [1] * 4 + [0] * 2,
    "xr": [4] * 6 + [4] * 7 + [3] * 4 + [2] * 2,
    "c": [2] * 19,
    "tl": [1] * 13 + [-np.inf] * 6,
    "tr": [4] * 13 + [np.inf] * 4 + [3] * 2,
}


def test_censored_units_in_closed_windows_can_have_two_peaks():
    model = sp.Turnbull.fit(**TWO_PEAKS, turnbull_estimator="Kaplan-Meier")
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    np.testing.assert_allclose(model.sf([1, 2, 3, 4]), [0.75, 0.75, 0.5, 0])

    def value(a, b, c, d):
        return (
            6 * np.log(d / (b + c + d))
            + 7 * np.log((c + d) / (b + c + d))
            + 4 * np.log(b + c)
            + 2 * np.log((a + b) / (a + b + c))
        )

    fitted = np.array([0.25, 0, 0.25, 0.5])
    other = np.array([0, 2, 0.25, 6.75]) / 9
    assert value(*fitted) == pytest.approx(-9.3643, abs=1e-4)
    assert value(*other) == pytest.approx(-9.2660, abs=1e-4)
    # each is a peak: every distribution close by is less likely
    rng = np.random.default_rng(3)
    for peak in (fitted, other):
        near = np.maximum(peak + rng.normal(0, 1e-3, (2000, 4)), 0)
        near /= near.sum(1)[:, None]
        assert max(value(*q) for q in near) < value(*peak) + 1e-7


def _late_entries(rng, N):
    x = rng.integers(1, 9, N).astype(float)
    tl = np.where(rng.random(N) < 0.6, rng.integers(0, 8, N), 0.0)
    keep = tl < x
    return x[keep], rng.integers(0, 2, N)[keep], tl[keep]


@pytest.mark.parametrize("seed", range(8))
def test_kaplan_meier_is_the_most_likely_curve(seed):
    rng = np.random.default_rng([300, seed])
    x, c, tl = _late_entries(rng, 14)
    if not (c == 0).any():
        return
    model = sp.KaplanMeier.fit(x, c=c, tl=tl)
    none = model.maximum == "no finite maximum"

    def likely(sf):
        # sf at 0, 1, .., 8 of each curve, one a row
        end = sf[:, x.astype(int)]
        before = sf[:, x.astype(int) - 1]
        with np.errstate(all="ignore"):
            terms = np.where(c == 0, before - end, end) / (
                sf[:, tl.astype(int)]
            )
            return np.log(terms).sum(1)

    curve = np.concatenate([[1.0], model.sf(np.arange(1, 9))])
    entered = curve[tl.astype(int)]
    if none:
        # a unit entered where the curve is 0 already
        assert model.maximum_gap is None and entered.min() == 0
        return
    assert (model.maximum, model.maximum_gap) == ("verified", 0.0)
    P = rng.dirichlet(np.full(9, 0.4), 4000)
    sf = 1 - np.cumsum(P, axis=1)
    others = np.column_stack([np.ones(len(sf)), sf[:, :8]])
    mine = likely(curve[None])[0]
    assert np.nanmax(likely(others)) <= mine + 1e-9
    # (nor is the exponential of the Nelson-Aalen estimate above it)
    hazard = sp.NelsonAalen.fit(x, c=c, tl=tl)
    assert (hazard.maximum, hazard.maximum_gap) == ("not applicable", None)
    other = np.concatenate([[1.0], hazard.sf(np.arange(1, 9))])
    assert likely(other[None])[0] < mine
    # and the search finds the same
    found = sp.Turnbull.fit(x, c=c, tl=tl, turnbull_estimator="Kaplan-Meier")
    assert found.maximum == "verified" and found.maximum_gap <= PROVEN_WITHIN


def test_kaplan_meier_that_ends_before_an_entry_has_no_maximum():
    with pytest.warns(UserWarning, match="reaches 0 at 3, .* Before 3 the"):
        model = sp.KaplanMeier.fit([1, 3, 5, 6], tl=[0, 0, 4, 4])
    assert (model.maximum, model.maximum_gap) == ("no finite maximum", None)
    assert sp.from_dict(model.to_dict()).maximum == "no finite maximum"
    with pytest.warns(UserWarning, match="reaches 0 at 3"):
        weighted = sp.KaplanMeier.fit(
            [1, 3, 5, 6], tl=[0, 0, 4, 4], w=[0.3, 0.1, 0.7, 0.2]
        )
    assert weighted.maximum == "no finite maximum"
    with pytest.warns(
        UserWarning,
        match="No finite maximum: the Turnbull.*far from the truth",
    ):
        found = sp.Turnbull.fit([1, 3, 5, 6], tl=[0, 0, 4, 4])
    assert found.maximum == "no finite maximum"


def test_with_late_entry_the_counts_can_leave_many_best_curves():
    """Found failed at 2, last seen running at 1, and entered at 1 and still
    running at 2: S(2) is a half, and S(1) is free unless a second unit was
    last seen at 1 (docs/proofs/nonparametric.rst, Theorem 26)."""

    def surviving(seen_at_1):
        model = sp.Turnbull.fit(
            [2, 1, 2],
            c=[-1, 1, 1],
            n=[1, seen_at_1, 1],
            tl=[-np.inf, -np.inf, 1],
            turnbull_estimator="Kaplan-Meier",
        )
        assert model.maximum == "verified"
        return model.sf([1.0, 2.0])

    assert surviving(1)[1] == pytest.approx(0.5, abs=1e-6)
    assert 0.5 <= surviving(1)[0] <= 1.0
    np.testing.assert_allclose(surviving(2), [1.0, 0.5], atol=1e-6)


def test_the_proof_is_of_the_curve_that_is_reported():
    x, c = [2, 3, 3, 4, 5, 6], [0, 1, 0, 0, 1, 0]
    mle = sp.Turnbull.fit(x, c=c, turnbull_estimator="Kaplan-Meier")
    assert mle.maximum == "verified"
    assert sp.from_dict(mle.to_dict()).maximum_gap == mle.maximum_gap
    for option in ("Nelson-Aalen", "Fleming-Harrington"):
        other = sp.Turnbull.fit(x, c=c, turnbull_estimator=option)
        assert (other.maximum, other.maximum_gap) == ("not applicable", None)
    # Old files say what is known of their curve
    old = mle.to_dict()
    del old["maximum"], old["maximum_gap"]
    assert sp.from_dict(old).maximum == "unknown"


def _windowed(rng, N, kind):
    life = rng.weibull(1.5, 8 * N) * 10
    tl = np.where(rng.random(8 * N) < 0.6, rng.uniform(0, 8, 8 * N), -np.inf)
    tr = np.where(rng.random(8 * N) < 0.6, rng.uniform(6, 25, 8 * N), np.inf)
    if "l" not in kind:
        tl[:] = -np.inf
    if "r" not in kind:
        tr[:] = np.inf
    seen = np.flatnonzero((life > tl) & (life <= tr))[:N]
    life, tl, tr = life[seen], tl[seen], tr[seen]
    xl, xr, c = life.copy(), life.copy(), np.zeros(N, int)
    if "c" in kind:
        some = rng.random(N) < 0.5
        period = np.floor(life / 2) * 2
        xl[some] = np.maximum(period, tl)[some]
        xr[some] = np.minimum(period + 2, tr)[some]
        c[some] = 2
    return {"xl": xl, "xr": xr, "c": c, "tl": tl, "tr": tr}


@pytest.mark.parametrize("kind", ["lc", "rc", "lr"])
@pytest.mark.parametrize("N", [8, 40, 160])
def test_truncated_fits_are_proven(kind, N):
    # The EM alone stopped at its 1,000 steps on many of these
    for seed in range(4):
        data = _windowed(np.random.default_rng([400, seed, N]), N, kind)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = sp.Turnbull.fit(**data, turnbull_estimator="Kaplan-Meier")
        said = [str(w.message) for w in caught]
        if model.npmle == "does not exist":
            assert model.maximum == "no finite maximum"
            assert any(m.startswith("No finite maximum") for m in said)
            continue
        assert model.maximum == "verified" and model.converged
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
        assert not any("did not converge" in m for m in said)


def test_without_truncation_the_masses_are_the_same_at_every_maximum():
    # The rows' probabilities, which every maximum shares, fix the masses of
    # the innermost intervals: their columns are independent
    from surpyval.univariate.nonparametric.turnbull import _Cliques

    rng = np.random.default_rng(500)
    for _ in range(300):
        lo, hi, _, _, n, K = _structure(rng, "none")
        cliques = _Cliques(lo, hi, n, K)
        at = np.arange(cliques.K)
        held = (cliques.lo[:, None] <= at) & (at <= cliques.hi[:, None])
        total = np.vstack([held, np.ones(cliques.K)])
        assert np.linalg.matrix_rank(total) == cliques.K


def test_with_weights_the_gap_is_that_of_the_weights_given():
    x, c = np.array([[1, 5], [2, 3], [3, 6], [1, 8], [9, 10]]), [2] * 5
    w = np.array([1.0, 2.0, 0.5, 1.5, 1.0])
    a, b = (
        sp.Turnbull.fit(x, c=c, w=v, turnbull_estimator="Kaplan-Meier")
        for v in (w, 100 * w)
    )
    assert a.maximum == b.maximum == "verified"
    assert b.maximum_gap == pytest.approx(100 * a.maximum_gap, rel=0.5)


def test_an_em_asked_for_by_name_is_left_where_it_stops():
    rng = np.random.default_rng(7)
    xl = rng.uniform(0, 10, 300)
    data = {"xl": xl, "xr": xl + rng.uniform(0, 5, 300), "c": [2] * 300}
    options = {"turnbull_estimator": "Kaplan-Meier", "max_iter": 50}
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        short = sp.Turnbull.fit(**data, **options, turnbull_algorithm="EM")
    assert (short.maximum, short.maximum_gap) == ("unverified", None)
    assert not short.converged


def test_a_unit_that_says_nothing_can_leave_no_maximum():
    # Seen only if it failed by 1, as it did: its likelihood is 1 as long as
    # there is a chance of that at all, which the second would have at 0
    data = {"xl": [0, 1], "xr": [1, 2], "c": [2, 2], "tr": [1, 2]}
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Turnbull.fit(**data, turnbull_estimator="Kaplan-Meier")
    assert model.npmle == "does not exist"
    # The same with a window closed on both sides beside it
    lo, hi = np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2])
    wl, wh = np.array([0, 0, 0, 1]), np.array([0, 1, 2, 3])
    rows = (lo, hi, wl, wh, np.ones(4), 4)
    assert proof.settle(*rows) == "does not exist"


@pytest.mark.parametrize("v, there_is_one", [(1, False), (30, True)])
def test_the_counts_can_decide_whether_there_is_a_maximum(v, there_is_one):
    """Theorem 13 of docs/proofs/nonparametric.rst."""
    lo, hi = np.array([0, 1, 0, 3]), np.array([0, 2, 0, 3])
    wl, wh = np.array([0, 0, 0, 2]), np.array([3, 3, 1, 3])
    n = np.array([1.0, 1, v, 4])
    assert proof.has_maximum(lo, hi, wl, wh, n, 4)[0] is None
    edge = (1 + v) ** (1 + v) / (2 + v) ** (2 + v)
    P = np.random.default_rng(1).dirichlet(np.full(4, 0.4), 20000) + 1e-9
    P = np.vstack([P, [1 / 3, 0, 1 / 12, 7 / 12]])
    best = np.exp(_direct(lo, hi, wl, wh, n, P).max())
    assert (best > edge) == there_is_one


def test_the_two_peaks_as_fractions():
    """Theorem 16 of docs/proofs/nonparametric.rst."""
    lo, hi = np.array([3, 2, 1, 0]), np.array([3, 3, 2, 1])
    wl, wh, n = np.array([1, 1, 0, 0]), np.array([3, 3, 3, 2]), [6, 7, 4, 2]

    def of(p, slopes=False):
        value, D = Fraction(1), [Fraction(0)] * 4
        for a, b, c, d, m in zip(lo, hi, wl, wh, n):
            inside, seen = sum(p[a : b + 1]), sum(p[c : d + 1])
            value *= (inside / seen) ** m
            for k in range(4):
                D[k] += m / inside if a <= k <= b else 0
                D[k] -= m / seen if c <= k <= d else 0
        return D if slopes else value

    peak = [Fraction(1, 4), Fraction(0), Fraction(1, 4), Fraction(1, 2)]
    other = [Fraction(k, 36) for k in (0, 8, 1, 27)]
    assert of(peak, slopes=True) == [0, Fraction(-4, 3), 0, 0]
    assert of(other) > of(peak)


turnbull = import_module("surpyval.univariate.nonparametric.turnbull")

LATE = {"x": [1, 3, 5, 6], "tl": [0, 0, 3, 4]}
KM = {"turnbull_estimator": "Kaplan-Meier"}


def _said(model):
    found = existence(model)
    assert model.maximum_exists is found.exists
    return found.exists, found.theorem.removeprefix("proofs/nonparametric: ")


@pytest.mark.filterwarnings("ignore")
def test_what_the_data_say_is_said_with_its_theorem():
    """Of the likelihood that was maximised, with any weights above 0."""
    for w in ({}, {"w": [0.3, 0.1, 0.7, 0.2]}):
        assert _said(sp.KaplanMeier.fit(**LATE, **w)) == (False, "Theorem 6")
        assert _said(sp.Turnbull.fit(**LATE, **KM, **w)) == (
            False,
            "Theorem 10",
        )
        # (these maximise no likelihood, so there is nothing to say)
        for formula in (sp.NelsonAalen, sp.FlemingHarrington):
            assert _said(formula.fit(**LATE, **w)) == (None, "")
    early = sp.Turnbull.fit([1, 3, 5, 6], tr=[2, 3.5, 9, 9], **KM)
    assert _said(early) == (False, "Theorem 10")
    assert "failing before some units' limit" in existence(early).why
    both = sp.Turnbull.fit([1, 2, 3], tl=[0, 1, 1], tr=[2, 3, 3], **KM)
    assert _said(both) == (False, "Theorem 11")


@pytest.mark.filterwarnings("ignore")
def test_a_search_that_is_stopped_denies_no_maximum():
    """Whether there is one is asked of the data, not of the search."""
    x, c = [2, 3, 3, 4, 5, 6], [0, 1, -1, 0, 1, 0]
    for tl in (None, [0, 0, 0, 3, 0, 0]):
        for more in ({"max_iter": 1}, {"tol": 0.5}):
            model = sp.Turnbull.fit(x, c=c, tl=tl, **KM, **more)
            assert model.npmle == "exists"
            assert model.maximum_exists is True


def test_a_piece_that_costs_nothing_leaves_no_maximum():
    """Theorem 27: rows in windows closed on both sides, with censoring."""
    rng = np.random.default_rng(80)
    seen = 0
    for _ in range(3000):
        K, m = int(rng.integers(3, 6)), int(rng.integers(3, 6))
        ends = np.sort(rng.integers(0, K, (m, 4)), axis=1)
        wl, lo, hi, wh = ends.T
        n = rng.integers(1, 4, m).astype(float)
        verdict, at, why = npmle_existence(lo, hi, wl, wh, n, K)
        if why != "free":
            continue
        seen += 1
        assert verdict == "does not exist"
        k = np.arange(K)
        S = (lo[:, None] <= k) & (k <= hi[:, None])
        W = (wl[:, None] <= k) & (k <= wh[:, None])
        # any masses are bettered by more at the piece named
        p = rng.dirichlet(np.ones(K)) * S.any(0)
        more = p + 0.1 * (k == at)
        before = np.log(S @ p) - np.log(W @ p)
        after = np.log(S @ more) - np.log(W @ more)
        assert np.all(after >= before - 1e-12)
        assert n @ after > n @ before
    assert seen > 50


def _em(p, n, converged=True):
    """What an EM that ended at the masses ``p`` would hand on."""
    d = np.asarray(p, dtype=float) * np.sum(n)
    return turnbull._EMResult(
        p=np.asarray(p, dtype=float),
        r=d.sum() - d.cumsum() + d,
        d=d,
        iters=1,
        converged=converged,
        degenerate=False,
    )


@pytest.mark.parametrize("short", [0.0, 1e-8, 1e-4, 1e-2])
@pytest.mark.parametrize("exists", [True, False])
def test_verified_is_said_only_within_the_limit_and_where_there_is_one(
    short, exists
):
    """Two failures, at two times: the best masses are a half each, and
    others are ``-log(4 p (1 - p))`` short of them, by the ceiling of
    Theorem 3 at most ``1 / min(p, 1 - p) - 2``."""
    lo, n = np.array([0, 1]), np.ones(2)
    none = np.empty(0, dtype=int)
    p = np.array([0.5 + short, 0.5 - short])
    reached = turnbull._at_the_maximum(
        _em(p, n),
        turnbull._Ranges(lo, lo, n, none, none, none),
        (np.zeros(2, dtype=int), np.ones(2, dtype=int)),
        np.ones(2, dtype=bool),
        False,
        move=False,
        exists=exists,
    )
    off, most = -np.log(4 * p[0] * p[1]), 1 / p.min() - 2
    assert (reached[1] == "verified") == (exists and most <= PROVEN_WITHIN)
    if reached[1] == "verified":
        assert off <= reached[2] + 1e-15
    else:
        assert reached[2] is None


@pytest.mark.filterwarnings("ignore")
def test_what_simpler_rows_decide_is_the_fits_verdict():
    """Data that the structure alone leaves "undetermined", and that are
    decided once the rows that decide nothing are left out."""
    rng = np.random.default_rng(81)
    decided, fewer = {}, 0
    for _ in range(400):
        K, m = 4, 4
        wl, a, b, wh = np.sort(rng.integers(0, K, (m, 4)), axis=1).T
        n = rng.integers(1, 5, m)
        model = sp.Turnbull.fit(
            xl=a, xr=b + 1, c=[2] * m, n=n, tl=wl, tr=wh + 1, **KM
        )
        bare = npmle_existence(a, b, wl, wh, n, K)[0]
        if bare == "not unique" and model.npmle != bare:
            # A row that is certain under the curve, in a window that has a
            # chance, says nothing beside it: the verdict can be that of the
            # rows without some of these, and of these only (#2447)
            curve = np.append(1.0, model.sf(np.arange(1.0, K + 1)))
            window = curve[wl] - curve[wh + 1]
            assert np.all(window > 1e-6)
            sure = curve[a] - curve[b + 1] >= window - 1e-9
            rows = np.column_stack([a, b, wl, wh, n])
            of_some = [
                npmle_existence(*rows[list(some)].T, K)[0]
                for some in itertools.product([False, True], repeat=m)
                if any(some) and np.all(sure | some)
            ]
            assert model.npmle in of_some
            fewer += 1
            continue
        if bare != "undetermined":
            assert model.npmle == bare
        else:
            decided[model.npmle] = decided.get(model.npmle, 0) + 1
    assert decided.get("exists", 0) and decided.get("undetermined", 0)
    assert 0 < fewer < 20


def test_a_search_that_settles_too_soon_is_said_to():
    """Censored units truncated on both sides, which no proof takes on."""
    with pytest.warns(UserWarning, match="settled, but did not reach"):
        model = sp.Turnbull.fit(
            xl=[3, 2, 1, 0],
            xr=[4, 4, 3, 2],
            c=[2] * 4,
            n=[6, 7, 4, 2],
            tl=[1, 1, -np.inf, -np.inf],
            tr=[4, 4, np.inf, 3],
            tol=0.05,
            **KM,
        )
    assert model.converged and model.maximum == "unverified"


def _off_a_grid(units, seed, late):
    rng = np.random.default_rng(seed)
    x = 5 * rng.weibull(1.5, units)
    xl = np.maximum(x - rng.exponential(0.5, units), 0)
    xr = x + rng.exponential(0.5, units)
    half = rng.random(units) < 0.5
    if late:
        return {"xl": xl, "xr": xr, "tl": np.where(half, xl / 2, 0)}
    return {"xl": xl, "xr": xr, "tr": np.where(half, xr * 1.5, 50.0)}


@pytest.mark.parametrize("late", [True, False])
def test_many_pieces_are_searched_a_few_at_a_time(late, monkeypatch):
    """The search takes up to the cube of the pieces, of which 1,000 units
    off a grid have as many. (Counted, not timed.)"""
    seen = []
    search = proof._polish_left

    def counted(rows, p, *args):
        seen.append(rows.K)
        return search(rows, p, *args)

    monkeypatch.setattr(proof, "_polish_left", counted)
    model = sp.Turnbull.fit(**_off_a_grid(1000, 82, late), **KM)
    assert model.maximum == "verified" and model.maximum_gap < 1e-8
    assert seen and max(seen) <= 500 and len(seen) <= 12


INF = np.inf
SAVED = {
    "no window": dict(xl=[1, 2, 3, 3, 9], xr=[5, 3, 6, 3, INF]),
    "late": dict(x=[2, 3, 4, 5], tl=[0, 0, 1, 1]),
    "right": dict(x=[2, 3, 4, 5], tr=[4, 5, 9, 9]),
    "failures in both": dict(x=[1, 2, 3], tl=[0, 0, 1], tr=[2, 3, 3]),
    "two peaks": dict(
        xl=[3, 2, 1, 0],
        xr=[4, 4, 3, 2],
        n=[6, 7, 4, 2],
        tl=[1, 1, -INF, -INF],
        tr=[4, 4, INF, 3],
    ),
    "undetermined": dict(
        xl=[0, 1, 0, 3],
        xr=[1, 3, 1, 4],
        n=[1, 1, 30, 4],
        tl=[0, 0, 0, 2],
        tr=[4, 4, 2, 4],
    ),
    "none": LATE,
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", SAVED)
def test_a_restored_model_can_still_be_asked(name):
    """Saved with its data it gives the answer of the fit, theorems included;
    without, the same but for them; pickled, the same."""
    model = sp.Turnbull.fit(**SAVED[name], **KM)
    check = model.maximum_check()
    again = pickle.loads(pickle.dumps(model))
    assert str(again.maximum_check()) == str(check)
    for with_data in (True, False):
        saved = model.to_dict(with_data=with_data)
        restored = type(model).from_dict(saved)
        assert restored.maximum == model.maximum
        assert restored.maximum_exists is model.maximum_exists
        found = restored.maximum_check()
        if name in ("two peaks", "undetermined"):
            # (worked out by the check, and not when it was fitted)
            if not with_data:
                assert found.gap is None and found.params is None
                assert "fit it again" in str(found)
                continue
        assert (found.status, found.maximum_exists, found.gap) == (
            check.status,
            check.maximum_exists,
            check.gap,
        )
        if with_data:
            assert found.theorem == check.theorem
            assert found.exists_theorem == check.exists_theorem


def test_a_model_pickled_before_there_was_a_maximum():
    x = [1.0, 2, 3]
    for model, said in (
        (sp.KaplanMeier.fit(x), "unknown"),
        (sp.Turnbull.fit(x, **KM), "unknown"),
        (sp.Turnbull.fit(x), "not applicable"),
        (sp.NelsonAalen.fit(x), "not applicable"),
    ):
        state = dict(model.__dict__)
        state.pop("maximum", None)
        state.pop("maximum_gap", None)
        old = type(model).__new__(type(model))
        old.__setstate__(state)
        assert (old.maximum, old.maximum_gap) == (said, None)
        new = pickle.loads(pickle.dumps(model))
        assert new.maximum == model.maximum
