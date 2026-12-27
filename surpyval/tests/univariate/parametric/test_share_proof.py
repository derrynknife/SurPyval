"""Fits with a limited share (``lfp=True``) and with zeros (``zi=True``)
that are proven to be the maximum (``fitters.share_proof``), against a
likelihood written here from the formulas."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.univariate.parametric.fitters import share_proof as proof
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)

mp = pytest.importorskip("mpmath")

LAWS = ("normal", "logistic", "smallest", "largest")
MIRROR = {"smallest": "largest", "largest": "smallest"}


def quiet_fit(dist, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(*args, **kwargs)


def cdf(law, z):
    if law == "normal":
        return special.ndtr(z)
    if law == "logistic":
        return special.expit(z)
    if law == "smallest":
        return -np.expm1(-np.exp(z))
    return np.exp(-np.exp(-z))


def density(law, z):
    if law == "normal":
        return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    if law == "logistic":
        return special.expit(z) * special.expit(-z)
    return (
        np.exp(z - np.exp(z)) if law == "smallest" else np.exp(-z - np.exp(-z))
    )


def log_likelihood(law, rows, a, b, p, f0=0.0):
    """Of rows ``(kind, y, y2, n)`` with ``F = f0 + (1 - f0) p G(a + b y)``;
    ``a``, ``b`` and the shares can be arrays."""
    out = 0.0
    with np.errstate(all="ignore"):
        for kind, y, y2, n in rows:
            G = cdf(law, a + b * y)
            if kind == "exact":
                term = (1 - f0) * p * b * density(law, a + b * y)
            elif kind == "running":
                term = (1 - f0) * (1 - p * G)
            elif kind == "by":
                term = f0 + (1 - f0) * p * G
            elif kind == "between":
                term = (1 - f0) * p * (cdf(law, a + b * y2) - G)
            else:
                term = f0
            out = out + n * np.log(term)
    return out


def sample(rng, kinds, zeros=0):
    rows = [("exact", rng.uniform(-1, 1), 0.0, 2)]
    rows.append(("running", rng.uniform(-1, 1.2), 0.0, 3))
    for kind in rng.choice(kinds, 7):
        y, y2 = np.sort(rng.uniform(-1.2, 1.2, 2))
        rows.append((str(kind), y, y2, int(rng.integers(1, 6))))
    return rows + ([("zero", 0.0, 0.0, zeros)] if zeros else [])


def as_data(rows, logs):
    """The rows as ``fit`` takes them."""
    x, c, n = [], [], []
    for kind, y, y2, count in rows:
        low, high = (y, y2 if kind == "between" else y)
        ends = np.exp([low, high]) if logs else [low, high]
        x.append([0.0, 0.0] if kind == "zero" else list(ends))
        c.append({"running": 1, "by": -1, "between": 2}.get(kind, 0))
        n.append(count)
    return dict(x=np.array(x), c=np.array(c), n=np.array(n))


def on_z(name, params):
    """``a`` and ``b`` of ``z = a + b y``."""
    first, second = params
    if name in ("Weibull", "LogLogistic"):
        return -second * np.log(first), second
    return -first / second, 1.0 / second


# -- a proven fit is the highest that a search finds --------------------------

ALL = ("exact", "running", "by", "between")
CASES = [
    (name, law, mode, kinds)
    for name, law in (
        ("Weibull", "smallest"),
        ("LogNormal", "normal"),
        ("LogLogistic", "logistic"),
        ("Gumbel", "smallest"),
        ("Normal", "normal"),
        ("Logistic", "logistic"),
        ("GumbelLEV", "largest"),
    )
    for mode, kinds in (
        ("lfp", ("exact", "running")),
        ("lfp", ALL),
        ("zi", ALL),
        ("both", ("exact", "running", "between")),
    )
    if mode == "lfp" or name in ("Weibull", "LogNormal", "LogLogistic")
]


@pytest.mark.parametrize("name, law, mode, kinds", CASES)
def test_a_proven_fit_is_the_best_a_search_finds(name, law, mode, kinds):
    rng = np.random.default_rng(
        [2026, 12, CASES.index((name, law, mode, kinds))]
    )
    rows = sample(rng, kinds, zeros=0 if mode == "lfp" else 4)
    logs = name in ("Weibull", "LogNormal", "LogLogistic")
    model = quiet_fit(
        getattr(surv, name),
        **as_data(rows, logs),
        lfp=mode != "zi",
        zi=mode != "lfp",
    )
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    a, b = on_z(name, model.params)
    q = (model.lfp_p - model.f0) / (1 - model.f0) if mode != "zi" else 1.0
    top = log_likelihood(law, rows, a, b, q, model.f0)

    n = 20_000
    B = np.exp(rng.normal(0.7, 1.2, n))
    A = -B * rng.uniform(-2.5, 2.5, n)
    P = np.where(rng.random(n) < 0.2, 1.0, rng.random(n))
    Z = rng.random(n)
    P, Z = (P if mode != "zi" else 1.0), (Z if mode != "lfp" else 0.0)
    found = log_likelihood(law, rows, A, B, P, Z)
    best = int(np.nanargmax(np.where(np.isfinite(found), found, -np.inf)))

    def negative(v):
        value = log_likelihood(
            law,
            rows,
            v[0],
            np.exp(v[1]),
            special.expit(v[2]) if mode != "zi" else 1.0,
            special.expit(v[3]) if mode != "lfp" else 0.0,
        )
        return -value if np.isfinite(value) else 1e300

    start = [A[best], np.log(B[best]), 1.0, 0.0]
    climbed = minimize(
        negative,
        start,
        method="Nelder-Mead",
        options=dict(maxiter=4000, xatol=1e-9, fatol=1e-12),
    )
    assert -climbed.fun <= top + PROVEN_WITHIN
    assert np.nanmax(found[np.isfinite(found)]) <= top + PROVEN_WITHIN


@pytest.mark.parametrize(
    "name, params",
    [
        ("Exponential", (0.1,)),
        ("Rayleigh", (8.0,)),
        ("Gamma", (4.0, 0.4)),
        ("InverseGaussian", (10.0, 30.0)),
    ],
)
@pytest.mark.parametrize("zeros", [0, 5])
def test_exponential_families_are_proven(name, params, zeros):
    dist = getattr(surv, name)
    x = np.asarray(dist.qf(np.linspace(0.02, 0.98, 40), *params))
    x[::4] = 1e3
    c = (x > 14).astype(int)
    x = np.concatenate([np.minimum(x, 14), np.zeros(zeros)])
    c = np.concatenate([c, np.zeros(zeros, int)])
    model = quiet_fit(dist, x, c=c, lfp=True, zi=zeros > 0)
    assert model.maximum == "verified"
    if zeros:
        assert model.f0 == pytest.approx(5 / 45, abs=1e-6)
    # The likelihood as the package has it, at many others
    rng = np.random.default_rng([48, zeros])
    best = -model.neg_ll()
    for _ in range(300):
        near = model.params * np.exp(rng.normal(0, 0.4, dist.k))
        f0 = rng.uniform(0, 0.4) if zeros else 0.0
        p = rng.uniform(f0 + 0.01, 1)
        other = -dist._neg_ll_func(model.surv_data, *near, 0.0, f0, p)
        assert other <= best + PROVEN_WITHIN


def test_a_share_of_one_is_the_fit_without_a_share():
    """Every failure comes after the running units: nothing says that some
    units may never fail."""
    x, c = [2, 3, 5, 6, 8, 9], [1, 1, 0, 0, 0, 0]
    for dist in (surv.Weibull, surv.LogNormal, surv.Logistic):
        limited = quiet_fit(dist, x, c=c, lfp=True)
        plain = quiet_fit(dist, x, c=c)
        assert limited.maximum == "verified" and limited.lfp_p == 1
        assert limited.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-7)


# -- two peaks ----------------------------------------------------------------


def test_the_lower_of_two_peaks_is_given_up_for_the_higher():
    # Failed at 4, by 1, after 0 and by 3: a peak with no zeros (shape
    # 0.8945) and a lower one with a third of them (shape 4.2986)
    data = surv.SurpyvalData(xl=[4, -np.inf, 1e-9], xr=[4, 1, 3])
    model = quiet_fit(
        surv.Weibull, xl=[4, -np.inf, 1e-9], xr=[4, 1, 3], zi=True
    )
    assert model.maximum == "verified" and model.f0 == 0

    def negative(v):
        value = surv.Weibull._neg_ll_func(
            data, *np.exp(v[:2]), 0.0, special.expit(v[2]), 1.0
        )
        return float(value) if np.isfinite(value) else 1e300

    lower = minimize(
        negative,
        [np.log(3.2), np.log(4.3), -0.7],
        method="Nelder-Mead",
        options=dict(maxiter=4000, xatol=1e-10, fatol=1e-13),
    )
    assert np.exp(lower.x[1]) == pytest.approx(4.2986, abs=1e-2)
    assert lower.fun > model.neg_ll() + 0.07
    at = (np.exp(lower.x[:2]), 1.0, float(special.expit(lower.x[2])))
    found = proof.prove_shares(surv.Weibull, data, at, (False, True))
    assert found.higher and found.short_by is None
    better = surv.Weibull._neg_ll_func(data, *found.params, 0.0, found.f0, 1.0)
    assert better < lower.fun


# -- the parts of the proof ------------------------------------------------


@pytest.mark.parametrize("law", LAWS)
def test_the_laws_have_the_shapes_the_proof_needs(law):
    one = proof._LAWS[law]
    z = np.linspace(-12, 6, 400)
    if law == "largest":
        z = -z
        z = np.sort(z)
    np.testing.assert_allclose(np.exp(one.log_G(z)), cdf(law, z), rtol=1e-9)
    np.testing.assert_allclose(
        np.exp(one.log_g(z)), density(law, z), rtol=1e-9
    )
    hazard, excess = one.hazard(z), one.excess(z)
    size = 1e-9
    assert np.all(np.diff(hazard) <= size) and np.all(np.diff(excess) >= -size)
    np.testing.assert_allclose(
        hazard, density(law, z) / cdf(law, z), rtol=1e-9
    )
    np.testing.assert_allclose(
        excess, hazard - one.rho(z), rtol=1e-6, atol=1e-12
    )
    bend = one.kappa(z, z)[0]
    assert np.all(hazard * excess <= bend * (1 + 1e-6))
    low, high = z[:-7], z[7:]
    least, most = one.kappa(low, high)
    for k in range(8):
        between = one.kappa(z[k : k + len(low)], z[k : k + len(low)])[0]
        assert np.all(between >= least - 1e-12)
        assert np.all(between <= most + 1e-12)
    # the mirror image
    other = proof._LAWS[one.mirror]
    np.testing.assert_allclose(
        np.exp(other.log_G(-z)), 1 - cdf(law, z), rtol=1e-6, atol=1e-12
    )


def _packed(law, rows, zeros):
    """The rows for ``_ceilings``, as the package packs them."""
    names = {
        "normal": "Normal_",
        "logistic": "Logistic_",
        "smallest": "Gumbel_",
        "largest": "GumbelLEV_",
    }
    if zeros:
        names = {**names, "normal": "LogNormal_", "smallest": "Weibull_"}
        names["logistic"] = "LogLogistic_"
    data = surv.SurpyvalData(**as_data(rows, zeros))
    return proof._rows_of(names[law], data, (0.0, 1.0), zeros)


@pytest.mark.parametrize("zeros", [False, True])
@pytest.mark.parametrize("law", LAWS)
def test_a_ceiling_is_above_every_member_in_its_triangle(law, zeros):
    if law == "largest" and zeros:
        pytest.skip("GumbelLEV takes no zeros")
    rng = np.random.default_rng([4, LAWS.index(law), zeros])
    sign = -1.0 if zeros else 1.0
    for _ in range(8):
        rows = sample(rng, ALL, zeros=3 if zeros else 0)
        packed = _packed(law, rows, zeros)
        k = 60
        middle = np.stack(
            [rng.normal(0, 1.5, k), np.exp(rng.normal(0.3, 0.8, k))], axis=1
        )
        size = 10 ** rng.uniform(-3, 0.5, k)
        corners = middle[:, None] + size[:, None, None] * rng.normal(
            size=(k, 3, 2)
        )
        corners[:, :, 1] = np.maximum(corners[:, :, 1], 0.0)
        with np.errstate(all="ignore"):
            log_G = np.stack(
                [packed.log_cdf(corners[:, i]) for i in range(3)], axis=1
            )
            top = proof._ceilings(packed, corners, log_G)
        for _ in range(20):
            w = rng.dirichlet([0.6, 0.6, 0.6], k)
            t = np.einsum("ki,kij->kj", w, corners)
            share = np.exp(np.minimum(top.phi * rng.uniform(0.3, 2, k), 0.0))
            p, f0 = (1.0, 1.0 - share) if zeros else (share, 0.0)
            value = log_likelihood(law, rows, sign * t[:, 0], t[:, 1], p, f0)
            use = np.isfinite(value) & np.isfinite(top.highest)
            assert use.sum() > 10
            slack = 1e-9 * (1 + np.abs(value[use]))
            assert np.all(top.highest[use] >= value[use] - slack)


def _exact_slopes(law, low, high, a, b):
    """The slopes in ``a`` and ``b`` of the log of the chance of an
    interval of ``y``, in 400 digits."""
    with mp.workdps(400):
        a, b, low, high = (mp.mpf(float(v)) for v in (a, b, low, high))

        def tails(z):
            if law == "normal":
                return mp.ncdf(z), mp.ncdf(-z), mp.npdf(z)
            if law == "logistic":
                F, S = 1 / (1 + mp.exp(-z)), 1 / (1 + mp.exp(z))
                return F, S, F * S
            w = mp.exp(z if law == "smallest" else -z)
            one, other = -mp.expm1(-w), mp.exp(-w)
            return (
                *((one, other) if law == "smallest" else (other, one)),
                w * other,
            )

        (F1, S1, g1), (F2, S2, g2) = tails(a + b * low), tails(a + b * high)
        mass = F2 - F1 if a + b * (low + high) / 2 < 0 else S1 - S2
        return float((g2 - g1) / mass), float((g2 * high - g1 * low) / mass)


@pytest.mark.parametrize("law", LAWS)
def test_an_interval_far_out_keeps_the_slope_of_its_chance(law):
    """The density over the chance was the exponential of a difference of
    logs, ``z - e^z + e^z``: nothing is left of ``z`` beyond 37, and the
    slope was 1 in the place of ``e^z``."""
    one = proof._LAWS[law]
    none = np.zeros(0)
    for low, high in ((0.5, 0.8), (0.1, 0.1001), (-0.4, 1.0)):
        rows = proof._Rows(
            *(one, proof._LAWS[one.mirror], *(6 * (none,))),
            *(np.array([low]), np.array([high]), np.ones(1)),
            *(none, none, 0.0, np.eye(2)),
        )
        for b in (1.0, 5.0):
            for middle in (-120, -45, -38, -20, -3, 3, 20, 38, 45, 120):
                a = middle - b * 0.5 * (low + high)
                with np.errstate(all="ignore"):
                    found = rows.failures(np.array([[a, b]]))[1][0]
                wanted = _exact_slopes(law, low, high, a, b)
                assert found == pytest.approx(wanted, rel=1e-9, abs=1e-9)


def test_no_triangle_passes_on_a_slope_that_was_lost(monkeypatch):
    """Six failed units and 68,184 still running: the first triangle has
    the fit as a corner, and its ceiling came out at -7.7e17, so the fit
    passed for proven."""
    ends = np.array([[200.7] * 2, [0.597, 0.7834], [1.35] * 2])
    x = np.r_[ends, [[1.607] * 2, [15.5] * 2]]
    c, n = [-1, 2, 0, 1, 1], [2, 1, 3, 34092, 34092]
    ceilings, seen = proof._ceilings, []

    def watched(rows, corners, log_G, *rest):
        out = ceilings(rows, corners, log_G, *rest)
        phi = np.repeat(out.phi, 3)
        with np.errstate(all="ignore"):
            there = rows.value(corners.reshape(-1, 2), phi).reshape(-1, 3)
        there = np.max(np.where(np.isfinite(there), there, -np.inf), axis=1)
        seen.append(np.min(out.highest - there + 1e-9 * np.abs(there)))
        return out

    monkeypatch.setattr(proof, "_ceilings", watched)
    model = quiet_fit(surv.GumbelLEV, x, c=c, n=n, lfp=True)
    assert model.maximum in ("verified", "not proven")
    assert len(seen) > 0 and np.nanmin(seen) >= 0


@pytest.mark.parametrize(
    "dist, x, c, n, better",
    [
        (
            surv.Weibull,
            [6.68, 4.57, 4.99, 5.97, 1.7],
            [-1, 0, 0, 1, 1],
            [3, 1, 2, 63, 114],
            ((4.93735, 36.3125), 0.086957),
        ),
        (
            surv.Rayleigh,
            [24.67, 0.32, 4.18, 1.75, 7.36],
            [-1, 0, 0, 0, 1],
            [1, 4, 5, 2, 23760],
            ((2.0796,), 5.058e-4),
        ),
    ],
)
def test_a_peak_with_a_share_of_one_is_not_taken_for_the_higher(
    dist, x, c, n, better
):
    """The fit stopped at p = 1, 1.9 and 6.9 below the other peak, and was
    called verified: a running unit's chance of failure of 1 gave odds of
    minus infinity, and the triangles that held the other peak passed for
    ones whose best share is 1."""
    model = quiet_fit(dist, x, c=c, n=n, lfp=True)
    params, p = better
    there = -dist._neg_ll_func(model.surv_data, *params, 0.0, 0.0, p)
    assert -model.neg_ll() >= there - PROVEN_WITHIN
    assert model.maximum == "verified" and model.lfp_p < 0.1


def test_a_level_ridge_is_proven_and_not_taken_for_a_run_off():
    """Hardly any unit that can fail has: the share and the scale trade off
    along a ridge that is level to 1e-9, and the fit warned that there was no
    finite maximum. There always is one, with two exact failures."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.Rayleigh.fit(
            [10.99, 8.59, 7.15, 16.57, 0.71],
            c=[0, 0, 1, 1, 0],
            n=[3, 1, 55344, 3601, 4],
            lfp=True,
        )
    assert model.maximum == "verified" and model.lfp_p == 1
    assert model.maximum_gap <= PROVEN_WITHIN
    # (where the search stopped before)
    assert -model.neg_ll() > -99.0934


def test_a_chance_of_one_has_infinite_odds():
    with np.errstate(divide="ignore"):
        assert np.all(np.isposinf(proof._odds(np.array([0.0, -0.0]))))
    rows = proof._ONLY_RUNNING._replace(
        never=np.zeros(2), n_never=np.array([3.0, 4.0])
    )
    near = proof._Neighbourhood(np.zeros(2), np.eye(2), 0.0, 5.0, 0.0)
    corners = np.array([[[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]]] * 3)
    # Odds of 0.1 at every corner; a chance of 1 at one of them; at all
    low = np.full((3, 2), np.log(0.1 / 1.1))
    one = low.copy()
    one[1, 0] = 0.0
    log_G = np.stack([low, one, np.zeros((3, 2))])
    with np.errstate(all="ignore"):
        held = near.holds(rows, corners, log_G)
    assert held.tolist() == [True, False, False]


@pytest.mark.parametrize("seed", range(12))
def test_the_polygon_holds_every_law_as_likely_as_the_fit(seed):
    rng = np.random.default_rng([88, seed])
    law = LAWS[seed % 4]
    of = sample(rng, ALL)
    rows = _packed(law, of, False)
    name = ("Normal", "Logistic", "Gumbel", "GumbelLEV")[seed % 4]
    model = quiet_fit(getattr(surv, name), **as_data(of, False), lfp=True)
    with np.errstate(all="ignore"):
        peak = proof._climbed(rows, np.array(on_z(name, model.params)))
        assert peak is not None
        corners = proof._corners_around(rows, peak)
        assert corners is not None and np.all(corners[:, 1] >= 0)
        size = np.ptp(corners, axis=0)
        t = corners.mean(axis=0) + size * rng.uniform(-2, 2, (20_000, 2))
        t = t[t[:, 1] > 0]
        likely = t[rows.failures(t)[0] >= peak.value]
    assert len(likely) > 100
    after = np.roll(corners, -1, axis=0) - corners
    off = likely[:, None] - corners
    turn = after[:, 0] * off[:, :, 1] - after[:, 1] * off[:, :, 0]
    # (the corners go round either way)
    turn *= np.sign(np.median(turn))
    assert np.all(turn >= -1e-12 * np.prod(size))


def test_the_best_share_solves_its_equation():
    rng = np.random.default_rng(6)
    for sure in (0.0, 3.0):
        rows = proof._ONLY_RUNNING._replace(
            never=np.zeros(5), n_never=np.arange(1.0, 6.0), sure=sure
        )
        log_G = -(10.0 ** rng.uniform(-6, 2.5, (200, 5)))
        phi = rows.best_share(log_G, 7.0)
        odds = rows.odds_of(phi, log_G)
        assert np.all(phi <= 0) and np.all(odds <= 7.0 * (1 + 1e-13))
        inside = phi < 0
        assert inside.any()
        np.testing.assert_allclose(odds[inside], 7.0, rtol=1e-9)


# -- zeros split off ----------------------------------------------------------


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


@pytest.mark.parametrize(
    "name, law, fixed, line",
    [
        ("Exponential", "smallest", None, lambda u: (u, 1.0)),
        ("Rayleigh", "smallest", None, lambda u: (u, 2.0)),
        ("Weibull", "smallest", {"beta": 2.5}, lambda u: (u, 2.5)),
        (
            "Weibull",
            "smallest",
            {"alpha": np.exp(0.4)},
            lambda u: (-0.4 * np.exp(u), np.exp(u)),
        ),
        ("LogNormal", "normal", {"sigma": 0.5}, lambda u: (u, 2.0)),
        (
            "Logistic",
            "logistic",
            {"mu": 0.3},
            lambda u: (-0.3 * np.exp(u), np.exp(u)),
        ),
        ("GumbelLEV", "largest", {"sigma": 0.4}, lambda u: (u, 2.5)),
    ],
)
@pytest.mark.parametrize("mode", ["lfp", "zi"])
def test_with_one_number_of_the_law_free(name, law, fixed, line, mode):
    """Against a grid over the number and the share."""
    logs = name not in ("Logistic", "GumbelLEV")
    if mode == "zi" and not logs:
        pytest.skip("takes no zeros")
    rng = np.random.default_rng([31, len(name), mode == "zi"])
    rows = sample(rng, ALL, zeros=4 if mode == "zi" else 0)
    model = quiet_fit(
        getattr(surv, name),
        **as_data(rows, logs),
        lfp=mode == "lfp",
        zi=mode == "zi",
        fixed=fixed,
    )
    assert model.maximum == "verified"
    for key, value in (fixed or {}).items():
        assert getattr(model, key) == value
    u, s = np.meshgrid(
        np.linspace(-9, 9, 901), np.linspace(0, 1, 201), indexing="ij"
    )
    a, b = line(u)
    p, f0 = (s, 0.0) if mode == "lfp" else (1.0, s)
    found = log_likelihood(law, rows, a, b, p, f0)
    if name in ("Exponential", "Rayleigh"):
        value = model.params[0]
        at = np.log(value) if name == "Exponential" else -np.log(2 * value**2)
        a, b = at, float(line(0.0)[1])
    else:
        a, b = on_z(name, model.params)
    top = log_likelihood(law, rows, a, b, model.lfp_p, model.f0)
    highest = np.max(found[np.isfinite(found)])
    assert top - 0.05 < highest <= top + PROVEN_WITHIN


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


def test_an_offset_beside_late_entries_is_still_fitted():
    """Its likelihood-ratio bounds hold though the best share is 1."""
    model = quiet_fit(surv.Exponential, **LATE, zi=True, offset=True)
    assert model.f0 > 0.99 and model.maximum != "verified"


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


# -- what is not proven -------------------------------------------------------


@pytest.mark.parametrize(
    "dist, data, options",
    [
        # Late entry with a limited share
        (surv.Weibull, dict(tl=1.0), dict(lfp=True)),
        # A window that ends, with zeros or a share
        (surv.LogNormal, dict(tr=60.0), dict(lfp=True)),
        # A family with no ceiling known
        (surv.Gompertz, {}, dict(lfp=True)),
        # A share held
        (surv.Weibull, {}, dict(lfp=True, fixed={"lfp_p": 0.8})),
    ],
)
def test_the_rest_is_not_proven(dist, data, options):
    x = [3, 4, 6, 7, 9, 12, 30, 30, 31]
    c = [0, 0, 0, 0, 0, 0, 1, 1, 1]
    model = quiet_fit(dist, x, c=c, **data, **options)
    assert model.maximum != "verified" and model.maximum_gap is None


# -- when there is a maximum --------------------------------------------------


@pytest.mark.parametrize(
    "dist, data, options, says",
    [
        (surv.Gamma, dict(x=[5, 5, 9], c=[0, 0, 1]), {}, "time .5."),
        (surv.Gompertz, dict(x=[5, 5, 9], c=[0, 0, 1]), {}, "time .5."),
        (
            surv.Exponential,
            dict(x=[5, 9, 5, 9], c=[-1, -1, 1, 1], n=[5, 3, 5, 7]),
            {},
            "same chance of failure, 0.4, at every age",
        ),
        (
            surv.Rayleigh,
            dict(x=[5, 5], c=[-1, 1], n=[2, 3]),
            {},
            "no single best answer.*second age",
        ),
        (
            surv.Exponential,
            dict(x=[5, 9], c=[1, 1]),
            {},
            "Cannot have only right censored data",
        ),
        (
            surv.Weibull,
            dict(x=[0, 5, 5, 9], c=[0, 0, 0, 1]),
            dict(zi=True),
            "time .5. is consistent with every unit that failed",
        ),
    ],
)
def test_a_limited_share_with_no_maximum_is_refused(dist, data, options, says):
    with pytest.raises(NoFiniteMaximumError, match=says):
        dist.fit(**data, lfp=True, **options)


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


def test_an_exponential_share_is_read_from_the_youngest_age():
    # Fewer failed at the youngest age than over all: there is a maximum
    data = dict(x=[5, 9, 5, 9], c=[-1, -1, 1, 1], n=[2, 6, 8, 4])
    assert (
        read_data(surv.Exponential, surv.SurpyvalData(**data), lfp=True).limit
        is None
    )
    model = quiet_fit(surv.Exponential, **data, lfp=True)
    flat = 8 * np.log(8 / 20) + 12 * np.log(12 / 20)
    assert -model.neg_ll() > flat + 0.1


def test_counts_from_age_0_are_proven():
    """The first interval of inspections begins at 0, which has no log: its
    units are those found failed by its end."""
    ends = np.array([1.0, 2, 3, 4, 6, 9, 14])
    counts = np.array([7, 5, 4, 2, 2, 1, 1])
    x = np.r_[np.column_stack([np.r_[0.0, ends[:-1]], ends]), [[14.0, 14.0]]]
    c, n = np.r_[np.full(7, 2), 1], np.r_[counts, 300]
    model = surv.Weibull.fit(x, c=c, n=n, lfp=True)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    x, c = x.copy(), c.copy()
    x[0], c[0] = 1.0, -1
    same = surv.Weibull.fit(x, c=c, n=n, lfp=True)
    assert abs(same.neg_ll() - model.neg_ll()) < 1e-6
