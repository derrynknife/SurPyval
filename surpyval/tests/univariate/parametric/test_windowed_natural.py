"""A ceiling on the truncated likelihood of a Gamma, Beta, InverseGaussian or
BirnbaumSaunders over every member (``fitters.windowed_natural`` and
``windowed_birnbaum_saunders``): the integrals against 30
digits, each bound against random members, and what is proven against a
separate search.

The seeds were fixed before any result was seen.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize

import surpyval as sp
from surpyval.tests.univariate.parametric.test_windowed_proof import (
    fitted,
    sample,
)
from surpyval.univariate.parametric.fitters import _truncated_maximum as tm
from surpyval.univariate.parametric.fitters import (
    windowed_birnbaum_saunders as bs,
)
from surpyval.univariate.parametric.fitters import windowed_natural as wn
from surpyval.univariate.parametric.fitters import windowed_proof as wp
from surpyval.utils.no_maximum import NoFiniteMaximumError

# (one of the ``tests`` extra, which a plain install does not have)
mp = pytest.importorskip("mpmath")

INF = np.inf
NAMES = ("Gamma", "Beta", "InverseGaussian")


def on_the_support(name, data):
    """``data`` with its ages in tenths for a Beta."""
    unit = 0.1 if name == "Beta" else 1.0
    return sp.SurpyvalData(
        x=np.asarray(data.x) * unit,
        c=data.c,
        n=data.n,
        tl=np.asarray(data.tl) * unit,
        tr=np.asarray(data.tr) * unit,
    )


def looked_at(name, data):
    dist = getattr(sp, name)
    rows = tm.truncated_rows(dist, data)
    if rows is None or not len(rows.n) or tm.settled(rows) is False:
        return None
    f = wn.FAMILIES[f"{name}_"]
    return wn._Look(f, wn._units(f, rows)[0])


# The integrals
# -------------


def in_digits(name, u, v, a, b):
    """The log of the integral, by mpmath."""

    def psi(y):
        if name == "Gamma":
            return u * y - v * mp.exp(y)
        if name == "Beta":
            return -u * mp.log1p(mp.exp(-y)) - v * mp.log1p(mp.exp(y))
        return -u * mp.exp(-y) - v * mp.exp(y) - y / 2

    top = float(np.clip(wn.FAMILIES[f"{name}_"].mode(u, v), a, b))
    steps = [0.05, 0.2, 0.5, 1, 2, 4, 8, 16, 40, 100, 300, 1000, 1e4]
    points = [top + s * t for s in (-1, 1) for t in steps] + [top]
    points = sorted(p for p in points if a < p < b)
    ends = [p for p in (a, b) if np.isfinite(p)]
    points = sorted({*points, *ends})
    middle = psi(mp.mpf(top))
    whole = mp.quad(lambda y: mp.exp(psi(y) - middle), points)
    return mp.log(whole) + middle


@pytest.mark.parametrize("name", NAMES)
def test_the_integrals_are_right(name):
    rng = np.random.default_rng([20261226, 9, NAMES.index(name)])
    f = wn.FAMILIES[f"{name}_"]
    for k in range(24):
        u, v = np.exp(rng.uniform(-4, 6, 2))
        a = rng.uniform(-6, 2)
        b = a + np.exp(rng.uniform(-6, 2))
        a, b = (-INF if k % 4 == 1 else a), (INF if k % 4 == 2 else b)
        found = float(wn.log_mass(f, *(np.array(w) for w in (u, v, a, b))))
        with mp.workdps(30):
            right = float(in_digits(name, u, v, a, b))
        allowed = wn._QUADRATURE + wn._ROUNDING * (1.0 + abs(right))
        assert abs(found - right) <= allowed / 4.0, (u, v, a, b)


@pytest.mark.parametrize("name", NAMES)
def test_they_are_finite_where_they_should_be_on_the_edges(name):
    f = wn.FAMILIES[f"{name}_"]

    def mass(u, v, a, b):
        return float(wn.log_mass(f, *(np.array(w) for w in (u, v, a, b))))

    # Inside a stretch with two ends always
    for u, v in ((0.0, 0.0), (0.0, 2.0), (2.0, 0.0)):
        near = mass(u + 1e-9, v + 1e-9, -1.0, 0.5)
        assert_allclose(mass(u, v, -1.0, 0.5), near, atol=1e-7)
    assert mass(0.0, 1.0, -INF, 0.0) == INF
    endless = mass(1.0, 0.0, 0.0, INF)
    assert endless < INF if name == "InverseGaussian" else endless == INF


# The bounds
# ----------


def holds(look, u, v, top):
    part, whole = look.at(u[:, None], v[:, None])
    value = (part - whole) @ look.u.n - look.off(part, whole)
    known = np.isfinite(value)
    top = np.broadcast_to(top, value.shape)
    assert (value <= top)[known].all()
    return int(np.sum(known & np.isfinite(top)))


@pytest.mark.parametrize("name", NAMES)
def test_no_member_is_above_a_ceiling(name):
    rng = np.random.default_rng([20261226, 10, NAMES.index(name)])
    size = 40
    inside = beyond = 0
    with np.errstate(all="ignore"):
        for _ in range(60):
            look = looked_at(name, on_the_support(name, sample(rng)))
            if look is None:
                continue
            # Triangles, some of them on an edge of the parameters
            corners = 12.0 * rng.random((size, 1, 2)) ** 2
            corners = corners + rng.random((size, 3, 2)) * np.exp(
                rng.uniform(-5, 1, (size, 1, 1))
            )
            on = rng.random((size, 1, 2)) < 0.2
            corners[:, :2] = np.where(on, 0.0, corners[:, :2])
            at = rng.dirichlet(np.ones(3), size)
            members = np.einsum("ki,kij->kj", at, corners)
            inside += holds(look, *members.T, look.ceilings(corners)[0])
            # A larger first parameter, by the mode
            first = float(np.exp(rng.uniform(0, 6)))
            ages = np.concatenate(look.u[:4])
            ages = ages[np.isfinite(ages)]
            low = np.r_[rng.uniform(-3, 1, size - 10), rng.choice(ages, 10)]
            low = low - np.where(rng.random(size) < 0.5, 0.0, 0.01)
            wide = np.exp(rng.uniform(-6, 0, size))
            cells = np.column_stack([low, low + wide])
            cells[0, 0], cells[1, 1] = -INF, INF
            top = look.late(first, cells)
            m = np.where(np.isfinite(low), low, 0.0) + wide * rng.random(size)
            m[0] = cells[0, 1] - rng.exponential()
            m[1] = cells[1, 0] + rng.exponential()
            u = first * np.exp(rng.exponential(0.5, size))
            beyond += holds(look, u, u * look.f.ratio(m), top)
            # A larger second one
            second = float(np.exp(rng.uniform(0, 6)))
            u = first * rng.random(size)
            v = second * np.exp(rng.exponential(0.5, size))
            beyond += holds(look, u, v, look.early(first, second))
    assert inside > 1000 and beyond > 1500, (inside, beyond)


# What is proven
# --------------


@pytest.mark.parametrize("name", [*NAMES, "BirnbaumSaunders"])
def test_what_is_proven_agrees_with_a_search(name):
    names = [*NAMES, "BirnbaumSaunders"]
    rng = np.random.default_rng([20261226, 11, names.index(name)])
    dist = getattr(sp, name)
    proven = 0
    for _ in range(25):
        data = on_the_support(name, sample(rng, most=6))
        if tm.truncated_rows(dist, data) is None:
            continue
        try:
            model = fitted(dist, data)
        except NoFiniteMaximumError:
            continue
        found = wp.check_fit(dist, data, model.params)
        if found.gap is None:
            continue
        proven += 1
        assert wp.has_maximum(dist, data, model.params)[0] is True
        value = -model.neg_ll()

        def neg_ll(w):
            with np.errstate(all="ignore"):
                out = dist._neg_ll_func(data, *np.exp(w), 0.0, 0.0, 1.0)
            return float(np.nan_to_num(out, nan=1e300, posinf=1e300))

        best = min(
            minimize(
                neg_ll,
                rng.normal(size=2) * 2.0,
                method="Nelder-Mead",
                options={"maxfev": 250, "fatol": 1e-10},
            ).fun
            for _ in range(6)
        )
        assert -best <= value + found.gap
        # a member a little lower is not proven
        moved = np.asarray(model.params) * [1.0, 1.03]
        assert -neg_ll(np.log(moved)) < value - 1e-6
        assert wp.check_fit(dist, data, moved).gap is None
    assert proven >= 8


def test_a_fit_that_is_no_maximum_is_not_proven():
    """As ``beta`` falls to 0 a Gamma tends to a power law in the windows,
    which these failures are nearer to than any Gamma."""
    data = sp.SurpyvalData([2, 5, 7, 8, 8.5], tr=[9, 10, 9, 9, 10])
    model = fitted(sp.Gamma, data)
    assert model.maximum == "no finite maximum"
    found = wp.check_fit(sp.Gamma, data, model.params)
    assert found.gap is None and "limit" in found.why


def test_ranges_that_touch():
    """At 3, from both sides, with a window that starts at another age: the
    maximum is above the units' best split there."""
    data = sp.SurpyvalData(
        [[1, 3], [3, 9], [2, 5]], c=[2, 2, 2], n=[3, 1, 1],
        tl=[1, 0, 0], tr=[4, 9, 12],
    )  # fmt: skip
    for name in ("Gamma", "InverseGaussian", "BirnbaumSaunders"):
        dist = getattr(sp, name)
        try:
            model = fitted(dist, data)
        except NoFiniteMaximumError:
            continue
        found = wp.check_fit(dist, data, model.params)
        above = -model.neg_ll() > 3 * np.log(0.75) + np.log(0.25) + 1e-9
        assert above or found.gap is None


# The BirnbaumSaunders
# --------------------


def test_the_birnbaum_saunders_shares_are_those_of_the_family():
    rng = np.random.default_rng([20261226, 12])
    done = 0
    while done < 40:
        data = sample(rng)
        rows = tm.truncated_rows(sp.BirnbaumSaunders, data)
        if rows is None or not len(rows.n):
            continue
        units, unit = bs._units(rows)
        alpha, beta = np.exp(rng.normal(size=2))
        root = np.sqrt(beta / unit)
        with np.errstate(all="ignore"):
            found = bs._Look(units).value(1 / (alpha * root), root / alpha)[0]
            right = -sp.BirnbaumSaunders._neg_ll_func(
                data, alpha, beta, 0.0, 0.0, 1.0
            )
        # (a failure's density is of the age in its unit here)
        found -= float(np.sum(rows.n[rows.exact])) * np.log(unit)
        assert_allclose(found, right, rtol=1e-9, atol=1e-9)
        done += 1


def test_no_birnbaum_saunders_is_above_a_ceiling():
    rng = np.random.default_rng([20261226, 13])
    size = 60
    counts = np.zeros(3, int)

    def under(look, u, v, top):
        at = u[:, None], v[:, None]
        part = look._parts(*at)
        whole = look._mass(*at, look.u.l, look.u.r)
        value = (part - whole) @ look.u.n - look.off(part, whole)
        known = np.isfinite(value) & ~np.isnan(top)
        assert (value <= top)[known].all()
        return int(np.sum(known & np.isfinite(top)))

    with np.errstate(all="ignore"):
        for _ in range(150):
            rows = tm.truncated_rows(sp.BirnbaumSaunders, sample(rng))
            if rows is None or not len(rows.n):
                continue
            both = bs._Look(bs._units(rows)[0])
            for look in (both, both.mirrored()):
                corners = 8.0 * rng.random((size, 1, 2)) ** 2
                corners = corners + rng.random((size, 3, 2)) * np.exp(
                    rng.uniform(-5, 1, (size, 1, 1))
                )
                on = rng.random((size, 1, 2)) < 0.15
                corners[:, :2] = np.where(on, 0.0, corners[:, :2])
                at = rng.dirichlet(np.ones(3), size)
                members = np.einsum("ki,kij->kj", at, corners)
                top = look.ceilings(corners)[0]
                counts[0] += under(look, *members.T, top)
                # The corner, by the ratio of the two
                t = float(np.exp(rng.uniform(-6, 0)))
                low = rng.random(size)
                cells = np.column_stack([low, low + (1 - low) * rng.random()])
                s = low + (cells[:, 1] - low) * rng.random(size)
                far = t * rng.random(size) / np.maximum(s, 1 - s)
                top = look.corner(t, cells)
                counts[1] += under(look, far * (1 - s), far * s, top)
                # Far out, with the ratio at most 1
                first = float(np.exp(rng.uniform(0, 6)))
                top = look.steep(first, cells)
                u = first * np.exp(rng.exponential(0.4, size))
                counts[2] += under(look, u, u * s, top)
    assert (counts > [5000, 5000, 3000]).all(), counts
