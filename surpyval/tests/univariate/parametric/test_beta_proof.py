"""Beta fits to censored rows proven to be the maximum by a ceiling over
triangles (``fitters.beta_proof``), against likelihoods written by hand. Seeds
were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric.fitters.beta_proof import (
    _failures,
    _log_likelihood,
    _region,
    gap,
    rows_of,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

KINDS = ["running", "mixed", "intervals", "of every kind"]


def drawn(kind, rng):
    size = int(rng.integers(5, 30))
    a, b = np.exp(rng.uniform(np.log(0.4), np.log(12), 2))
    x = np.clip(rng.beta(a, b, size), 1e-6, 1 - 1e-6)
    q = np.clip(rng.beta(1.5, 1.5, size), 0.02, 0.98)
    c = (x > q).astype(int)
    if kind == "running":
        return sp.SurpyvalData(np.minimum(x, q), c)
    if kind == "mixed":
        early = (rng.random(size) < 0.4) & (c == 0)
        return sp.SurpyvalData(np.minimum(x, q), np.where(early, -1, c))
    width = 1 / int(rng.integers(3, 12))
    first = np.floor(x / width) * width
    exact = rng.random(size) < 0.5
    ends = np.c_[first, np.minimum(first + width, 1.0)]
    ends[exact] = x[exact, None]
    c = np.where(exact, 0, 2)
    if kind == "of every kind":
        running = rng.random(size) < 0.4
        ends[running], c[running] = q[running, None], 1
    return sp.SurpyvalData(ends.tolist(), c)


def by_hand(data, a, b):
    """The log-likelihood, by scipy's incomplete beta alone."""
    x, right, low, high = data.x_o, data.x_r, data.x_il, data.x_ir
    terms = (a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - special.betaln(a, b)
    out = np.sum(data.n_o * terms)
    out += np.sum(data.n_r * np.log(special.betainc(b, a, 1 - right)))
    out += np.sum(data.n_l * np.log(special.betainc(a, b, data.x_l)))
    chance = np.maximum(
        special.betainc(a, b, high) - special.betainc(a, b, low),
        special.betainc(b, a, 1 - low) - special.betainc(b, a, 1 - high),
    )
    return float(out + np.sum(data.n_i * np.log(chance)))


def fitted_samples(kind, stream, count):
    """Samples with a maximum and two different exact failures, and their
    fits."""
    rng = np.random.default_rng([20261226, stream, KINDS.index(kind)])
    for _ in range(count):
        data = drawn(kind, rng)
        if rows_of(data) is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                yield data, sp.Beta.fit(data), rng
            except NoFiniteMaximumError:
                continue


@pytest.mark.parametrize("kind", KINDS)
def test_no_search_finds_more_than_the_ceiling(kind):
    proven = 0
    for data, model, rng in fitted_samples(kind, 21, 7):
        short = gap(data, model.params)
        assert short is not None and 0 <= short <= PROVEN_WITHIN
        assert model.maximum == "verified"
        assert model.maximum_gap <= PROVEN_WITHIN
        proven += 1
        fit = by_hand(data, *model.params)
        assert fit == pytest.approx(-model.neg_ll(), rel=1e-9, abs=1e-9)

        def lower(p, data=data):
            with np.errstate(all="ignore"):
                value = by_hand(data, *np.exp(p))
            return -value if np.isfinite(value) else 1e10

        start = np.log(model.params)
        for i in range(4):
            found = minimize(
                lower,
                start + (i > 0) * rng.normal(0, 1.5, 2),
                method="Nelder-Mead",
                options=dict(xatol=1e-8, fatol=1e-11),
            )
            assert -found.fun <= fit + short + 1e-9
        for by in ([1.03, 1], [1, 0.97], [1.05, 1.05]):
            off = model.params * by
            if fit - by_hand(data, *off) > 1.01 * PROVEN_WITHIN:
                assert gap(data, off) is None
    assert proven >= 4


@pytest.mark.parametrize("kind", KINDS)
def test_the_region_holds_every_better_point(kind):
    """The polygon has no point outside it at which the failures alone are as
    likely as all the rows are at the fit."""
    for data, model, rng in fitted_samples(kind, 22, 4):
        rows = rows_of(data)
        at = np.array(model.params)
        level = float(_log_likelihood(rows, at[None])[0][0])
        corners = _region(rows, at, level - 0.01)
        points = at * np.exp(
            rng.normal(0, 1, (20000, 2))
            * rng.choice([0.1, 0.5, 2], (20000, 1))
        )
        value = _failures(rows, points)[0]
        # (and no probability is above 1)
        assert np.all(_log_likelihood(rows, points)[0] <= value + 1e-9)
        ahead = np.roll(corners, -1, axis=0) - corners
        off = points[:, None] - corners
        side = ahead[:, 0] * off[..., 1] - ahead[:, 1] * off[..., 0]
        inside = np.all(side >= 0, axis=1)
        assert np.all(inside[value >= level])
        assert np.any(~inside) and np.any(value >= level)


def test_the_rounding_of_a_row_is_within_its_bound():
    """Against 40 digits, from small shapes to large ones."""
    from mpmath import betainc, log, mp, mpf

    rng = np.random.default_rng([20261226, 23])
    for _ in range(60):
        a, b = np.exp(rng.uniform(np.log(0.02), np.log(300), 2))
        x, y = np.sort(np.clip(rng.beta(a, b, 2), 1e-9, 1 - 1e-9))
        if not x < y:
            continue
        data = sp.SurpyvalData(
            [[0.3, 0.3], [0.6, 0.6], [x, x], [x, x], [x, y]], [0, 0, 1, -1, 2]
        )
        rows = rows_of(data)
        v = np.array([[a, b]])
        base = _failures(rows, v)[0][0]
        with mp.workdps(40):
            A, B, X, Y = (mpf(float(u)) for u in (a, b, x, y))
            before = betainc(A, B, 0, X, regularized=True)
            after = betainc(B, A, 0, 1 - X, regularized=True)
            between = betainc(A, B, X, Y, regularized=True)
            right = float(log(before) + log(after) + log(between))
        value, rounding = _log_likelihood(rows, v)
        size = 1e-14 * max(1.0, abs(base))
        assert abs(value[0] - base - right) <= rounding[0] + size


def test_zeros_beside_a_censored_beta():
    x = [0, 0, 0.1, 0.2, 0.3, 0.35, 0.5, 0.5, 0.6]
    c = [0, 0, 0, 0, 0, 0, 1, 1, 1]
    model = sp.Beta.fit(x, c, zi=True)
    assert model.maximum == "verified"
    assert model.maximum_gap <= PROVEN_WITHIN
    assert model.f0 == pytest.approx(2 / 9, rel=1e-6)


@pytest.mark.parametrize(
    "fixed, proven",
    [
        ({"alpha": 1.5}, True),
        ({"beta": 2.5}, True),
        ({"alpha": 0.6}, False),
        ({"beta": 0.6}, False),
    ],
)
def test_a_fit_with_one_shape_held(fixed, proven):
    """At 1 or more the log-likelihood is concave in the other shape."""
    x = [0.1, 0.2, 0.3, 0.5, 0.5, 0.7]
    c = [0, -1, 0, 1, 1, 1]
    model = sp.Beta.fit(x, c, fixed=fixed)
    assert model.maximum == ("verified" if proven else "not proven")
    a, b = model.params
    for by in np.exp(np.linspace(-3, 3, 61)):
        at = (a, b * by) if "alpha" in fixed else (a * by, b)
        assert by_hand(model.surv_data, *at) <= -model.neg_ll() + 1e-6


@pytest.mark.parametrize("fixed", [{"alpha": 2.0}, {"beta": 0.3}])
def test_one_shape_held_and_no_maximum(fixed):
    with pytest.raises(NoFiniteMaximumError, match="is fixed, and no unit"):
        sp.Beta.fit(xl=[0, 0, 0], xr=[0.2, 0.3, 0.4], fixed=fixed)


def test_what_is_not_proven():
    x, c = [0.1, 0.2, 0.3, 0.5, 0.5, 0.7], [0, 0, 0, 1, 1, 1]
    data = sp.SurpyvalData(x, c)
    params = sp.Beta.fit(data).params
    assert gap(data, params) is not None
    # Out of work
    assert gap(data, params, 100) is None
    late = sp.SurpyvalData(x, c, tl=0.05)
    assert gap(late, params) is None
    # No two failures at different ages
    looks = sp.SurpyvalData([0.2, 0.3, 0.4, 0.5, 0.6], [1, -1, 1, -1, -1])
    assert rows_of(looks) is None
    model = sp.Beta.fit(looks)
    assert model.maximum == "not proven" and model.maximum_gap is None
