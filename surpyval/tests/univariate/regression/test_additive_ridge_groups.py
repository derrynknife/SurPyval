"""Units alive past the last failure do not always hold the likelihood of a
parametric additive hazards model down: where their covariates can cancel
the baseline at the one age they are all last seen at, it is unbounded all
the same (the proof is in ``additive_hazards._ridge``).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import linprog

import surpyval as sp
from surpyval.univariate.regression.additive_hazards._ridge import (
    _lifts,
    find_ridge,
)
from surpyval.utils.surpyval_data import SurpyvalData

mp = pytest.importorskip("mpmath")

FITTERS = {
    "Weibull": sp.WeibullAH,
    "LogNormal": sp.LogNormalAH,
    "Normal": sp.NormalAH,
    "Gumbel": sp.GumbelAH,
    "Logistic": sp.LogisticAH,
    "Gamma": sp.GammaAH,
    "Gompertz": sp.AH(sp.Gompertz),
    "LogLogistic": sp.AH(sp.LogLogistic),
    "GumbelLEV": sp.AH(sp.GumbelLEV),
    "InverseGaussian": sp.AH(sp.InverseGaussian),
    "BirnbaumSaunders": sp.AH(sp.BirnbaumSaunders),
    "ExpoWeibull": sp.AH(sp.ExpoWeibull),
    "GeneralizedGamma": sp.AH(sp.GeneralizedGamma),
    "GeneralizedF": sp.AH(sp.GeneralizedF),
}
#: Where ``x h_0(x) / H_0(x)`` ends below 1 past these multiples of the last
#: failure as the baseline concentrates there
REACH = {"LogNormal": np.e**2, "LogLogistic": np.e, "GeneralizedF": np.e}

LAST = 18.0
X = [7.1, 9.4, 11.2, 12.5, 13.3, 14.8, 15.9, 17.0, LAST, 6.0, 9.0]
C = [0] * 9 + [1, 1]
Z = [1.8, 1.4, 1.6, 0.9, 1.2, 0.7, 0.8, 0.4, 0.5, 1.0, 1.1]


def _rows(group, x=X, c=C, z=Z):
    """The eleven lives above, and the ``group``'s: ``(x, c)``, or
    ``(x, c, tl)``, with a covariate of 1 and an indicator of the group."""
    group = [(*row, 0.0)[:3] for row in group]
    xs = np.append(x, [row[0] for row in group])
    cs = np.append(c, [row[1] for row in group]).astype(int)
    first = np.append(z, np.ones(len(group)))
    second = np.append(np.zeros(len(x)), np.ones(len(group)))
    tl = np.append(np.zeros(len(x)), [row[2] for row in group])
    return xs, np.column_stack([first, second]), cs, tl


def _ridge(name, group, held=(), **kwargs):
    x, z, c, tl = _rows(group, **kwargs)
    t = np.column_stack([tl, np.full(len(x), np.inf)])
    data = SurpyvalData(x, c, None, t if tl.any() else None)
    data.add_covariates(z)
    fitter = FITTERS[name]
    params = np.array([1.0] * fitter.k_dist + [0.05, 0.05])
    held = {fitter.k_dist + j for j in held}
    return fitter, data, find_ridge(fitter, data, params, held)


def _coef(fitter, ridge, base):
    """The coefficients on the ridge, with the baseline ``base``."""
    coef = np.array(ridge.coef)
    for r, u in ridge.lifts:
        coef = coef + u * float(fitter.Hf_dist(np.array([r]), *base)[0]) / r
    return coef


# ---------------------------------------------------------------------------
# The likelihood written out
# ---------------------------------------------------------------------------
def _weibull_ll(x, z, c, params, group=None):
    """The WeibullAH log-likelihood to 200 digits, of exact (0), right- (1)
    and left-censored (-1) lives; ``-inf`` outside the support. ``group``
    is the cumulative hazard of the lives of the group, at their one age,
    in place of its coefficient (which cancels all but this of it)."""
    alpha, beta, first, second = (mp.mpf(v) for v in params)
    total = mp.mpf(0)
    for xi, zi, ci in zip(x, z, c):
        xi = mp.mpf(float(xi))
        base = (xi / alpha) ** beta
        add = first * mp.mpf(float(zi[0])) + second * mp.mpf(float(zi[1]))
        H = base + add * xi
        if group is not None and zi[1] == 1:
            H, add = mp.mpf(group), (group - base) / xi
        h = beta / xi * base + add
        if H < 0 or h < 0 or (ci == 0 and h == 0):
            return -np.inf
        if ci == -1:
            total += mp.log(-mp.expm1(-H))
        else:
            total += -H + (mp.log(h) if ci == 0 else 0)
    return float(total)


def test_a_group_with_a_covariate_of_its_own_leaves_a_ridge():
    # Two lives of a group are the only ones alive past the last failure.
    # At a shape of 1e6 and above the likelihood is over the fit's, and it
    # goes on rising, as the log of the shape
    x, z, c, _ = _rows([(21.4, 1), (21.4, 1)])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = sp.WeibullAH.fit(x, z, c=c)
    with mp.workdps(200):
        fitted = _weibull_ll(x, z, c, [float(p) for p in model.params])
        assert fitted == pytest.approx(-model.neg_ll(), abs=1e-9)
        up = [
            _weibull_ll(x, z, c, (LAST, shape, 0.07, 0), 0)
            for shape in (1e6, 1e12, 1e18, 1e30)
        ]
    assert up[0] > -model.neg_ll() + 3
    np.testing.assert_allclose(
        np.diff(up), np.log([1e6, 1e6, 1e12]), atol=1e-4
    )
    assert find_ridge(model.model, model.data, model.params, set())
    # The fit is on the boundary of the support, which the group is held
    # at, so it is no stationary point, and its one warning says all of it
    assert model.maximum == "local maximum" and model.held_at is not None
    (only,) = [str(w.message) for w in said]
    assert "ended on the boundary of the model's support" in only
    assert "the likelihood of this data has no highest point" in only
    assert "at the last failure, x = 18" in only
    assert "The maximum is on the boundary" not in only


def test_a_fit_with_such_a_ridge_is_a_local_maximum():
    # The group is inspected once, at 21.4: three of its eight have failed.
    # It has a maximum of its own there, so the fit is a stationary point
    x, z, c, _ = _rows([(21.4, -1)] * 3 + [(21.4, 1)] * 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.WeibullAH.fit(x, z, c=c)
    with mp.workdps(200):
        # (its cumulative hazard there at its own best, log(8 / 5))
        up = [
            _weibull_ll(x, z, c, (LAST, shape, 0.07, 0), mp.log(1.6))
            for shape in (1e12, 1e18)
        ]
    assert up[0] > -model.neg_ll() + 3
    assert up[1] - up[0] == pytest.approx(np.log(1e6), abs=1e-4)
    assert model.maximum == "local maximum"
    assert "The likelihood has no highest point" in repr(model)


# ---------------------------------------------------------------------------
# Every baseline, on the package's own likelihood
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(FITTERS))
def test_the_likelihood_rises_along_the_ridge(name):
    # The group is seen a little after the last failure, so that the
    # baseline's cumulative hazard there, which its coefficient cancels,
    # leaves the rest its digits
    r = LAST * 1.01
    group = [(r, 1), (r, 1), (r, -1), (r + 1, -1)]
    fitter, data, ridge = _ridge(name, group)
    assert [age for age, _ in ridge.lifts] == [r]
    slow = {
        "Weibull", "Gumbel", "Gompertz", "ExpoWeibull", "GeneralizedGamma"
    }  # fmt: skip
    if name == "Gompertz":
        # (a shape of 709 / x* overflows)
        spreads, close = (LAST / 300, LAST / 600), 0.1
    elif name in slow:
        size = LAST if name == "Gumbel" else 1.0
        spreads, close = (size / 1000, size / 2000), 0.02
    else:
        spreads, close = (1e-4, 1e-5), 1e-2
    lls = []
    for eps in spreads:
        base = ridge.path.params(LAST, eps)
        params = *base, *_coef(fitter, ridge, base)
        assert not fitter._outside_support(data, params)
        lls.append(-float(fitter.neg_ll(data, *params)))
        assert lls[-1] == pytest.approx(ridge.log_likelihood(eps), abs=close)
    rise = np.log(spreads[0] / spreads[1])
    assert lls[1] - lls[0] == pytest.approx(rise, abs=close)


@pytest.mark.parametrize("name", list(FITTERS))
def test_how_far_past_the_last_failure_a_baseline_can_be_cancelled(name):
    # The group's hazard, h_0(r) - H_0(r) / r and more, has to be positive
    # at the age it is seen at
    reach = REACH.get(name)
    for times in (0.98, 1.02) if reach else (1.5, 20.0):
        r = LAST * times * (reach or 1.0)
        fitter, _, ridge = _ridge(name, [(r, 1), (r, 1)])
        path = ridge.path if ridge else _ridge(name, [])[2].path
        size = LAST if name in ("Gumbel", "Gompertz") else 1.0
        eps = size / 100 if r / LAST > 2 else size / 1000
        with np.errstate(all="ignore"):
            base = path.params(LAST, eps)
            h = float(fitter.hf_dist(np.array([r]), *base)[0])
            H = float(fitter.Hf_dist(np.array([r]), *base)[0])
        if np.isfinite(H):
            assert (ridge is not None) == (r * h > H)
        assert (ridge is not None) == (not reach or times < 1)


# ---------------------------------------------------------------------------
# Whether there is one
# ---------------------------------------------------------------------------
NONE = {
    "seen at two ages": ([(21.4, 1), (22.0, 1)], {}),
    "seen alive before the last failure too": ([(21.4, 1), (12.0, 1)], {}),
    "entered after 0": ([(21.4, 1, 2.0), (21.4, 1)], {}),
    "dead at an earlier inspection": ([(21.4, 1), (12.0, -1)], {}),
    "its coefficient held": ([(21.4, 1), (21.4, 1)], {"held": (1,)}),
    "another life alive past the last failure": (
        [(21.4, 1)],
        {"x": [*X, 21.4], "c": [*C, 1], "z": [*Z, 0.3]},
    ),
}


@pytest.mark.parametrize("why", list(NONE))
def test_no_ridge_is_claimed_where_the_group_cannot_be_cancelled(why):
    group, kwargs = NONE[why]
    assert _ridge("Weibull", group, **kwargs)[2] is None
    assert _ridge("Weibull", [(21.4, 1), (21.4, 1)])[2] is not None


def test_a_time_below_0_is_not_judged():
    group = [(21.4, 1), (21.4, 1)]
    early = {"x": [-1.0, *X[1:]]}
    assert _ridge("Normal", group)[2] is not None
    assert _ridge("Normal", group, **early)[2] is None


def test_two_groups_each_with_a_covariate_of_its_own():
    # Seen at two ages, one direction for each
    x = np.append(X, [21.4, 21.4, 23.0, 23.0])
    c = np.append(C, [1, 1, 1, -1]).astype(int)
    z = np.zeros((len(x), 3))
    z[: len(X), 0] = Z
    z[len(X) :, 0] = 1.0
    z[len(X) : len(X) + 2, 1] = z[len(X) + 2 :, 2] = 1.0
    data = SurpyvalData(x, c)
    data.add_covariates(z)
    fitter = sp.NormalAH
    ridge = find_ridge(fitter, data, np.ones(5), set())
    (r, u), (s, v) = ridge.lifts
    assert (r, s) == (21.4, 23.0)
    np.testing.assert_allclose(
        np.array([u, v]), [[0, -1, 0], [0, 0, -1]], atol=1e-12
    )
    for eps in (1e-3, 1e-4):
        base = ridge.path.params(LAST, eps)
        ll = -float(fitter.neg_ll(data, *base, *_coef(fitter, ridge, base)))
        assert ll == pytest.approx(ridge.log_likelihood(eps), abs=1e-2)
    # ... and with one coefficient for both, none
    data = SurpyvalData(x, c)
    data.add_covariates(np.column_stack([z[:, 0], z[:, 1] + z[:, 2]]))
    assert find_ridge(fitter, data, np.ones(4), set()) is None


def test_the_directions_are_a_linear_programmes():
    # 400 seeded designs of small whole numbers, each unit alive at one of
    # three ages past x* = 1 or before it, or dead by a time: one direction
    # an age, against a linear programme's answer for that age alone
    rng = np.random.default_rng(11)
    found = 0
    for i in range(400):
        p, n = int(rng.integers(1, 5)), int(rng.integers(1, 9))
        z = rng.integers(-1, 3, (n, p)) * 1.0
        x = rng.choice([0.5, 1.0, 2.0], n, p=[0.35, 0.25, 0.4])
        c = rng.choice([1, -1], n, p=[0.6, 0.4])
        x, c, z = np.append(x, 1.0), np.append(c, 0), np.vstack([z, 0 * z[0]])
        data = SurpyvalData(x, c)
        data.add_covariates(z)
        free = [j for j in range(p) if rng.random() > 0.15]
        lifts = _lifts(data, 1.0, np.inf, free)
        late, alive = x == 2.0, c != -1
        if not np.any(late & alive):
            assert lifts == ()
            continue
        fit = linprog(
            np.zeros(len(free)),
            A_eq=z[alive][:, free],
            b_eq=np.where(late, -1.0, 0.0)[alive],
            A_ub=-z[~alive][:, free],
            b_ub=np.where(late, 1.0, 0.0)[~alive],
            bounds=[(None, None)] * len(free),
        ) if free else None  # fmt: skip
        assert (lifts is not None) == bool(free and fit.status == 0), i
        if lifts is not None:
            found += 1
            ((r, u),) = lifts
            np.testing.assert_allclose(
                z[alive] @ u, np.where(late, -1.0, 0.0)[alive], atol=1e-9
            )
            assert np.all((z @ u + late)[~alive] >= -1e-9), i
            np.testing.assert_array_equal(np.delete(u, free), 0.0)
    assert 60 < found < 300


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["Normal", "Gumbel", "Logistic"])
@pytest.mark.parametrize("first", [0, 1])
def test_a_unit_seen_at_0_keeps_its_hazard(name, first):
    # The unit alive at 8 is cancelled only by a direction that takes the
    # hazard of the one seen at 0 below 0
    x, c = [0, 1, 2, 3, 5, 5, 4, 8], [first, 0, 0, 0, 0, 0, 1, 1]
    Z = np.array([[1, 1], *[[0, 1]] * 4, [0, 2], [0, 1], [1, 0]], float)
    fitter = getattr(sp, f"{name}AH")
    model = fitter.fit(x, Z, c=c)
    assert model.maximum != "local maximum"
    assert model.maximum_exists is None
    # Where it adds to that one's instead, there is a ridge as before
    Z[0, 0] = -1
    model = fitter.fit(x, Z, c=c)
    assert model.maximum_exists is False
    assert find_ridge(fitter, model.data, np.r_[5, 1, 0, 0.1], set())


@pytest.mark.parametrize("name", ["Normal", "Gumbel", "Logistic"])
def test_no_ridge_with_a_unit_dead_by_0(name):
    # (its chance is the baseline's alone, which falls to 0)
    x, Z = [0, 1, 2, 3, 5], np.ones((5, 1))
    for c, ridge in (([-1, 0, 0, 0, 0], False), ([1, 0, 0, 0, 0], True)):
        data = sp.SurpyvalData(x, c, Z=Z)
        fitter = getattr(sp, f"{name}AH")
        found = find_ridge(fitter, data, np.r_[5, 1, 0.1], set())
        assert (found is not None) is ridge
