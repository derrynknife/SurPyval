"""A fit is "verified" where it is proven to be the maximum of the
likelihood, to within 1e-6, over every parameter value there is
(``fitters.concave``, ``utils.maximum_proof``)."""

import json
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric.fitters.concave import (
    _FAMILIES,
    coordinates,
    flat_of,
    kinds_of_data,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: The seven main families: the density their standardised age follows,
#: and whether that age is the time's log.
STANDARD = {
    "Weibull": (stats.gumbel_l, True),
    "LogLogistic": (stats.logistic, True),
    "LogNormal": (stats.norm, True),
    "Normal": (stats.norm, False),
    "Logistic": (stats.logistic, False),
    "Gumbel": (stats.gumbel_l, False),
    "GumbelLEV": (stats.gumbel_r, False),
}


def quiet_fit(dist, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(*args, **kwargs)


# -- The three ways in which the checks at the fit alone were wrong ----------


def test_a_flat_fit_is_taken_to_its_maximum():
    """Found failed by 44 and 49, working at 21 and 71: the search stopped
    at sigma 1294, 1.9e-5 below the maximum at 1007."""
    m = surv.Normal.fit([44, 49, 21, 71], c=[-1, -1, 1, 1])
    assert m.maximum == "verified"
    assert m.maximum_gap <= PROVEN_WITHIN
    # (the root of the two slopes in 50 digits, by mpmath)
    exact = [46.302599010302053, 1007.3641761091682]
    assert m.params == pytest.approx(exact, rel=1e-8)


def test_a_maximum_far_out_is_not_taken_for_a_run_off():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = surv.Weibull.fit([20, 5, 8, 50, 60], c=[-1, 1, 1, 1, 1])
    assert m.maximum == "verified"
    assert m.maximum_gap <= PROVEN_WITHIN
    assert m.params[1] == pytest.approx(0.0602912, rel=1e-4)


def test_data_with_no_maximum_are_refused():
    """Found failed by 10 and 30, working at 20: every flatter Weibull
    fits better."""
    with pytest.raises(NoFiniteMaximumError, match="the same chance"):
        surv.Weibull.fit([10, 30, 20], c=[-1, -1, 1])


# -- References with every rounding error counted ----------------------------


def _terms(rows, a, b, ctx, family):
    """The log-likelihood of ``rows`` and its slopes in ``(a, b)``, with
    ``z = a + b y``, in ``ctx`` (mpmath's numbers, or its intervals)."""
    value = slope_a = slope_b = ctx.mpf(0)
    for kind, t in rows:
        y = ctx.log(ctx.mpf(t)) if family == "Weibull" else ctx.mpf(t)
        z = a + b * y
        if family == "Weibull":
            h = ctx.exp(z)
            sf = ctx.exp(-h)
            log_f, d_f = z - h - y, 1 - h
            log_sf, d_sf = -h, -h
            log_ff, d_ff = ctx.log(1 - sf), h * sf / (1 - sf)
        else:
            sf = 1 / (1 + ctx.exp(z))
            log_f, d_f = z + 2 * ctx.log(sf), 2 * sf - 1
            log_sf, d_sf = ctx.log(sf), sf - 1
            log_ff, d_ff = ctx.log(1 - sf), sf
        add, d = {
            0: (ctx.log(b) + log_f, d_f),
            1: (log_sf, d_sf),
            -1: (log_ff, d_ff),
        }[kind]
        value += add
        slope_a += d
        slope_b += d * y + (1 / b if kind == 0 else 0)
    return value, slope_a, slope_b


REFERENCES = {
    "Weibull, failed at 100, running at 40 and 150": (
        "Weibull",
        [(0, 100), (1, 40), (1, 150)],
        (-16, 3),
        ("161.826924545817652", "3.257296702154458"),
    ),
    "Weibull, failed at 90 and 100, running at 40 and 150": (
        "Weibull",
        [(0, 90), (0, 100), (1, 40), (1, 150)],
        (-22, 4),
        None,
    ),
    "Weibull, found failed by 20, working at 5, 8, 50 and 60": (
        "Weibull",
        [(-1, 20), (1, 5), (1, 8), (1, 50), (1, 60)],
        (-1.7, 0.06),
        ("1234623601320.67164", "0.0602912430870703513"),
    ),
    "Logistic, failed at 3, 5 and 9, by 4, running at 7": (
        "Logistic",
        [(0, 3), (0, 5), (0, 9), (-1, 4), (1, 7)],
        (-3, 0.5),
        ("5.53184829670598236", "1.98985761711731990"),
    ),
}


@pytest.mark.parametrize("name", REFERENCES)
def test_against_answers_proven_in_interval_arithmetic(name):
    """The ceiling of three planes and the value at the maximum, both in
    interval arithmetic, hold the maximum log-likelihood to 1e-26. The fit
    is below it, by no more than it says."""
    from mpmath import iv, mp, mpf

    family, rows, start, params = REFERENCES[name]
    was = mp.dps, iv.dps
    mp.dps = iv.dps = 60
    try:
        a, b = mp.findroot(
            lambda a, b: _terms(rows, a, b, mp, family)[1:],
            tuple(map(mpf, start)),
            tol=1e-90,
        )
        low = _terms(rows, iv.mpf(a), iv.mpf(b), iv, family)[0].a
        h = mpf(10) ** -14
        points = [
            (iv.mpf(p), iv.mpf(q))
            for p, q in ((a + h, b), (a - h / 2, b + h), (a - h / 2, b - h))
        ]
        planes = [_terms(rows, p, q, iv, family) for p, q in points]
        # The mix of the planes that is level, by Cramer's rule
        g = [plane[1:] for plane in planes]
        w = [
            g[j][0] * g[k][1] - g[j][1] * g[k][0]
            for j, k in ((1, 2), (2, 0), (0, 1))
        ]
        total = w[0] + w[1] + w[2]
        w = [part / total for part in w]
        assert all(part.a > 0 for part in w)
        high = iv.mpf(0)
        for part, (f, da, db), (p, q) in zip(w, planes, points):
            high += part * (f - da * p - db * q)
        low, high = mpf(low), mpf(high.b)
        assert 0 <= high - low < mpf(10) ** -26
        best = (mp.exp(-a / b), b) if family == "Weibull" else (-a / b, 1 / b)
        for value, said in zip(best, params or ()):
            assert abs(value / mpf(said) - 1) < mpf(10) ** -14

        x = [t for _, t in rows]
        try:
            m = quiet_fit(getattr(surv, family), x, c=[c for c, _ in rows])
        except NoFiniteMaximumError:
            # A single failure time: refused before the fit, by a count
            return
        there = _terms(
            rows,
            *(
                (-mpf(m.beta) * mp.log(mpf(m.alpha)), mpf(m.beta))
                if family == "Weibull"
                else (-mpf(m.mu) / mpf(m.sigma), 1 / mpf(m.sigma))
            ),
            mp,
            family,
        )[0]
    finally:
        mp.dps, iv.dps = was
    assert there <= high
    assert low - there <= m.maximum_gap + 1e-14 <= PROVEN_WITHIN


# -- On random small samples -------------------------------------------------


def _sample(rng):
    """2 to 8 rows of a few kinds, on whole ages, so that many have no
    maximum."""
    n = int(rng.integers(2, 9))
    mix = [(1, 1, 0, 0), (0, 1, 1, 0), (1, 1, 1, 1), (0, 1, 1, 1)]
    p = np.array(mix[rng.integers(len(mix))], dtype=float)
    c = rng.choice([0, 1, -1, 2], size=n, p=p / p.sum())
    left = rng.integers(1, 100, n).astype(float)
    right = np.where(c == 2, left + rng.integers(1, 60, n), left)
    return np.c_[left, right], c


def _has_a_maximum(x, c, log):
    """Whether the likelihood of one of the seven families has a maximum
    (Silvapulle & Burridge 1986): no one time could explain every row and,
    where units were only found failed or working, those found failed are
    the older on average."""
    y = np.log(x) if log else x
    low = np.where(c == -1, -np.inf, y[:, 0])
    high = np.where(c == 1, np.inf, y[:, 1])
    if low.max() <= high.min():
        return False
    if np.all(np.isin(c, (-1, 1))):
        return y[c == -1, 0].mean() > y[c == 1, 0].mean()
    return True


def _log_likelihood(t, x, c, g, log):
    a, b = t
    if not b > 0:
        return -np.inf
    y = np.log(x) if log else x
    z = a + b * y
    o, i = c == 0, c == 2
    out = np.sum(np.log(b) + g.logpdf(z[o, 0]) - (y[o, 0] if log else 0.0))
    out += np.sum(g.logsf(z[c == 1, 0])) + np.sum(g.logcdf(z[c == -1, 0]))
    if i.any():
        low, high = z[i].T
        out += np.sum(
            np.log(
                np.where(
                    low > 0,
                    g.sf(low) - g.sf(high),
                    g.cdf(high) - g.cdf(low),
                )
            )
        )
    return float(out)


def _rises_less_than(nats, x, c, g, log):
    """Whether no law is more than ``nats`` above the flat ones, on data
    that are only left and right censored."""
    if not np.all(np.isin(c, (-1, 1))):
        return False
    share = np.mean(c == -1)
    flat = np.sum(c == -1) * np.log(share)
    flat += np.sum(c == 1) * np.log1p(-share)
    start = [float(g.ppf(share)), 1e-3]
    found = minimize(
        lambda v: -_log_likelihood(v, x, c, g, log),
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 2000},
    )
    return -found.fun < flat + nats


@pytest.mark.parametrize("family", STANDARD)
def test_a_proof_exactly_where_there_is_a_maximum(family):
    """And no search, on a likelihood written out here, goes above the
    ceiling. The one exception is a maximum that is less than 1e-5 above
    the law with the same chance of failure at every age, out where a
    Weibull's scale is past 1e100: its derivatives overflow there, and it
    is not proven."""
    g, log = STANDARD[family]
    dist = getattr(surv, family)
    rng = np.random.default_rng([1224, list(STANDARD).index(family)])
    proven = without = 0
    for _ in range(45):
        x, c = _sample(rng)
        exists = _has_a_maximum(x, c, log)
        try:
            m = quiet_fit(dist, x if np.any(c == 2) else x[:, 0], c=c)
        except NoFiniteMaximumError:
            assert not exists, (x, c)
            without += 1
            continue
        except ValueError:
            continue
        assert exists, (x, c, m.params)
        if m.maximum_gap is None:
            assert _rises_less_than(1e-5, x, c, g, log), (x, c, m.params)
            continue
        assert m.maximum == "verified", (x, c, m.params)
        proven += 1
        assert 0 <= m.maximum_gap <= PROVEN_WITHIN
        scale = m.params[1]
        t = (
            [-scale * np.log(m.params[0]), scale]
            if family in ("Weibull", "LogLogistic")
            else [-m.params[0] / scale, 1.0 / scale]
        )
        with np.errstate(all="ignore"):
            here = _log_likelihood(t, x, c, g, log)
            assert here == pytest.approx(-m.neg_ll(), abs=1e-9)
            for start in (t, [0.5 * t[0], 0.7 * t[1]]):
                found = minimize(
                    lambda v: -_log_likelihood(v, x, c, g, log),
                    start,
                    method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-12},
                )
                assert -found.fun <= here + m.maximum_gap + 1e-10
    assert proven >= 15 and without >= 2


#: Data of every kind that a family is listed for, its parameters and the
#: windows it may have.
def _listed_data(name, kinds, rng):
    n = 14
    discrete = name in ("Geometric_", "Poisson_", "DiscreteWeibull_")
    x = rng.integers(1, 9, n) if discrete else rng.uniform(1, 9, n)
    x = x / 10.0 if name == "Beta_" else x.astype(float)
    codes = {"exact": 0, "right": 1, "left": -1, "interval": 2}
    c = rng.choice([v for k, v in codes.items() if k in kinds], size=n)
    right = np.where(c == 2, x + rng.integers(1, 4, n), x)
    window = {}
    if "entry" in kinds:
        window["tl"] = x * rng.uniform(0.1, 0.9, n)
    if "end" in kinds:
        window["tr"] = right + rng.uniform(0.5, 9, n)
    both = np.c_[x, right] if np.any(c == 2) else x
    return surv.SurpyvalData(both, c=c, **window)


@pytest.mark.parametrize(
    "name, which",
    [(name, k) for name, each in _FAMILIES.items() for k in range(len(each))],
)
def test_each_listed_likelihood_is_concave(name, which):
    """At the middle of two points the log-likelihood is at least the mean
    of its values at them, in the coordinates listed, on data of every kind
    they are listed for."""
    known = _FAMILIES[name][which]
    dist = getattr(surv, name.rstrip("_"))
    rng = np.random.default_rng([55, list(_FAMILIES).index(name), which])
    d = len(known.back(np.ones(2)))
    checked = 0
    for _ in range(12):
        data = _listed_data(name, known.data, rng)
        assert kinds_of_data(data, dist.support) <= known.data

        def value(t):
            with np.errstate(all="ignore"):
                return -float(
                    dist._neg_ll_func(data, *known.back(t), 0.0, 0.0, 1.0)
                )

        for _ in range(25):
            ends = rng.normal(size=(2, d)) * rng.choice([0.3, 1.0, 2.0])
            for i in known.positive:
                ends[:, i] = np.exp(ends[:, i])
            points = [*ends, ends.mean(axis=0)]
            with np.errstate(all="ignore"):
                held = [known.to(np.array(known.back(t))) for t in points]
            if not np.allclose(held, points, rtol=1e-9, atol=0):
                # (no parameters are there in floating point: a Geometric's
                # p of 1 - 1e-13)
                continue
            low, high, middle = (value(t) for t in points)
            if not np.all(np.isfinite([low, high, middle])):
                continue
            # (a coordinate that the parameters do not hold is of another
            # point: a Geometric's p within 3.3e-16 of 1, not 2.98e-16)
            if not all(
                np.allclose(known.to(known.back(t)), t, rtol=1e-11, atol=1e-11)
                for t in (*ends, ends.mean(axis=0))
            ):
                continue
            checked += 1
            level = 1e-9 * max(1.0, abs(low), abs(high))
            assert middle >= 0.5 * (low + high) - level
    assert checked > 60


@pytest.mark.parametrize(
    "name, which",
    [(name, k) for name, each in _FAMILIES.items() for k in range(len(each))],
)
def test_the_coordinates_go_there_and_back(name, which):
    known = _FAMILIES[name][which]
    d = len(known.back(np.ones(2)))
    p = np.array([0.6, 1.7])[:d]
    assert known.back(known.to(p)) == pytest.approx(p, rel=1e-12)
    # A parameter that can be held is a linear equation in them
    for i, equation in known.held.items():
        row, right = equation(p[i])
        assert np.dot(row, known.to(p)) == pytest.approx(right, abs=1e-12)
        flat = flat_of(d, [equation(p[i])])
        s = flat.down(np.asarray(known.to(p))) + 0.1
        if np.all(flat.up(s)[list(known.positive)] > 0):
            assert known.back(flat.up(s))[i] == pytest.approx(p[i])


# -- Where the log-likelihood has no digits to spare -------------------------


@pytest.mark.parametrize("units", [1e6, 1e9, 1e12, 1e15])
def test_the_proof_holds_for_any_number_of_units(units):
    """The log-likelihood is -1.6 a unit, so its own rounding is past 1e-6
    from 1e10 units on. The proof takes no difference of two of them: the
    fit is no further below the maximum, in 60 digits, than it says."""
    from mpmath import mp, mpf

    rng = np.random.default_rng([1, 5])
    x = np.round(rng.weibull(1.7, 40) * 50 + 1, 3)
    c = rng.choice([0, 0, 1, -1], 40)
    n = (rng.uniform(0.2, 1, 40) * units / 40).astype(np.int64)
    m = surv.Weibull.fit(x, c=c, n=n)
    assert m.maximum == "verified"
    assert 0 <= m.maximum_gap <= PROVEN_WITHIN

    def value_and_slopes(a, b):
        total = [mpf(0)] * 3
        for t, code, count in zip(x, c, n):
            row = _terms([(int(code), float(t))], a, b, mp, "Weibull")
            total = [s + int(count) * r for s, r in zip(total, row)]
        return total

    was = mp.dps
    mp.dps = 60
    try:
        b = mpf(float(m.params[1]))
        a = -b * mp.log(mpf(float(m.params[0])))
        best = mp.findroot(
            lambda a, b: value_and_slopes(a, b)[1:],
            (a, b),
            tol=mpf(10) ** -10 * units,
        )
        short = value_and_slopes(*best)[0] - value_and_slopes(a, b)[0]
    finally:
        mp.dps = was
    assert 0 <= short <= m.maximum_gap


def test_a_million_rows():
    rng = np.random.default_rng(10**6)
    x = 10 * rng.weibull(1.8, 10**6) + 1e-3
    c = (x > 12).astype(int)
    m = surv.Weibull.fit(np.minimum(x, 12), c=c)
    assert m.maximum == "verified"
    assert 0 <= m.maximum_gap <= PROVEN_WITHIN


# -- What is, and what is not, proven ----------------------------------------


@pytest.mark.parametrize("family", STANDARD)
@pytest.mark.parametrize("position", [0, 1])
def test_a_fit_with_a_fixed_parameter_is_proven_in_the_other(family, position):
    dist = getattr(surv, family)
    rng = np.random.default_rng([6, position])
    x = 10 * rng.weibull(2.0, 40) + 1
    c = (rng.random(40) < 0.3).astype(int)
    free = dist.fit(x, c=c)
    name = dist.parameter_names[position]
    value = float(free.params[position]) * 1.1
    m = dist.fit(x, c=c, fixed={name: value})
    assert m.maximum == "verified"
    assert m.maximum_gap <= PROVEN_WITHIN
    assert m.params[position] == value
    # held where the free fit has it, it is the free fit
    m = dist.fit(x, c=c, fixed={name: float(free.params[position])})
    assert m.neg_ll() == pytest.approx(free.neg_ll(), abs=2e-6)


def test_a_formula_and_a_fit_with_nothing_to_estimate_are_exact():
    x = [1.0, 2.0, 4.0, 7.0]
    assert surv.Normal.fit(x).maximum_gap == 0.0
    assert surv.Exponential.fit(x, c=[0, 0, 1, 1]).maximum_gap == 0.0
    assert surv.Uniform.fit(x).maximum_gap == 0.0
    held = surv.Weibull.fit(x, fixed={"alpha": 3.0, "beta": 1.2})
    assert held.maximum_gap == 0.0


@pytest.mark.parametrize(
    "fit",
    [
        lambda x, c: surv.Gamma.fit(x, c=c, tl=1.0),
        lambda x, c: surv.Weibull.fit(x, c=c, lfp=True, tl=1.0),
        lambda x, c: surv.Weibull.fit(x, c=c, offset=True),
        lambda x, c: surv.Gamma.fit(x, c=c, tr=99.0),
        lambda x, c: surv.Gamma.fit(x, hr=2.0),
        lambda x, c: surv.Gamma.fit(x, how="MPS"),
        lambda x, c: surv.Weibull.fit(x, how="MPS", offset=True),
        lambda x, c: surv.Weibull.from_params([3, 2]),
    ],
)
def test_nothing_is_claimed_where_nothing_is_proven(fit):
    rng = np.random.default_rng(2)
    x = 10 * rng.weibull(2.0, 60) + 3
    c = np.minimum(np.arange(60) % 5, 1) ^ 1
    assert fit(x, c).maximum_gap is None


def test_a_fit_with_everything_fixed_at_a_corner_has_no_gap():
    """Nothing is estimated, but an offset on the first failure is warned
    of all the same."""
    m = quiet_fit(
        surv.Weibull,
        [3.0, 5.0, 8.0],
        offset=True,
        fixed={"gamma": 2.999999999, "alpha": 3.0, "beta": 0.8},
    )
    assert m.maximum == "no finite maximum"
    assert m.maximum_gap is None


def test_a_distribution_of_the_users_own_is_not_taken_for_ours():
    """Whatever its name."""
    own = surv.CustomDistribution(
        "Weibull", lambda x, rate: rate * x, ["rate"], ((0, None),), (0, 9)
    )
    data = surv.SurpyvalData([1.0, 2.0, 3.0])
    assert coordinates(own, data, {}) is None


def test_the_gap_is_saved_and_an_older_file_still_loads():
    m = surv.Weibull.fit([3, 5, 8, 9, 12], c=[0, 0, 1, 0, 1])
    d = json.loads(json.dumps(m.to_dict()))
    assert surv.from_dict(d).maximum_gap == m.maximum_gap
    del d["maximum_gap"]
    older = surv.from_dict(d)
    assert older.maximum_gap is None
    assert older.maximum == "not proven"


def test_a_start_far_off_ends_at_the_proven_maximum():
    x, c = [3, 5, 8, 9, 12, 20, 21], [0, 0, 1, 0, -1, 0, 1]
    best = surv.Weibull.fit(x, c=c)
    for init in ([1e7, 0.01], [1e-3, 30.0], [10.0, 1.0]):
        m = quiet_fit(surv.Weibull, x, c=c, init=init)
        assert m.maximum == "verified"
        assert m.neg_ll() == pytest.approx(best.neg_ll(), abs=2e-6)


@pytest.mark.parametrize(
    "dist, scale, x, c",
    [
        (surv.Weibull, 1.62, [8.8, 1.1, 2.5, 18.7, 10.6], [-1, -1, 1, 1, -1]),
        (surv.LogLogistic, 3.24, [2.3, 9.5, 19.8, 11.7], [-1, 1, 1, 1]),
    ],
)
def test_a_held_scale_with_no_maximum_is_refused(dist, scale, x, c):
    # With the scale held the best shape is 0, where every unit has the
    # same chance of having failed at any age, that of the scale: 1 - 1/e
    # for a Weibull, 1/2 for a LogLogistic: a limit that it keeps rising to
    failed = np.sum(np.array(c) == -1)
    chance = 1 - np.exp(-1) if dist is surv.Weibull else 0.5
    limit = -failed * np.log(chance) - (len(x) - failed) * np.log1p(-chance)
    with pytest.raises(NoFiniteMaximumError, match="about the fixed alpha"):
        dist.fit(x, c=c, fixed={"alpha": scale})
    data = surv.SurpyvalData(x, c=c)
    above = [
        dist._neg_ll_func(data, scale, shape, 0.0, 0.0, 1.0) - limit
        for shape in (1e-1, 1e-2, 1e-3, 1e-4)
    ]
    assert np.all(np.diff(above) < 0) and 0 < above[-1] < 1e-3


@pytest.mark.parametrize(
    "dist, c, tl",
    [
        (surv.Exponential, True, 0.3),
        (surv.Normal, False, None),
        (surv.LogNormal, False, None),
        (surv.InverseGaussian, False, None),
        (surv.Uniform, False, None),
        (surv.Uniform, False, 0.3),
    ],
    ids=lambda v: getattr(v, "name", str(v)),
)
def test_a_formula_is_the_maximum_and_not_only_a_flat_point(dist, c, tl):
    # The reasons are in ``fitters.closed_form``. Here nothing drawn from
    # near the answer to a million times it is higher.
    rng = np.random.default_rng([1, 5])
    x = np.round(rng.weibull(1.7, 25) * 10 + 0.5, 3)
    model = dist.fit(x, c=np.where(np.arange(25) % 4, 0, int(c)), tl=tl)
    assert model.optimizer == "closed-form"
    assert model.maximum == "verified" and model.maximum_gap == 0
    size = 10.0 ** rng.uniform(-6, 6, (4000, 1))
    step = size * rng.normal(size=(4000, dist.k)) * np.abs(model.params)
    tried = model.params + step
    inside = np.all(tried > 0, axis=1) | (dist is surv.Uniform)
    tried = np.r_[tried[inside], model.params * np.exp(step / size)[:2000]]
    with np.errstate(all="ignore"):
        found = [
            float(dist._neg_ll_func(model.surv_data, *p, 0.0, 0.0, 1.0))
            for p in tried
            if dist is not surv.Uniform or p[0] < p[1]
        ]
    assert len(found) > 1000
    assert np.nanmin(found) >= model.neg_ll() - 1e-9
