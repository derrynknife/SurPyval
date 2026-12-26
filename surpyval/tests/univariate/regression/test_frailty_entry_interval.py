"""The parametric shared-frailty regressions on rows with delayed entry
(``tl``) and left- and interval-censored rows.

The seeds, sample sizes and tolerances here were fixed before the results
were seen.
"""

import numpy as np
import pandas as pd
import pytest
from autograd import grad
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import gammaln

import surpyval as sp
from surpyval.diagnostics.frailty import zero_variance_test
from surpyval.tests._helpers import quietly, strict_json_model_round_trip
from surpyval.univariate.regression.frailty._interval_integral import (
    interval_log_integral,
)
from surpyval.univariate.regression.frailty.frailty_fitter import (
    grouped_rows,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

DENSITY = ("gamma", "lognormal", "inverse_gaussian")
FAMILIES = (*DENSITY, "positive_stable")
#: The baseline, coefficient and frailty parameter of the simulated data
TRUTH = np.array([10.0, 1.8, 0.7, 0.6])


# -- the integral over an interval's rows -----------------------------------


def _laplace(family, theta, D):
    """``E[u^D e^{-uH}]`` in arbitrary precision, as a function of H."""
    k = 1 / theta
    if family == "gamma":
        return lambda H: mp.rf(k, D) * k**k * (H + k) ** (-D - k)
    assert D == 0
    return lambda H: mp.exp((1 - mp.sqrt(1 + 2 * theta * H)) / theta)


def _signed_sum(family, theta, D, H, d, w, digits):
    """The integral as the alternating sum of Laplace transforms its
    product expands into, in ``digits`` digits: the definition, and what a
    double cannot do."""
    with mp.workdps(digits):
        transform = _laplace(family, mp.mpf(theta), D)
        terms = {mp.mpf(H): mp.mpf(1)}
        for dj, wj in zip(d, w):
            new = {}
            for at, coef in terms.items():
                for i in range(int(wj) + 1):
                    where = at + i * mp.mpf(dj)
                    step = (-1) ** i * mp.binomial(int(wj), i) * coef
                    new[where] = new.get(where, 0) + step
            terms = new
        return mp.log(mp.fsum(c * transform(a) for a, c in terms.items()))


#: Clusters ``(D, H, d, w)``: one interval row; a narrow one; one that all
#: but contains the row's life; events and intervals; 40 rows; 300 rows;
#: widths of twelve orders.
CLUSTERS = {
    "one": (0, 0.0, [0.5], [1]),
    "narrow": (0, 0.3, [1e-6], [1]),
    "wide": (0, 0.5, [1e5], [2]),
    "mixed": (3, 2.0, [0.3, 1.5], [1, 2]),
    "forty": (0, 1.0, [1.0], [40]),
    "forty narrow": (2, 5.0, [0.1], [40]),
    "three hundred": (0, 0.0, [3.0], [300]),
    "scales": (0, 0.0, [1e6, 1.0, 1e-6], [2, 2, 2]),
}


@pytest.mark.parametrize("theta", [1e-12, 1e-6, 1e-3, 0.05, 0.5, 2, 8, 30])
@pytest.mark.parametrize("name", list(CLUSTERS))
@pytest.mark.parametrize("family", ["gamma", "inverse_gaussian"])
def test_integral_against_high_precision(family, name, theta):
    D, H, d, w = CLUSTERS[name]
    if family == "inverse_gaussian":
        D = 0  # (whose transform is differentiated only for the gamma)
    ref = _signed_sum(family, theta, D, H, d, w, 60 + sum(w))
    got = interval_log_integral([D], np.array([H]), d, w, [0], theta, family)
    assert abs(float(got[0] - ref)) < 1e-11 * max(1.0, abs(float(ref)))


@pytest.mark.parametrize("theta", [1e-3, 0.5, 2.0, 8.0])
@pytest.mark.parametrize("name", ["one", "mixed", "forty", "forty narrow"])
def test_lognormal_integral_against_high_precision(name, theta):
    # No closed form: mpmath's tanh-sinh quadrature over log u.
    D, H, d, w = CLUSTERS[name]
    with mp.workdps(30):

        def g(v):
            u = mp.exp(v)
            inside = mp.fsum(
                k * mp.log(-mp.expm1(-a * u)) for a, k in zip(d, w)
            )
            return D * v - H * u + inside - v**2 / (2 * mp.mpf(theta))

        sd = mp.sqrt(theta)
        grid = [i * sd / 4 for i in range(-48, 49)]
        ref = mp.log(mp.quad(lambda v: mp.exp(g(v)), grid, maxdegree=4))
        ref -= mp.log(2 * mp.pi * theta) / 2
    got = interval_log_integral(
        [D], np.array([H]), d, w, [0], theta, "lognormal"
    )
    assert abs(float(got[0] - ref)) < 1e-10 * max(1.0, abs(float(ref)))


def test_the_signed_sum_in_double_precision_loses_every_digit():
    # Why the integral is not taken as the sum it expands into.
    D, H, d, w = CLUSTERS["forty narrow"]
    exact = _signed_sum("gamma", 0.5, D, H, d, w, 120)
    lost = _signed_sum("gamma", 0.5, D, H, d, w, 15)
    assert abs(mp.re(lost) - exact) > 1
    got = interval_log_integral([D], np.array([H]), d, w, [0], 0.5, "gamma")
    assert abs(float(got[0] - exact)) < 1e-9


@pytest.mark.parametrize("theta", [1e-6, 0.05, 0.5, 4.0])
@pytest.mark.parametrize("name", ["one", "mixed", "forty"])
def test_integral_gradient_against_high_precision(name, theta):
    D, H, d, w = CLUSTERS[name]

    def value(p):
        return interval_log_integral([D], p[:1], p[2:], w, [0], p[1], "gamma")[
            0
        ]

    at = np.array([H, theta, *d], dtype=float)
    got = grad(value)(at)
    for i, x in enumerate(at):
        # (the difference itself in the reference's precision)
        with mp.workdps(100):
            step = mp.mpf(1e-12 * max(x, 1e-6))
            ends = []
            for sign in (-1, 1):
                q = [mp.mpf(v) for v in at]
                q[i] += sign * step
                ends.append(_signed_sum("gamma", q[1], D, q[0], q[2:], w, 100))
            ref = float((ends[1] - ends[0]) / (2 * step))
        assert abs(got[i] - ref) < 1e-6 * max(1.0, abs(ref))


@pytest.mark.parametrize("family", DENSITY)
def test_far_out_values_do_not_raise(family):
    # A search's trial points: hazards that overflow or vanish, and a
    # theta of any size. The other group's value is its own.
    for H, d in [(np.inf, 1.0), (1.0, np.inf), (np.nan, np.nan), (1e300, 0)]:
        for theta in (1e-300, 1e-12, 0.5, 1e20, 1e300):
            both = interval_log_integral(
                [0, 0],
                np.array([H, 1.0]),
                [d, 1.0],
                [1, 1],
                [0, 1],
                theta,
                family,
            )
            alone = interval_log_integral(
                [0], np.array([1.0]), [1.0], [1], [0], theta, family
            )
            assert not both[0] > 0
            if theta < 1:
                assert both[1] == pytest.approx(alone[0], rel=1e-11)


def test_groups_of_different_sizes_are_kept_apart():
    names = ["one", "forty", "mixed"]
    parts = [CLUSTERS[k] for k in names]
    D = [p[0] for p in parts]
    H = np.array([p[1] for p in parts])
    d = np.concatenate([p[2] for p in parts])
    w = np.concatenate([p[3] for p in parts])
    got = interval_log_integral(D, H, d, w, [0, 1, 2], 0.5, "gamma")
    alone = [
        interval_log_integral(
            [p[0]], np.array([p[1]]), *p[2:], [0], 0.5, "gamma"
        )
        for p in parts
    ]
    np.testing.assert_allclose(got, np.ravel(alone), rtol=1e-12)


# -- the likelihood of a data set -------------------------------------------


def _all_kinds(intervals=True):
    """Five groups, among them groups of one, with every kind of row."""
    rows = [
        # x_left, x_right, c, tl, z, n, group
        (4.0, 4.0, 0, 1.0, 0.0, 1, "a"),
        (7.0, 7.0, 1, 3.0, 1.0, 2, "a"),
        (3.0, 6.0, 2, 2.0, 0.5, 1, "a"),
        (5.0, 5.0, -1, 2.5, -0.5, 1, "b"),
        (9.0, 12.0, 2, 6.0, 0.3, 3, "c"),
        (2.0, 2.0, 0, -np.inf, 1.2, 1, "d"),
        (8.0, 8.0, 1, 7.0, 0.0, 1, "d"),
        (11.0, 11.0, 1, 10.0, 0.2, 1, "e"),
        (6.0, 6.0, 0, 0.0, 0.1, 1, "e"),
    ]
    if not intervals:
        rows = [r for r in rows if r[2] in (0, 1)]
    left, right, c, tl, z, n, g = zip(*rows)
    return {
        "x": np.column_stack([left, right]),
        "Z": np.array(z)[:, None],
        "c": np.array(c),
        "n": np.array(n),
        "groups": np.array(g),
        "tl": np.array(tl),
    }


def _neg_ll(fitter, params, x, Z, c, n, groups, tl=None, selects=None):
    """The fitter's own likelihood of the rows at ``params``."""
    rows = grouped_rows(x, Z, c, n, groups, tl, selects)
    data = rows.fit_data(rows.Z, fitter.dist.support, fitter.family)
    return float(
        fitter._neg_ll_of(np.asarray(params, float), data, rows.Z.shape[1])
    )


def _density(family, theta):
    """The frailty's density, from its textbook formula."""
    from scipy import stats

    if family == "gamma":
        return stats.gamma(1 / theta, scale=theta).pdf
    if family == "lognormal":
        return stats.lognorm(np.sqrt(theta)).pdf
    return stats.invgauss(theta, scale=1 / theta).pdf


def _by_integration(family, params, data, power=0, by_unit=False):
    """Each group's ``(E[u^power prod_i L_i(u)], E[prod_i S_i(tl_i)^u])``,
    its rows' probabilities written out and integrated over ``u``;
    ``by_unit`` divides each ``L_i(u)`` by its own ``S_i(tl_i)^u``."""
    alpha, beta, coef, theta = params
    pdf = _density(family, theta)
    out = []
    for g in np.unique(data["groups"]):
        at = np.flatnonzero(data["groups"] == g)

        def given(u, entry):
            total = 1.0
            for i in at:
                eta = u * np.exp(coef * data["Z"][i, 0])

                left, right = data["x"][i]
                tl, n = data["tl"][i], data["n"][i]
                gone = (max(tl, 0.0) / alpha) ** beta if by_unit else 0.0

                def S(t, eta=eta, gone=gone):
                    H = (max(t, 0.0) / alpha) ** beta
                    return np.exp(-eta * (H - gone))

                hazard = eta * beta / alpha * (left / alpha) ** (beta - 1)
                if entry:
                    p = S(tl)
                elif data["c"][i] == 0:
                    p = hazard * S(left)
                elif data["c"][i] == 1:
                    p = S(left)
                elif data["c"][i] == -1:
                    p = S(tl) - S(right)
                else:
                    p = S(left) - S(right)
                total *= p**n
            return total

        both = []
        for entry in (False, True):
            f = (
                lambda v: given(np.exp(v), entry)
                * pdf(np.exp(v))
                * np.exp(v * (1 + power * (not entry)))
            )
            both.append(
                quad(
                    f,
                    -120,
                    40,
                    points=[-30, -4, -1, 0, 1, 3, 8],
                    limit=500,
                    epsabs=0,
                    epsrel=1e-11,
                )[0]
            )
        out.append(both)
    return np.array(out)


@pytest.mark.parametrize("family", DENSITY)
@pytest.mark.parametrize("theta", [0.05, 0.6, 3.0])
@pytest.mark.parametrize("selects", ["groups", "units"])
def test_likelihood_is_the_integral_over_the_frailty(selects, family, theta):
    data = _all_kinds()
    params = np.array([8.0, 1.6, 0.4, theta])
    fitter = sp.Frailty(sp.Weibull, family=family)
    parts = _by_integration(family, params, data, by_unit=selects == "units")
    expected = -np.sum(np.log(parts[:, 0]))
    if selects == "groups":
        expected += np.sum(np.log(parts[:, 1]))
    # A log-normal group without intervals, and every group's entry, is the
    # Gauss-Hermite rule of families.py, whose stated error is 7e-8 at a
    # theta of 2 and 1e-5 at 5
    rough = family == "lognormal" and theta > 1
    got = _neg_ll(fitter, params, **data, selects=selects)
    assert got == pytest.approx(expected, rel=1e-8, abs=1e-5 if rough else 0)


@pytest.mark.parametrize("family", DENSITY)
@pytest.mark.parametrize("selects", ["groups", "units"])
def test_posterior_frailties_are_the_integrals_ratio(selects, family):
    data = _all_kinds()
    params = np.array([8.0, 1.6, 0.4, 0.6])
    fitter = sp.Frailty(sp.Weibull, family=family)
    rows = grouped_rows(**data, entry_selects=selects)
    held = rows.fit_data(rows.Z, fitter.dist.support, family)
    got = fitter._posterior_frailties(params, held, 1)
    options = {"by_unit": selects == "units"}
    first = _by_integration(family, params, data, power=1, **options)[:, 0]
    none = _by_integration(family, params, data, **options)[:, 0]
    np.testing.assert_allclose(got, first / none, rtol=1e-7)


@pytest.mark.parametrize("selects", ["groups", "units"])
def test_positive_stable_delayed_entry_by_its_transform(selects):
    # One event or none in a group: L(s) = exp(-s^a) and -L'(s).
    data = _all_kinds(intervals=False)
    alpha, beta, coef, theta = params = np.array([8.0, 1.6, 0.4, 0.35])
    a = 1 - theta
    eta = np.exp(coef * data["Z"][:, 0])
    t, tl = data["x"][:, 0], np.maximum(data["tl"], 0)
    expected = 0.0
    for g in np.unique(data["groups"]):
        at = data["groups"] == g
        n = data["n"][at]
        s = np.sum(n * eta[at] * (t[at] / alpha) ** beta)
        entry = np.sum(n * eta[at] * (tl[at] / alpha) ** beta)
        ev = at & (data["c"] == 0)
        assert ev.sum() <= 1
        if selects == "units":
            s, entry = s - entry, 0.0
        term = -(s**a) + entry**a
        if ev.any():
            hazard = eta[ev] * beta / alpha * (t[ev] / alpha) ** (beta - 1)
            term += np.log(hazard[0]) + np.log(a * s ** (a - 1))
        expected -= term
    fitter = sp.Frailty(sp.Weibull, family="positive_stable")
    assert _neg_ll(fitter, params, **data, selects=selects) == pytest.approx(
        expected, rel=1e-12
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("theta", [0.0, 1e-13])
@pytest.mark.parametrize("selects", ["groups", "units"])
def test_no_frailty_is_the_proportional_hazards_model(selects, family, theta):
    data = _all_kinds(intervals=family != "positive_stable")
    params = np.array([8.0, 1.6, 0.4])
    ph = sp.WeibullPH
    groups = data.pop("groups")
    held = sp.SurpyvalData(
        data["x"],
        data["c"],
        data["n"],
        np.column_stack([data["tl"], np.full(groups.size, np.inf)]),
        Z=data["Z"],
        group_and_sort=False,
    )
    expected = float(ph.neg_ll(held, *params))
    got = _neg_ll(
        sp.Frailty(sp.Weibull, family=family),
        [*params, theta],
        groups=groups,
        selects=selects,
        **data,
    )
    assert got == pytest.approx(expected, rel=1e-10)


def test_forms_of_the_same_row():
    data = _all_kinds()
    params = [8.0, 1.6, 0.4, 0.6]
    fitter = sp.WeibullFrailty

    def of(x, c, tl):
        return _neg_ll(
            fitter, params, x, data["Z"][:3], c, None, ["a", "a", "b"], tl
        )

    # Left censoring is an interval from the entry, or from 0
    left = of([4.0, 5.0, 6.0], [-1, 0, 1], [2.0, 1.0, 0.0])
    pair = of([[2.0, 4.0], 5.0, 6.0], [2, 0, 1], [2.0, 1.0, 0.0])
    assert left == pytest.approx(pair, rel=1e-13)
    assert of([4.0, 5.0, 6.0], [-1, 0, 1], None) == pytest.approx(
        of([[0.0, 4.0], 5.0, 6.0], [2, 0, 1], None), rel=1e-13
    )
    # An entry at or below the support's lower end is none, to the last bit
    plain = of([4.0, 5.0, 6.0], [0, 0, 1], None)
    assert of([4.0, 5.0, 6.0], [0, 0, 1], [0.0, -np.inf, 0.0]) == plain
    # A narrow interval's likelihood is the event's times its width
    x, width = np.array([4.0, 5.0, 6.0]), 1e-5
    narrow = np.column_stack([x - width / 2, x + width / 2])
    narrow[2] = 6.0
    close = of(narrow, [2, 2, 1], None) + 2 * np.log(width)
    assert close == pytest.approx(plain, abs=1e-7)


# -- the fits ---------------------------------------------------------------


def _simulate(seed, G, m, entry=False, step=None, family="gamma", end=25.0):
    """``G`` groups of ``m`` units from ``TRUTH``. With ``entry`` each unit
    has its own entry time and a group is kept where all its units are
    alive at theirs (the sampling the likelihood conditions on); with
    ``step`` the times are seen at inspections ``step`` apart, from a start
    of the unit's own."""
    rng = np.random.default_rng(seed)
    alpha, beta, coef, theta = TRUTH
    out = []
    while len(out) < G:
        if family == "gamma":
            u = rng.gamma(1 / theta, theta)
        else:
            u = np.exp(rng.normal(0, np.sqrt(theta)))
        z = rng.binomial(1, 0.5, m).astype(float)
        H = rng.exponential(1, m) / (u * np.exp(coef * z))
        t = alpha * H ** (1 / beta)
        tl = rng.uniform(0, 8, m) if entry else np.zeros(m)
        if np.all(t > tl):
            out.append(np.column_stack([t, tl, z, np.full(m, len(out))]))
    t, tl, z, g = np.concatenate(out).T
    c = (t > end).astype(int)
    x = np.minimum(t, end)
    data = {"Z": z[:, None], "groups": g.astype(int), "tl": tl}
    if step is None:
        return {"x": x, "c": c, **data}
    off = rng.uniform(0, step, x.size)
    lower = step * np.floor((x - off) / step) + off
    pairs = np.column_stack([np.maximum(lower, tl), lower + step])
    pairs[c == 1] = x[c == 1, None]
    return {"x": pairs, "c": np.where(c == 1, 1, 2), **data}


@pytest.mark.parametrize(
    "seed, family, entry, step",
    [
        (41, "gamma", True, None),
        (42, "gamma", False, 4.0),
        (43, "gamma", True, 4.0),
        (44, "lognormal", True, 4.0),
    ],
)
def test_the_truth_is_recovered(seed, family, entry, step):
    data = _simulate(seed, 500, 4, entry, step, family)
    model = sp.Frailty(sp.Weibull, family=family).fit(**data)
    assert model.maximum == "not proven"
    z = (model.params - TRUTH) / model.standard_errors()
    assert np.all(np.abs(z) < 3.5), z


def _picked(seed, G, m, family="gamma", step=None):
    """``G`` groups from ``TRUTH``, each of ``m`` units with their own
    entry times and covariates, each unit one of those of its group still
    alive at its entry: the groups are kept whatever their frailty."""
    rng = np.random.default_rng(seed)
    alpha, beta, coef, theta = TRUTH
    if family == "gamma":
        u = rng.gamma(1 / theta, theta, G)
    else:
        u = np.exp(rng.normal(0, np.sqrt(theta), G))
    g = np.repeat(np.arange(G), m)
    z = rng.binomial(1, 0.5, g.size).astype(float)
    tl = rng.uniform(0, 8, g.size)
    # (exponential in the cumulative hazard, so the rest of a survivor's is
    # exponential too)
    rate = u[g] * np.exp(coef * z)
    H = (tl / alpha) ** beta + rng.exponential(1, g.size) / rate
    t = alpha * H ** (1 / beta)
    data = {"Z": z[:, None], "groups": g, "tl": tl}
    if step is None:
        c = (t > 25.0).astype(int)
        return {"x": np.minimum(t, 25.0), "c": c, **data}
    # Inspected every ``step`` from entry
    lower = tl + step * np.floor((t - tl) / step)
    return {"x": np.column_stack([lower, lower + step]), "c": None, **data}


@pytest.mark.parametrize(
    "seed, family, step",
    [(61, "gamma", None), (62, "gamma", 4.0), (63, "lognormal", None)],
)
def test_units_picked_among_survivors_recover_the_truth(seed, family, step):
    data = _picked(seed, 500, 4, family, step)
    fitter = sp.Frailty(sp.Weibull, family=family)
    model = fitter.fit(**data, entry_selects="units")
    assert model.maximum == "not proven"
    z = (model.params - TRUTH) / model.standard_errors()
    assert np.all(np.abs(z) < 3.5), z
    # ... and the other assumption fails the same check
    other = fitter.fit(**data, entry_selects="groups")
    z = (other.params - TRUTH) / other.standard_errors()
    assert np.abs(z).max() > 3.5, z


def test_units_lost_before_entry_are_left_censored_rows():
    # What fit's notes say to do with them, in place of tl.
    rng = np.random.default_rng(52)
    alpha, beta, coef, theta = TRUTH
    groups = np.repeat(np.arange(500), 4)
    u = rng.gamma(1 / theta, theta, 500)[groups]
    z = rng.binomial(1, 0.5, 2000).astype(float)
    H = rng.exponential(1, 2000) / (u * np.exp(coef * z))
    t, tl = alpha * H ** (1 / beta), rng.uniform(0, 10, 2000)
    lost = t <= tl
    assert 300 < lost.sum() < 1000
    model = sp.WeibullFrailty.fit(
        np.where(lost, tl, t),
        Z=z[:, None],
        c=np.where(lost, -1, 0),
        groups=groups,
    )
    z = (model.params - TRUTH) / model.standard_errors()
    assert np.all(np.abs(z) < 3.5), z


def test_the_time_at_risk_alone_is_another_likelihood():
    # E[u^D exp(-u (H - A))], the counting-process form, takes the groups
    # alive at entry to have the population's frailties.
    from surpyval.univariate.regression.frailty.frailty_fitter import (
        group_frailty_ll,
    )

    data = _simulate(45, 500, 4, entry=True)
    model = sp.WeibullFrailty.fit(**data)
    x, tl, g = data["x"], data["tl"], data["groups"]
    alpha, beta, coef, theta = model.params
    eta = np.exp(coef * data["Z"][:, 0])
    event = data["c"] == 0
    D = np.bincount(g, event.astype(float))
    H = np.bincount(g, eta * (x / alpha) ** beta)
    A = np.bincount(g, eta * (tl / alpha) ** beta)
    hazard = eta * beta / alpha * (x / alpha) ** (beta - 1)
    events = np.sum(np.log(hazard[event]))
    ours = events + np.sum(
        group_frailty_ll(D, H, theta) - group_frailty_ll(0 * D, A, theta)
    )
    naive = events + np.sum(group_frailty_ll(D, H - A, theta))
    assert -model.neg_ll() == pytest.approx(ours, rel=1e-12)
    assert abs(naive - ours) > 5
    other = _neg_ll(
        sp.WeibullFrailty, model.params, n=None, **data, selects="units"
    )
    assert -other == pytest.approx(naive, rel=1e-12)


def test_narrow_intervals_give_the_exact_fit():
    data = _simulate(46, 80, 4, entry=True)
    exact = sp.WeibullFrailty.fit(**data)
    x = data["x"]
    pairs = np.column_stack([x * (1 - 1e-4), x * (1 + 1e-4)])
    pairs[data["c"] == 1] = x[data["c"] == 1, None]
    data.update(x=pairs, c=np.where(data["c"] == 1, 1, 2))
    seen = sp.WeibullFrailty.fit(**data)
    se = exact.standard_errors()
    assert np.all(np.abs(seen.params - exact.params) < 1e-3 * se)
    np.testing.assert_allclose(seen.standard_errors(), se, rtol=1e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_no_frailty_in_the_data_gives_the_proportional_hazards_fit(family):
    # Groups alternating in their events: less spread than independence.
    rng = np.random.default_rng(47)
    t = 10 * np.sort(rng.exponential(1, 120)) ** (1 / 1.8)
    groups = np.r_[np.arange(60), np.arange(60)[::-1]]
    Z = rng.normal(size=(120, 1))
    tl = 0.3 * t
    x, c = t, np.zeros(120, int)
    if family != "positive_stable":
        c = np.tile([0, 2, 2], 40)
        x = np.column_stack([t, np.where(c == 2, t + 2, t)])
    model = quietly(
        sp.Frailty(sp.Weibull, family=family).fit,
        x,
        Z=Z,
        c=c,
        groups=groups,
        tl=tl,
    )
    ph = sp.WeibullPH.fit(x, Z=Z, c=c, tl=tl)
    assert model.theta < 1e-6
    # (both searches stop within about 1e-5 of a standard error)
    apart = np.abs(model.params[:3] - ph.params)
    assert np.all(apart < 1e-3 * ph.standard_errors())
    assert model.neg_ll() == pytest.approx(ph.neg_ll(), rel=1e-9)
    np.testing.assert_allclose(list(model.frailties.values()), 1.0, atol=1e-5)


# -- covariates that separate the units -------------------------------------

#: Three groups of units ``(x, c, tl, z)``: with ``z`` 1 none failed, or
#: each was found failed at its first inspection and none was still running.
NONE_FAILED = [(5, 0, 1, 0), (9, 1, 2, 0), (7, 0, 3, 0), (4, 0, 0, 0)] + [
    (6, 1, 2, 1),
    (8, 1, 3, 1),
]
ALL_FAILED = [(5, 0, 1, 0), (9, 1, 2, 0), (7, 0, 3, 0), (4, 0, 0, 0)] + [
    (6, -1, 2, 1),
    (8, -1, 0, 1),
]


def _separated(rows):
    x, c, tl, z = np.array(rows, dtype=float).T
    groups = np.array(["a", "a", "b", "b", "a", "c"])
    return {"x": x, "c": c.astype(int), "tl": tl, "Z": z, "groups": groups}


@pytest.mark.parametrize("family", DENSITY)
@pytest.mark.parametrize(
    "rows, sign", [(NONE_FAILED, -1), (ALL_FAILED, 1)], ids=["none", "all"]
)
def test_separated_units_picked_among_survivors_are_refused(
    rows, sign, family
):
    data = _separated(rows)
    fitter = sp.Frailty(sp.Weibull, family=family)
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows without"):
        fitter.fit(**data, entry_selects="units")
    if family in ("gamma", "lognormal"):  # (which take a penalty)
        with pytest.raises(NoFiniteMaximumError, match="penalizer above 0"):
            fitter.fit(**data, entry_selects="units", penalizer=0.0)
    # (by the integral written out: it rises at every step)
    x = np.column_stack([data["x"], data["x"]])
    data.update(x=x, Z=data["Z"][:, None], n=np.ones(6))
    for theta in (0.3, 1.5):
        rise = [
            np.log(
                _by_integration(
                    family, (9.0, 1.4, sign * coef, theta), data, by_unit=True
                )[:, 0]
            ).sum()
            for coef in (0, 1, 2, 3)
        ]
        assert np.all(np.diff(rise) > 1e-3)


def test_separated_units_of_groups_that_survived_can_have_a_maximum():
    # Eight groups in which one unit entered at 5 and was seen until 5.1.
    # The larger the coefficient, the more surely such a group was left out
    # unless it is a hardy one, and the fewer failures are to be expected
    # of its other unit: the likelihood is highest at a coefficient of 1.06,
    # though no unit with z = 1 failed.
    kinds = [
        (8, [(10, 1, 0, 0), (5.1, 1, 5, 1)]),
        (6, [(0.1, 0, 0, 0), (0.2, 0, 0, 0), (0.3, 0, 0, 0)]),
        (3, [(2, 0, 0, 0), (3, 1, 0, 0)]),
        (2, [(0.5, 1, 0, 1), (1, 0, 0, 0)]),
    ]
    rows, groups = [], []
    for many, kind in kinds:
        for _ in range(many):
            groups += [len(set(groups))] * len(kind)
            rows += kind
    x, c, tl, z = np.array(rows, dtype=float).T
    data = {"c": c.astype(int), "tl": tl, "Z": z, "groups": groups}

    def log_like(rate, coef, theta):
        # the group's integral over a gamma frailty, in closed form
        k, risk, total = 1 / theta, rate * np.exp(coef * z), 0.0
        for g in range(max(groups) + 1):
            at = np.equal(groups, g)
            D = np.sum(c[at] == 0)
            H, A = np.sum((risk * x)[at]), np.sum((risk * tl)[at])
            total += np.sum(np.log(risk[at & (c == 0)]))
            total += gammaln(k + D) - gammaln(k) + k * np.log(k + A)
            total -= (k + D) * np.log(k + H)
        return total

    model = sp.ExponentialFrailty.fit(x, **data)
    assert model.maximum == "not proven"
    np.testing.assert_allclose(model.beta, [1.0572], atol=1e-3)
    assert -model.neg_ll() == pytest.approx(log_like(*model.params), abs=1e-9)
    assert -model.neg_ll() == pytest.approx(-16.316, abs=1e-3)

    def best(coef):
        found = [
            minimize(
                lambda p: -log_like(np.exp(p[0]), coef, np.exp(p[1])),
                start,
                method="Nelder-Mead",
            ).fun
            for start in ([-1, 0], [-1, 1], [-3, -1])
        ]
        return -min(found)

    # (run off either way it is lower)
    assert max(best(-20.0), best(20.0)) < -17
    # Picked among the survivors, the same units are refused
    with pytest.raises(NoFiniteMaximumError, match="separates the failures"):
        sp.ExponentialFrailty.fit(x, **data, entry_selects="units")


def test_groups_that_survived_are_refused_by_their_units_from_the_start():
    # With z = 1 no unit failed, and none of those entered late
    data = _separated(NONE_FAILED)
    data["tl"][data["Z"] == 1] = 0.0
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows without"):
        sp.WeibullFrailty.fit(**data)
    # ... one that did leaves it open: the fit runs
    data["tl"][-1] = 3.0
    quietly(sp.WeibullFrailty.fit, **data)


@pytest.mark.parametrize("law", [sp.Gumbel, sp.Normal])
def test_units_running_at_an_age_below_0_count(law):
    # With z = 1 three units were found failed, and one was still running
    # at -5: it was not counted, and the fit refused.
    x = np.array([-5, -4, -3, -2, -1, 1, 2, 3, 1, 2, 2.5, -5])
    data = {
        "c": [0, 0, 1, 0, 0, 0, 1, 0, -1, -1, -1, 1],
        "Z": np.repeat([0.0, 1.0], [8, 4]),
        "groups": np.tile([0, 1, 2], 4),
    }
    fitter = sp.Frailty(law)
    model = fitter.fit(x, **data)
    later = fitter.fit(x + 20, **data)
    assert model.neg_ll() == pytest.approx(later.neg_ll(), abs=1e-6)
    np.testing.assert_allclose(model.beta, later.beta, atol=1e-4)
    data["c"] = [0, 0, 1, 0, 0, 0, 1, 0, -1, -1, -1, -1]
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows without"):
        fitter.fit(x, **data)


@pytest.fixture(scope="module")
def fitted():
    data = _simulate(48, 60, 3, entry=True, step=4.0)
    return data, sp.WeibullFrailty.fit(**data)


def test_rows_in_any_order_and_counts(fitted):
    data, model = fitted
    order = np.random.default_rng(49).permutation(data["c"].size)
    again = sp.WeibullFrailty.fit(**{k: v[order] for k, v in data.items()})
    np.testing.assert_array_equal(again.params, model.params)
    twice = {k: np.concatenate([v, v]) for k, v in data.items()}
    counts = np.full(data["c"].size, 2)
    np.testing.assert_allclose(
        sp.WeibullFrailty.fit(**data, n=counts).params,
        sp.WeibullFrailty.fit(**twice).params,
        rtol=1e-6,
    )


@pytest.fixture(scope="module")
def picked():
    data = _picked(64, 60, 3, step=4.0)
    return data, sp.WeibullFrailty.fit(**data, entry_selects="units")


def test_the_sampling_is_kept_and_printed(fitted, picked):
    for (_, model), selects in ((fitted, "groups"), (picked, "units")):
        assert model.entry_selects == selects
        assert f"entry_selects={selects!r}" in repr(model)
        saved = model.to_dict()
        assert (saved["entry_selects"], saved["schema"]) == (selects, 8)
        again = strict_json_model_round_trip(model)
        assert again.entry_selects == selects
        assert repr(again) == repr(model)
        # (kept through a second saving)
        assert again.to_dict()["entry_selects"] == selects
        saved["entry_selects"] = "neither"
        with pytest.raises(ValueError, match="must be 'groups' or 'units'"):
            type(model).from_dict(saved)
    x, groups = [1.0, 2.0, 3.0, 5.0], [1, 1, 2, 2]
    plain = quietly(sp.WeibullFrailty.fit, x, groups=groups)
    assert plain.entry_selects is None
    assert "Delayed entry" not in repr(plain)
    assert "entry_selects" not in plain.to_dict()
    assert plain.to_dict()["schema"] < 8


def test_the_sampling_reaches_every_path(picked):
    data, model = picked
    n = None

    def own(params):
        return _neg_ll(sp.WeibullFrailty, params, n=n, **data, selects="units")

    assert own(model.params) == pytest.approx(model.neg_ll(), rel=1e-12)
    other = sp.WeibullFrailty.fit(**data)
    assert other.entry_selects == "groups"
    assert abs(other.params[0] / model.params[0] - 1) > 0.05
    # The refits of the bootstrap
    rows = np.arange(data["groups"].size)
    refit = model._refit(rows, model._fit_data["inv"])
    assert refit.entry_selects == "units"
    np.testing.assert_allclose(refit.params, model.params, rtol=1e-6)
    lo, hi = model.param_cb(
        "alpha", method="bootstrap", n_boot=20, random_state=1
    )
    assert lo < model.params[0] < hi
    # The likelihood-ratio bound: at each end the best of the other
    # parameters is chi2_1(0.95) / 2 below the fit
    from scipy.stats import chi2

    for end in model.param_cb("coef_0", method="lr"):
        rest = minimize(
            lambda p, end=end: own(
                [np.exp(p[0]), np.exp(p[1]), end, np.exp(p[2])]
            ),
            np.log(model.params[[0, 1, 3]]),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-9},
        )
        gap = 2 * (rest.fun - model.neg_ll())
        assert gap == pytest.approx(chi2.ppf(0.95, 1), abs=1e-4)
    # The penalised fit
    free = sp.WeibullFrailty.fit(
        **data, entry_selects="units", penalizer=1e-10
    )
    assert free.entry_selects == "units"
    np.testing.assert_allclose(free.params, model.params, rtol=1e-5)
    # The test of no frailty, whose null is one model for both
    ph = sp.WeibullPH.fit(**{k: v for k, v in data.items() if k != "groups"})
    res = zero_variance_test(model)
    assert res["loglik_null"] == pytest.approx(-ph.neg_ll(), rel=1e-9)
    assert res["statistic"] == pytest.approx(
        2 * (ph.neg_ll() - model.neg_ll()), rel=1e-6
    )
    # A DataFrame, by either way of giving the times
    frame = pd.DataFrame(
        {
            "lo": data["x"][:, 0],
            "hi": data["x"][:, 1],
            "tl": data["tl"],
            "z": data["Z"][:, 0],
            "g": data["groups"],
        }
    )
    names = {"group_col": "g", "tl_col": "tl", "Z_cols": "z"}
    named = sp.WeibullFrailty.fit_from_df(
        frame, xl_col="lo", xr_col="hi", **names, entry_selects="units"
    )
    np.testing.assert_array_equal(named.params, model.params)
    ends = sp.WeibullFrailty.fit_from_df(
        frame, "hi", **names, entry_selects="units"
    )
    assert ends.entry_selects == "units"
    np.testing.assert_array_equal(
        ends.params,
        sp.WeibullFrailty.fit(
            data["x"][:, 1],
            Z=data["Z"],
            groups=data["groups"],
            tl=data["tl"],
            entry_selects="units",
        ).params,
    )


def test_the_sampling_is_refused_where_it_says_nothing():
    x, groups = [1.0, 2.0, 3.0, 5.0], [1, 1, 2, 2]
    fit = sp.WeibullFrailty.fit
    with pytest.raises(ValueError, match="there is no 'tl': give tl"):
        fit(x, groups=groups, entry_selects="units")
    with pytest.raises(ValueError, match="there is no 'tl': give tl"):
        fit(x, groups=groups, Z=x, penalizer=0.1, entry_selects="groups")
    with pytest.raises(ValueError, match="entry_selects must be 'groups'"):
        fit(x, groups=groups, tl=0.5, entry_selects="rows")
    frame = pd.DataFrame({"x": x, "g": groups})
    with pytest.raises(ValueError, match="there is no 'tl': give tl"):
        sp.WeibullFrailty.fit_from_df(frame, "x", "g", entry_selects="units")
    with pytest.raises(ValueError, match="fit_bayes does not take delayed"):
        sp.WeibullFrailty.fit_bayes(x, groups=groups, entry_selects="units")


def test_every_form_of_the_data_is_one_fit(fitted):
    data, model = fitted
    held = sp.SurpyvalData(data["x"], data["c"], tl=data["tl"], Z=data["Z"])
    # (a SurpyvalData sorts its rows, and gives them back as they came)
    same = sp.WeibullFrailty.fit(held, groups=data["groups"])
    np.testing.assert_array_equal(same.params, model.params)
    frame = pd.DataFrame(
        {
            "lo": data["x"][:, 0],
            "hi": data["x"][:, 1],
            "c": data["c"],
            "entry": data["tl"],
            "z": data["Z"][:, 0],
            "site": data["groups"],
        }
    )
    named = sp.WeibullFrailty.fit_from_df(
        frame,
        group_col="site",
        xl_col="lo",
        xr_col="hi",
        c_col="c",
        tl_col="entry",
        Z_cols="z",
    )
    np.testing.assert_array_equal(named.params, model.params)
    assert named.parameter_names == ["alpha", "beta", "z", "theta"]
    # An exact time in one column, a range in two others
    frame["t"] = np.where(data["c"] == 1, data["x"][:, 0], np.nan)
    frame.loc[data["c"] == 1, ["lo", "hi"]] = np.nan
    seen = frame[data["c"] == 2]
    mixed = sp.WeibullFrailty.fit_from_df(
        seen.assign(t=np.nan), "t", "site", xl_col="lo", xr_col="hi"
    )
    pairs = sp.WeibullFrailty.fit(
        data["x"][data["c"] == 2], groups=data["groups"][data["c"] == 2]
    )
    np.testing.assert_array_equal(mixed.params, pairs.params)


def test_what_the_model_reports(fitted):
    data, model = fitted
    failures = int(np.sum(data["c"] != 1))
    assert model.n_events == failures < model.n_obs == data["c"].size
    nll, k = model.neg_ll(), 4
    assert model.bic() == pytest.approx(2 * nll + k * np.log(failures))
    assert set(model.frailties) == {str(g) for g in range(60)}
    again = strict_json_model_round_trip(model)
    np.testing.assert_array_equal(again.params, model.params)
    assert again.frailties == model.frailties
    assert again.bic() == model.bic()
    np.testing.assert_array_equal(
        again.sf([5, 10], [1], group=3), model.sf([5, 10], [1], group=3)
    )


def test_bounds_use_every_row(fitted):
    data, model = fitted
    # A bootstrap of the groups as they are is the fit itself
    rows = np.arange(data["c"].size)
    inv = model._fit_data["inv"]
    np.testing.assert_allclose(
        model._refit(rows, inv).params, model.params, rtol=1e-6
    )
    lo, hi = model.param_cb(
        "theta", method="bootstrap", n_boot=20, random_state=1
    )
    assert lo < model.theta < hi
    # The likelihood-ratio bound: the other parameters' maximum there is
    # chi2_1(0.95) / 2 below the fit's
    from scipy.stats import chi2

    for end in model.param_cb("coef_0", method="lr"):
        rest = minimize(
            lambda p: _neg_ll(
                sp.WeibullFrailty,
                [np.exp(p[0]), np.exp(p[1]), end, np.exp(p[2])],
                n=None,
                **data,
            ),
            np.log(model.params[[0, 1, 3]]),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-9},
        )
        gap = 2 * (rest.fun - model.neg_ll())
        assert gap == pytest.approx(chi2.ppf(0.95, 1), abs=1e-4)


def test_inverse_gaussian_theta_bound_with_intervals():
    # Its upper search asks for the limit of theta -> inf, a positive
    # stable frailty of index 1/2, whose density has a closed form.
    transform = lambda s: np.exp(-np.sqrt(s))  # noqa: E731
    got = interval_log_integral(
        [0], np.array([0.5]), [1.0, 2.0], [1, 1], [0], 0.5, "positive_stable"
    )
    s = transform(np.array([0.5, 1.5, 2.5, 3.5]))
    assert got[0] == pytest.approx(np.log(s[0] - s[1] - s[2] + s[3]))
    data = _simulate(50, 40, 3, step=4.0)
    model = sp.Frailty(sp.Weibull, family="inverse_gaussian").fit(**data)
    lo, hi = model.param_cb("theta", method="lr")
    assert 0 <= lo < model.theta < hi


def test_penalised_fit(fitted):
    data, model = fitted
    free = sp.WeibullFrailty.fit(**data, penalizer=1e-10)
    np.testing.assert_allclose(free.params, model.params, rtol=1e-5)
    held = sp.WeibullFrailty.fit(**data, penalizer=0.2)
    assert 0 < held.beta[0] < model.beta[0]
    assert held.neg_ll() > model.neg_ll()


def test_the_test_of_no_frailty(fitted):
    data, model = fitted
    groups = data["groups"]
    ph = sp.WeibullPH.fit(**{k: v for k, v in data.items() if k != "groups"})
    res = zero_variance_test(model)
    assert res["loglik_null"] == pytest.approx(-ph.neg_ll(), rel=1e-9)
    assert res["statistic"] == pytest.approx(
        2 * (ph.neg_ll() - model.neg_ll()), rel=1e-6
    )
    bare = {k: v for k, v in data.items() if k not in ("Z", "groups")}
    model = sp.WeibullFrailty.fit(**bare, groups=groups)
    alone = sp.Weibull.fit(**bare)
    res = zero_variance_test(model)
    assert res["loglik_null"] == pytest.approx(-alone.neg_ll(), rel=1e-9)


# -- what is refused --------------------------------------------------------


def test_positive_stable_refuses_intervals():
    data = _all_kinds()
    with pytest.raises(ValueError, match="'gamma', 'lognormal' or"):
        sp.Frailty(sp.Weibull, family="positive_stable").fit(**data)


def test_rows_all_right_censored_are_refused():
    with pytest.raises(ValueError, match="Every row is right-censored"):
        sp.WeibullFrailty.fit([1.0, 2.0, 3.0], c=[1, 1, 1], groups=[1, 1, 2])


def test_a_group_column_is_required():
    with pytest.raises(ValueError, match="group_col is required"):
        sp.WeibullFrailty.fit_from_df(pd.DataFrame({"x": [1.0]}), "x")


def test_the_cox_frailty_still_refuses_intervals():
    data = _all_kinds()
    del data["tl"]
    with pytest.raises(ValueError, match="supports only observed"):
        sp.CoxFrailty.fit(**data)


@pytest.mark.parametrize("how", ["flags", "pairs", "tl", "data", "frame"])
def test_fit_bayes_refuses_the_new_rows_by_name(how):
    data = _simulate(51, 20, 3, entry=True)
    x, c, tl = data["x"], data["c"], data["tl"]
    rest = {"Z": data["Z"], "groups": data["groups"]}
    fitter = sp.WeibullFrailty
    calls = {
        "flags": (x, {"c": np.where(c == 1, 1, -1), **rest}, "c = -1 or 2"),
        "pairs": (np.column_stack([x, x + 1]), rest, "c = -1 or 2"),
        "tl": (x, {"tl": tl, **rest}, "delayed entry"),
        "data": (
            sp.SurpyvalData(x, c, tl=tl, Z=data["Z"]),
            {"groups": rest["groups"]},
            "By maximum likelihood, WeibullFrailty.fit(data) takes left "
            "truncation (tl).",
        ),
    }
    if how == "frame":
        frame = pd.DataFrame({"x": x, "g": data["groups"]}).assign(c=-1)
        with pytest.raises(ValueError, match="fit_bayes does not take left"):
            fitter.fit_bayes_from_df(frame, "x", "g", c_col="c")
        return
    x, options, what = calls[how]
    refused = (
        r"fit_bayes does not take|^This Bayesian fit \(fit_bayes\) takes no"
    )
    with pytest.raises(ValueError, match=refused) as info:
        fitter.fit_bayes(x, **options)
    assert what in str(info.value)


def test_other_readers_of_the_rows_refuse(fitted):
    _, model = fitted
    from surpyval.bayes.frailty import FrailtyTarget

    with pytest.raises(ValueError, match="zero_variance_test"):
        model.diagnose()
    with pytest.raises(ValueError, match="exact and right-censored"):
        FrailtyTarget(model)
    with pytest.raises(ValueError, match="delayed entry.*pass x, c and Z"):
        model.concordance()


def test_the_concordance_of_the_rows_fitted_to():
    # (it said that the model did not keep them)
    rng = np.random.default_rng(65)
    z, twin = rng.normal(size=60), np.ones(60)
    x = 10 * rng.exponential(size=60) * np.exp(-z)
    c, n = (rng.random(60) < 0.3).astype(int), rng.integers(1, 3, 60)
    groups = np.arange(60) % 12
    Z = np.column_stack([twin, z])
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = sp.WeibullFrailty.fit(x, Z, c=c, n=n, groups=groups)
    rows = np.repeat(np.arange(60), n)
    again = model.concordance(x[rows], c[rows], Z[rows])
    assert model.concordance() == again
    assert model.beta[1] > 0 and again > 0.6
    restored = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError, match="restored with from_dict"):
        restored.concordance()
