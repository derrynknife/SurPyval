"""The curves of Cox fits to samples of a cohort: the bounds of a
case-cohort fit (``CaseCohortModel.cb``), and the baseline of a nested
case-control fit given the cohort's risk-set sizes (``at_risk=``).

There is no reference program for the case-cohort bounds with every
method, so they are checked against: the whole-cohort fit's own bounds,
to which they reduce when everyone is sampled; the definition, written
out here unit by unit and time by time; and numerical derivatives of the
baseline in each unit's weight. Their coverage of a known curve is
measured in ``tests/calibration/test_coverage_cox_sampled.py``.
"""

import itertools
import json
import math

import numpy as np
import pytest

from surpyval import CoxPH
from surpyval.serialisation import from_dict
from surpyval.univariate.regression.proportional_hazards import (
    _sampled_curves,
    case_cohort,
)
from surpyval.univariate.regression.proportional_hazards.case_cohort import (
    CASE_COHORT_METHODS,
    CaseCohortModel,
    NestedCaseControlModel,
)

QUERY = np.array([[0.0, 0.0], [1.2, 1.0], [-0.7, 1.0]])


def _cohort(N=400, late=True, ties=True, seed=20261227):
    rng = np.random.default_rng(seed)
    z = np.column_stack([rng.normal(size=N), rng.random(N) < 0.4])
    t = 12 * rng.weibull(1.4, N) * np.exp(-(z @ [0.5, -0.4]) / 1.4)
    end = rng.uniform(4, 9, N)
    tl = np.where(rng.random(N) < 0.4, rng.uniform(0, 3, N), 0.0)
    tl = tl if late else np.zeros(N)
    if ties:
        t, end, tl = np.ceil(2 * t) / 2, np.ceil(end) + 0.25, np.floor(tl)
    x, c = np.minimum(t, end), (t > end).astype(int)
    ok = x > tl
    return x[ok], z[ok], c[ok], tl[ok]


def _sample(method, late=True, ties=True, fraction=0.3, robust=False, **kw):
    """A seeded case-cohort sample of the cohort: the fit and its data."""
    x, z, c, tl = _cohort(late=late, ties=ties)
    rng = np.random.default_rng(5)
    group = z[:, 1].astype(int)
    sub = np.zeros(x.size, bool)
    if method.startswith("borgan"):
        for g, f in ((0, fraction), (1, min(1.0, 1.5 * fraction))):
            idx = np.flatnonzero(group == g)
            sub[rng.choice(idx, round(f * idx.size), replace=False)] = True
        size = {g: int(np.sum(group == g)) for g in (0, 1)}
    else:
        sub[rng.choice(x.size, round(fraction * x.size), False)] = True
        size = x.size
    keep = sub | (c == 0)
    strata = group[keep] if method.startswith("borgan") else None
    model = CoxPH.fit_case_cohort(
        x[keep],
        z[keep],
        sub[keep],
        size,
        c=c[keep],
        tl=tl[keep],
        method=method,
        sampling_strata=strata,
        robust=robust,
        **kw,
    )
    data = (x[keep], z[keep], c[keep], tl[keep], sub[keep], size, strata)
    return model, data


ALL = [(m, False) for m in CASE_COHORT_METHODS] + [("lin-ying", True)]
IDS = [m + ("-robust" if r else "") for m, r in ALL]


# -- everyone sampled: the bounds of the whole cohort's fit ----------------
@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
@pytest.mark.parametrize("bound_type", ["log-log", "log", "plain"])
@pytest.mark.parametrize("ties", [False, True], ids=["distinct", "ties"])
@pytest.mark.parametrize(
    "method", ["prentice", "self-prentice", "lin-ying", "borgan-i"]
)
def test_whole_cohort_is_coxph_cb(method, ties, bound_type, on):
    model, (x, z, c, tl, *_) = _sample(
        method, ties=ties, fraction=1.0, tie_method="breslow"
    )
    cox = CoxPH.fit(x, z, c=c, tl=tl, tie_method="breslow")
    t = np.array([0.5, 1.0, 2.7, 5.0, 8.0])
    for row in QUERY:
        np.testing.assert_allclose(
            model.cb(t, row, on=on, bound_type=bound_type),
            cox.cb(t, row, on=on, bound_type=bound_type),
            rtol=1e-10,
        )


@pytest.mark.parametrize(
    "method", ["prentice", "self-prentice", "lin-ying", "borgan-ii"]
)
def test_whole_cohort_with_efron_and_no_ties_is_coxph_cb(method):
    model, (x, z, c, tl, *_) = _sample(method, ties=False, fraction=1.0)
    cox = CoxPH.fit(x, z, c=c, tl=tl)
    t = np.array([0.5, 2.7, 8.0])
    np.testing.assert_allclose(
        model.cb(t, QUERY[1]), cox.cb(t, QUERY[1]), rtol=1e-10
    )


# -- the definition, written out -------------------------------------------
def _rows_of(method, data):
    """Each unit's risk multiplier at ``s`` in the baseline, by a plain
    rule: ``weight(i, s)``; and who stands for others, by stratum, with
    the factor of their squares."""
    x, _, c, tl, sub, size, strata = data
    k = x.size
    code = np.zeros(k, int) if strata is None else strata
    size = {0: size} if strata is None else size
    own = method in ("lin-ying", "borgan-ii")
    groups, up = [], np.zeros(k)
    for g, N in size.items():
        inside = code == g
        D = np.sum(inside & (c == 0))
        stands = inside & sub & ((c == 1) if own else True)
        M = N - D if own else N
        m = int(stands.sum())
        f = (1 - m / M) * (m / (m - 1) if strata is not None else 1)
        up[inside] = M / m
        groups.append((np.flatnonzero(stands), f))

    def weight(i, s):
        if not tl[i] < s <= x[i]:
            return 0.0
        if c[i] == 0 and (own or s == x[i]):
            return 1.0
        return up[i] if sub[i] else 0.0

    return weight, groups


def _by_definition(model, method, robust, data, t, row, standing, whole):
    """``Var H(t | row)`` from the definition: no running sums, no scaling."""
    x, z, c, *_ = data
    weight, groups = _rows_of(method, data)
    beta, k = model.beta, x.size
    risk = [math.exp(z[i] @ beta) for i in range(k)]
    H, naive = 0.0, 0.0
    drift = np.zeros(beta.size)
    g, f = np.zeros(k), np.zeros(k)
    own = method in ("lin-ying", "borgan-ii")
    for s in sorted({v for v, e in zip(x, c) if e == 0 and v <= t}):
        d = sum(1 for v, e in zip(x, c) if e == 0 and v == s)
        at = [(i, weight(i, s) * risk[i]) for i in range(k)]
        S0 = math.fsum(r for _, r in at)
        mean = sum(r * z[i] for i, r in at) / S0
        H += d / S0
        naive += d / S0**2
        drift += (row - mean) * d / S0
        for i, r in at:
            dying = c[i] == 0 and x[i] == s
            f[i] -= r * d / S0**2
            f[i] += dying / S0
            if not (dying or (own and c[i] == 0)):
                g[i] -= r * d / S0**2
    move = standing @ drift
    second = 0.0
    if method == "barlow":
        first = np.sum((whole @ drift + f) ** 2)
        for units, factor in groups:
            v, m = move[units] + g[units], g[units].mean()
            second += factor * (np.sum((v - m) ** 2) - np.sum(v**2))
        # (held to at least a whole cohort's variance)
        cohort = drift @ model.naive_covariance @ drift + naive
        second = max(second, min(cohort, first) - first)
    else:
        first = drift @ model.naive_covariance @ drift + naive
        if robust:
            up = np.array([weight(i, x[i]) for i in range(k)])
            first = np.sum((whole @ drift + f) ** 2 / up)
        for units, factor in groups:
            v = move[units] + g[units]
            centre = v.mean()
            if method in ("prentice", "self-prentice"):
                # (their dfbetas sum to 0)
                assert abs(move[units].sum()) < 1e-6
            second += factor * np.sum((v - centre) ** 2)
    return H, first + second


def _influences(method, robust, data, model):
    """The weighted dfbetas from the estimating equation's own weights:
    ``beta`` refitted with one unit's weight moved a little either way."""
    x, z, c, tl, sub, size, strata = data
    s = case_cohort._Sample(x, z, c, tl, sub, size, strata, strata is not None)
    kind = "self-prentice" if method == "prentice" else method
    rows = case_cohort._rows(s, kind)
    mean = z.mean(axis=0)
    step = 1e-4

    def beta(moved):
        lik = case_cohort._likelihood(
            {**rows, **moved}, mean, model.tie_method
        )
        return case_cohort._solve(lik, 1e-12, "")[0]

    def slope(mask, key):
        out = []
        for sign in (1, -1):
            value = rows[key].astype(float).copy()
            value[mask] *= 1 + sign * step
            out.append(beta({key: value}))
        return (out[0] - out[1]) / (2 * step)

    k, p = x.size, z.shape[1]
    standing, whole = np.zeros((k, p)), np.zeros((k, p))
    for i in range(k):
        mine = rows["unit"] == i
        stands = mine & rows["at_risk"]
        if stands.any():
            standing[i] = slope(stands, "rho")
        if method == "barlow":
            whole[i] = slope(mine, "w")
        elif robust:
            whole[i] = slope(mine, "w" if c[i] == 0 else "rho")
    return standing, whole


@pytest.mark.parametrize("method,robust", ALL, ids=IDS)
def test_bounds_are_the_definition(method, robust):
    """With late entry and ties, Breslow's: every sum over the units and
    times written out, the coefficients' influences by numerical
    derivatives of the fit in each unit's weight."""
    model, data = _sample(method, robust=robust, tie_method="breslow")
    standing, whole = _influences(method, robust, data, model)
    if method == "prentice":
        # (its variance is taken at Self-Prentice's estimate: cch's rule)
        other, _ = _sample("self-prentice", tie_method="breslow")
        np.testing.assert_allclose(model.covariance(), other.covariance())
    for t in (1.0, 3.0, 6.5):
        for row in QUERY:
            H, var = _by_definition(
                model, method, robust, data, t, row, standing, whole
            )
            scale = math.exp(row @ model.beta)
            assert model.Hf(t, row) == pytest.approx(scale * H, rel=1e-9)
            # (the lower bound of a wide one is cut at 0)
            hi = model.cb(t, row, on="Hf", bound_type="log")[1]
            se = (hi - model.Hf(t, row)) / 1.959963984540054
            assert se == pytest.approx(scale * math.sqrt(var), rel=2e-5)


@pytest.mark.parametrize("method", CASE_COHORT_METHODS)
def test_the_part_of_the_coefficients_is_covariance(method):
    """Far from the data the coefficients' part is everything: the bound's
    variance over the square of the distance goes to ``covariance()``."""
    model, _ = _sample(method)
    parts = model._sampled_parts
    j = -1
    far = 1e7
    q = np.array([far, 0.0]) * parts["A"][j] - parts["B"][j]
    var = q @ model.covariance() @ q + 2 * q @ parts["C"][j] + parts["V"][j]
    assert var / (far * parts["A"][j]) ** 2 == pytest.approx(
        model.covariance()[0, 0], rel=1e-5
    )


@pytest.mark.parametrize("method", CASE_COHORT_METHODS)
def test_influences_on_the_baseline_are_its_derivatives(method):
    """``g_i``: the baseline's slope in the log of a member's weight as
    one who stands for others, by moving it."""
    _, data = _sample(method)
    x, z, c, tl, sub, size, strata = data
    s = case_cohort._Sample(x, z, c, tl, sub, size, strata, strata is not None)
    kind = method if method in ("lin-ying", "borgan-ii") else "barlow"
    rows = case_cohort._rows(s, kind)
    rows["w"] = rows["w"] * rows["rho"]
    beta, mean = np.array([0.4, -0.3]), z.mean(axis=0)

    def parts(w):
        # One unit "sampled" of two: V - naive is half its square about
        # its own mean, 0; so read the slope off the whole influence
        return case_cohort.case_cohort_parts(
            {**rows, "w": w}, beta, mean, [], np.zeros_like(z)
        )

    for unit in np.flatnonzero(sub & (c == 1))[:4]:
        row = (rows["unit"] == unit) & rows["at_risk"]
        up, down = rows["w"].copy(), rows["w"].copy()
        up[row] *= 1 + 1e-5
        down[row] *= 1 - 1e-5
        slope = (parts(up)["A"] - parts(down)["A"]) / 2e-5
        # Only this unit's square kept, by its divisor
        divisor = np.full(x.size, np.inf)
        divisor[unit] = 1.0
        only = case_cohort.case_cohort_parts(
            rows, beta, mean, [], np.zeros_like(z), (np.zeros_like(z), divisor)
        )
        np.testing.assert_allclose(only["V"], slope**2, rtol=1e-6, atol=1e-16)


# -- what the bounds do -----------------------------------------------------
@pytest.mark.parametrize("method,robust", ALL, ids=IDS)
def test_a_smaller_subcohort_gives_wider_bounds(method, robust):
    x, z, c, tl = _cohort()
    cox = CoxPH.fit(x, z, c=c, tl=tl)
    model, _ = _sample(method, robust=robust)
    lo, hi = model.cb(5.0, QUERY[1])
    assert lo < model.sf(5.0, QUERY[1]) < hi

    # On the scale of log H, where the width does not turn on H itself
    def width(fit):
        return np.ptp(np.log(fit.cb(5.0, QUERY[1], on="Hf")))

    assert width(model) > width(cox)


@pytest.mark.parametrize("method,robust", ALL, ids=IDS)
def test_extreme_units_of_the_covariate_do_not_matter(method, robust):
    """Shifting the covariates by a constant that overflows ``exp`` moves
    neither the curve nor its bounds."""
    _, (x, z, c, tl, sub, size, strata) = _sample(method)
    fits = [
        CoxPH.fit_case_cohort(
            x,
            z + shift,
            sub,
            size,
            c=c,
            tl=tl,
            method=method,
            sampling_strata=strata,
            robust=robust,
        )
        for shift in (0.0, 300.0)
    ]
    t = [1.0, 3.0, 6.0]
    np.testing.assert_allclose(
        fits[1].cb(t, QUERY[1] + 300.0), fits[0].cb(t, QUERY[1]), rtol=1e-7
    )


def _alone_at_the_end(method, cohort=30):
    # The last death (9) comes after every subcohort member has left
    return CoxPH.fit_case_cohort(
        [1.0, 2.0, 3.0, 4.0, 5.0, 9.0],
        [0.1, 0.5, -0.2, 0.3, 0.6, 0.4],
        subcohort=[1, 1, 1, 1, 1, 0],
        c=[0, 1, 0, 1, 1, 0],
        cohort_size=cohort,
        method=method,
    )


@pytest.mark.parametrize("method", ["barlow", "lin-ying"])
def test_nan_from_where_nobody_stands_for_the_cohort(method):
    model = _alone_at_the_end(method)
    with pytest.warns(UserWarning, match=r"2 of 4 time\(s\).*from 9 on"):
        bounds = model.cb([1.0, 5.0, 9.0, 12.0], [0.2])
    np.testing.assert_array_equal(
        np.isnan(bounds), [[False] * 2, [False] * 2, [True] * 2, [True] * 2]
    )
    assert np.isfinite(model.sf([9.0, 12.0], [0.2])).all()
    # Before it, no warning (an error in this suite's settings or not)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(model.cb([1.0, 5.0], [0.2])).all()
    # and the restored model says the same
    back = from_dict(json.loads(json.dumps(model.to_dict())))
    with pytest.warns(UserWarning, match="from 9 on"):
        np.testing.assert_array_equal(
            back.cb([1.0, 5.0, 9.0, 12.0], [0.2]), bounds
        )


def test_everyone_sampled_has_bounds_to_the_end():
    # Nothing was sampled, so there is nothing to estimate at 9
    model = _alone_at_the_end("barlow", cohort=6)
    assert model.subcohort_size == 5
    everyone = CoxPH.fit_case_cohort(
        [1.0, 2.0, 3.0, 4.0, 5.0, 9.0],
        [0.1, 0.5, -0.2, 0.3, 0.6, 0.4],
        subcohort=np.ones(6),
        c=[0, 1, 0, 1, 1, 0],
        cohort_size=6,
        method="barlow",
    )
    assert np.isfinite(everyone.cb(9.0, [0.2])).all()


def test_barlow_in_a_tiny_sample_has_a_width():
    """Taking the mean's share off Barlow's squares left a variance below
    0 in some samples of 20 to 60 units (and no width, silently): it is
    held to at least a whole cohort's."""
    rng = np.random.default_rng(1)
    held = 0
    for _ in range(300):
        N = int(rng.integers(20, 60))
        z = rng.normal(size=N)
        t = rng.exponential(size=N) * np.exp(-0.5 * z)
        end = rng.uniform(0.2, 2, N)
        x, c = np.minimum(t, end), (t > end).astype(int)
        sub = np.zeros(N, bool)
        sub[rng.choice(N, int(rng.integers(4, N // 2)), False)] = True
        keep = sub | (c == 0)
        try:
            model = CoxPH.fit_case_cohort(
                x[keep], z[keep], sub[keep], N, c=c[keep], method="barlow"
            )
        except ValueError:  # (separated, or no case: refused)
            continue
        parts = model._sampled_parts
        known = ~np.isnan(parts["V"])
        t = parts["times"][known]
        if not t.size:
            continue
        for row in ([-2.0], [0.0], [2.0]):
            H = model.Hf(t, row)
            half = model.cb(t, row, on="Hf", bound_type="log")[:, 1] - H
            q = row[0] * parts["A"] - parts["B"][:, 0]
            whole = q**2 * model.naive_covariance[0, 0] + parts["V1"]
            squares = q**2 * model.covariance()[0, 0] + parts["V0"]
            squares += 2 * q * parts["C0"][:, 0]
            least = np.sqrt(np.minimum(whole, squares))[known]
            least = least * np.exp(row[0] * model.beta[0]) * 1.959963984540054
            assert np.all(half > 0)
            assert np.all(half >= least * (1 - 1e-9))
            held += int(np.sum(half <= least * (1 + 1e-9)))
    assert held > 0


@pytest.mark.parametrize("how", ["bootstrap", "lr"])
def test_other_kinds_of_bound_are_refused(how):
    model, _ = _sample("prentice")
    with pytest.raises(ValueError, match="CaseCohortModel.cb has no .*wald"):
        model.cb(3.0, QUERY[0], method=how)


# -- serialisation ----------------------------------------------------------
@pytest.mark.parametrize("method,robust", ALL, ids=IDS)
def test_case_cohort_round_trip(method, robust):
    model, _ = _sample(method, robust=robust)
    back = from_dict(json.loads(json.dumps(model.to_dict())))
    assert isinstance(back, CaseCohortModel)
    assert back.method == method
    assert back.cohort_size == model.cohort_size
    assert repr(back) == repr(model)
    t = np.array([0.1, 1.0, 3.0, 8.0])
    np.testing.assert_array_equal(back.cb(t, QUERY[1]), model.cb(t, QUERY[1]))
    np.testing.assert_array_equal(
        back.naive_covariance, model.naive_covariance
    )
    assert back.to_dict() == model.to_dict()
    with pytest.raises(ValueError, match="pseudo-likelihood"):
        back.aic()


# -- nested case-control ----------------------------------------------------
def _sets(x, z, c, tl, controls, joint, seed=3):
    """The matched sets of a cohort: every case, with ``controls`` drawn
    for each from the others at risk (``None``: all of them)."""
    rng = np.random.default_rng(seed)
    unit, code, case, n = [], [], [], []
    label = 0
    for t in np.unique(x[c == 0]):
        at = np.flatnonzero((tl < t) & (t <= x))
        dead = np.flatnonzero((x == t) & (c == 0))
        for group in [dead] if joint else [[i] for i in dead]:
            rest = np.setdiff1d(at, group)
            want = rest.size if controls is None else controls * len(group)
            drawn = rng.choice(rest, min(want, rest.size), replace=False)
            unit += [*group, *drawn]
            case += [1] * len(group) + [0] * drawn.size
            code += [label] * (len(group) + drawn.size)
            n += [at.size] * (len(group) + drawn.size)
            label += 1
    unit = np.array(unit)
    code, case, n = np.array(code), np.array(case), np.array(n)
    times = np.array([x[unit[(code == s) & (case == 1)][0]] for s in code])
    return {
        "Z": z[unit],
        "case": case,
        "sets": code,
        "x": times,
        "at_risk": n,
    }


@pytest.mark.filterwarnings("ignore:.*matched sets have no case")
@pytest.mark.parametrize("joint", [False, True], ids=["own", "shared"])
@pytest.mark.parametrize("ties", [False, True], ids=["distinct", "ties"])
def test_every_set_whole_is_coxph(ties, joint):
    """Everyone at risk in every set: Breslow's fit, curve and bounds, a
    tied case in a set of its own or in one for the time."""
    x, z, c, tl = _cohort(N=150, ties=ties)
    model = CoxPH.fit_nested_case_control(
        **_sets(x, z, c, tl, None, joint), tie_method="breslow"
    )
    cox = CoxPH.fit(x, z, c=c, tl=tl, tie_method="breslow")
    t = np.array([0.5, 2.0, 5.0, 8.0])
    np.testing.assert_allclose(
        model.sf(t, QUERY[1]), cox.sf(t, QUERY[1]), rtol=1e-10
    )
    np.testing.assert_allclose(
        model.cb(t, QUERY[1]), cox.cb(t, QUERY[1]), rtol=1e-10
    )
    np.testing.assert_allclose(model.Hf(t, QUERY[2]), cox.Hf(t, QUERY[2]))
    # (hf at the events: CoxPH's baseline has the censoring times too)
    np.testing.assert_allclose(
        model.hf(model.x, QUERY[2]), cox.hf(model.x, QUERY[2])
    )


def _chosen(r, a, b, d):
    """The covariance of two sums over ``d`` rows chosen with a chance
    proportional to the product of their ``r``: every subset listed."""
    sets = list(itertools.combinations(range(len(r)), d))
    p = np.array([math.prod(r[i] for i in s) for s in sets])
    p = p / p.sum()
    A = np.array([sum(a[i] for i in s) for s in sets])
    Bs = np.array([sum(b[i] for i in s) for s in sets])
    return p @ (A[:, None] * Bs) - (p @ A) * (p @ Bs)


def _set_terms(data, at, dead, n, beta):
    """What a set of several cases adds, by the formulas of its class."""
    r = np.exp(data["Z"][at] @ beta)
    d, m = len(dead), len(at)
    f = (n - d + 1) / (m - d + 1)
    case = data["case"][at] == 1
    own, rest = r[case], r[~case]
    S = d / sum(1 / (own.sum() - v + f * (v + rest.sum())) for v in own)
    if n == m:
        return 0.0, np.zeros(2)
    spread = (
        np.var(rest, ddof=1)
        if m - d > 1
        else max(S / n * (own.mean() - S / n), 0.0)
    )
    moves = (f - 1) ** 2 * np.var(own, ddof=1) / d
    moves += f**2 * (m - d) * spread * (1 - (m - d) / (n - d))
    both = _chosen(r, r, data["Z"][at], d)
    return d * (d - 1) * moves / S**4, (f - 1) * (d - 1) / S**2 * both


@pytest.mark.parametrize("d", [1, 2, 3, 6])
def test_the_law_of_which_units_are_the_cases(d):
    rng = np.random.default_rng(8)
    r, a, b = (
        rng.exponential(size=7),
        rng.normal(size=7),
        rng.normal(size=(7, 2)),
    )
    np.testing.assert_allclose(
        _sampled_curves._chosen_covariance(1e200 * r, a, b, d),
        _chosen(r, a, b, d),
        rtol=1e-9,
        atol=1e-12,
    )


def test_several_cases_in_a_set_vary_as_the_bounds_say():
    """One cohort, the controls and the cases' draw repeated: the variance
    of the curve at a high and a low covariate against the mean of the
    bounds' own. Without the set's two terms it was 0.7 and 1.2 times the
    right one there. (Seed, sizes and limits fixed before the first run.)"""
    rng = np.random.default_rng(31)
    beta, grid = 0.7, 0.05
    log_h, var = [], []
    for _ in range(250):
        z = rng.normal(size=300)
        t = np.ceil(2 * rng.exponential(size=300) * np.exp(-beta * z) / grid)
        end = np.floor(rng.uniform(1, 3, 300) / grid) + 0.5
        x, c = np.minimum(t, end) * grid, (t > end).astype(int)
        data = _sets(
            x, z[:, None], c, np.zeros(300), 2, True, seed=rng.integers(1e9)
        )
        model = CoxPH.fit_nested_case_control(**data)
        row = [model.Hf(1.0, [v]) for v in (1.5, -1.5)]
        width = [
            np.ptp(np.log(model.cb(1.0, [v], on="Hf"))) for v in (1.5, -1.5)
        ]
        log_h.append(np.log(row))
        var.append((np.array(width) / 2 / 1.959963984540054) ** 2)
    ratio = np.mean(var, axis=0) / np.var(log_h, axis=0, ddof=1)
    assert np.all((ratio > 0.75) & (ratio < 1.33)), ratio


def test_nan_from_where_a_sampling_stratum_has_left():
    """Borgan's: the last of one stratum's subcohort leaves at 3 while the
    other's go on; from the next death nobody stands for the stratum."""
    x = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0]
    model = CoxPH.fit_case_cohort(
        x,
        [0.1, 0.5, -0.2, 0.3, 0.6, 0.4, -0.5, 0.2, 0.1, -0.3],
        subcohort=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        c=[0, 1, 0, 1, 0, 1, 0, 1, 1, 1],
        cohort_size={"a": 12, "b": 14},
        sampling_strata=["a", "a", "b", "a", "b", "b", "b", "b", "b", "b"],
        method="borgan-i",
    )
    with pytest.warns(UserWarning, match="from 4 on.*strata"):
        bounds = model.cb([1.0, 2.7, 4.0, 6.0], [0.0])
    assert np.isnan(bounds[:, 0]).tolist() == [False, False, True, True]
    assert np.isfinite(model.sf([4.0, 6.0], [0.0])).all()


@pytest.mark.parametrize("joint", [False, True], ids=["own", "shared"])
def test_nested_baseline_is_the_definition(joint):
    x, z, c, tl = _cohort(N=150)
    data = _sets(x, z, c, tl, 2, joint)
    model = CoxPH.fit_nested_case_control(**data)
    assert isinstance(model, NestedCaseControlModel)
    beta, V = model.params, model.covariance()
    for t in (1.0, 3.0, 6.0):
        for row in QUERY:
            H = first = 0.0
            q, C = np.zeros(2), np.zeros(2)
            for s in np.unique(data["sets"]):
                at = np.flatnonzero(data["sets"] == s)
                if data["x"][at[0]] > t:
                    continue
                dead = [i for i in at if data["case"][i]]
                n, m, d = data["at_risk"][at[0]], len(at), len(dead)
                if d > 1:
                    more, both = _set_terms(data, at, dead, n, beta)
                    first, C = first + more, C + both
                for i in dead:
                    w = {
                        j: (
                            (n - d + 1) / (m - d + 1)
                            if j == i or not data["case"][j]
                            else 1.0
                        )
                        for j in at
                    }
                    r = {j: w[j] * math.exp(data["Z"][j] @ beta) for j in at}
                    S0 = math.fsum(r.values())
                    mean = sum(r[j] * data["Z"][j] for j in at) / S0
                    H += 1 / S0
                    first += 1 / S0**2
                    q += (row - mean) / S0
            scale = math.exp(row @ beta)
            assert model.Hf(t, row) == pytest.approx(scale * H, rel=1e-10)
            hi = model.cb(t, row, on="Hf", bound_type="log")[1]
            assert (hi - scale * H) / 1.959963984540054 == pytest.approx(
                scale * math.sqrt(first + q @ V @ q + 2 * q @ V @ C),
                rel=1e-10,
            )


def test_at_risk_changes_no_coefficient():
    x, z, c, tl = _cohort(N=150)
    data = _sets(x, z, c, tl, 2, False)
    model = CoxPH.fit_nested_case_control(**data)
    plain = CoxPH.fit_nested_case_control(
        data["Z"], data["case"], data["sets"]
    )
    np.testing.assert_array_equal(model.params, plain.params)
    np.testing.assert_array_equal(model.covariance(), plain.covariance())
    assert model.log_likelihood == plain.log_likelihood
    test, same = model.likelihood_ratio_test(), plain.likelihood_ratio_test()
    assert test == same
    assert model.bic() == plain.bic()


def test_a_case_without_a_control_counts_in_the_baseline():
    Zs = np.array([1.2, 0.1, -0.4, 0.8, 0.3, -1.0, 0.0, 0.5, -0.2, 0.7])
    case = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1])
    sets = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4])
    n = np.array([20, 20, 20, 15, 15, 15, 9, 9, 9, 1])
    with pytest.warns(UserWarning, match="still counts in the baseline"):
        model = CoxPH.fit_nested_case_control(
            Zs, case, sets, x=sets, at_risk=n
        )
    assert model.x.tolist() == [1.0, 2.0, 3.0, 4.0]
    jump = model.Hf(4.0, [0.7]) - model.Hf(3.0, [0.7])
    assert jump == pytest.approx(1.0)  # alone at risk


@pytest.mark.parametrize("known", [True, False])
def test_nested_round_trip(known):
    x, z, c, tl = _cohort(N=150)
    data = _sets(x, z, c, tl, 2, True)
    if not known:
        del data["x"], data["at_risk"]
    model = CoxPH.fit_nested_case_control(**data)
    back = from_dict(json.loads(json.dumps(model.to_dict())))
    assert isinstance(back, NestedCaseControlModel)
    assert repr(back) == repr(model)
    assert back.sets == model.sets
    assert back.log_likelihood == model.log_likelihood
    assert back.bic() == model.bic()
    if known:
        np.testing.assert_array_equal(
            back.cb([1.0, 5.0], QUERY[1]), model.cb([1.0, 5.0], QUERY[1])
        )
    else:
        for name in ("sf", "cb", "qf", "random", "at"):
            with pytest.raises(ValueError, match="no baseline.*at_risk"):
                getattr(back, name)([0.5], [1.0, 0.0])


@pytest.mark.parametrize(
    "change,match",
    [
        ({"x": None}, "at_risk was given without x"),
        ({"at_risk": None}, "x was given without at_risk"),
        ({"at_risk": [2, 2, 2, 9, 9, 9]}, "smaller than the set"),
        ({"at_risk": [8, 8, 7, 5, 5, 5]}, "at_risk differs within 1"),
        ({"x": [1, 2, 2, 3, 3, 3]}, "x differs within 1"),
        ({"x": [1, 1, 1, 1, 1, 1]}, "between sets at the same time"),
        ({"x": [1, 2]}, "one value per row"),
        ({"x": [1, 1, np.nan, 3, 3, 3]}, "missing or infinite"),
    ],
)
def test_risk_set_refusals(change, match):
    kw = {"x": [1, 1, 1, 3, 3, 3], "at_risk": [8, 8, 8, 5, 5, 5], **change}
    with pytest.raises(ValueError, match=match):
        CoxPH.fit_nested_case_control(
            [1.2, 0.1, -0.4, 0.2, 0.3, -1.0],
            [1, 0, 0, 1, 0, 0],
            [1, 1, 1, 2, 2, 2],
            **kw,
        )
