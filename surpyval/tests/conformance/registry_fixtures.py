"""The conformance registry's fixtures (see ``registry.py``).

Tiny and built without a random number generator -- quantiles of a
known distribution, in a fixed order -- so a failure reproduces from
the case alone.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Fixtures (deterministic: quantiles of a known model, in a fixed order)
# ---------------------------------------------------------------------------
def quantiles(size, scale=10.0, shape=2.0):
    """``size`` Weibull(scale, shape) plotting-position quantiles."""
    u = (np.arange(1, size + 1) - 0.3) / (size + 0.4)
    return scale * (-np.log1p(-u)) ** (1.0 / shape)


def scramble(size):
    """A fixed, thoroughly unsorted order of ``range(size)``."""
    stride = next(s for s in (5, 7, 11, 13) if np.gcd(s, size) == 1)
    return (np.arange(size) * stride + 3) % size


def uni_data():
    """12 rows: exact and right-censored values, some with counts > 1."""
    x = np.round(quantiles(12), 3)
    c = np.zeros(12, int)
    c[[4, 9]] = 1
    n = np.ones(12, int)
    n[[2, 7]] = [2, 3]
    return {"x": x, "c": c, "n": n}


def genf_data():
    """40 rows with a heavy upper tail, the quantiles of a generalised F
    (mu 1, sigma 0.6, Q 0.3, P 3) at (i - 1/2) / 40, two right censored
    and two with counts above 1. On ``uni_data`` the generalised F's
    likelihood is largest at P = 0, the edge of its range where it is the
    generalised gamma; here its maximum is inside (P about 0.73)."""
    x = np.array(
        [
            0.111,
            0.276,
            0.421,
            0.557,
            0.687,
            0.812,
            0.933,
            1.051,
            1.168,
            1.283,
            1.396,
            1.509,
            1.622,
            1.735,
            1.849,
            1.964,
            2.081,
            2.2,
            2.322,
            2.448,
            2.58,
            2.717,
            2.861,
            3.015,
            3.179,
            3.356,
            3.549,
            3.763,
            4.001,
            4.271,
            4.582,
            4.947,
            5.386,
            5.927,
            6.622,
            7.557,
            8.909,
            11.095,
            15.472,
            31.615,
        ]
    )
    c = np.zeros(40, int)
    c[[13, 26]] = 1
    n = np.ones(40, int)
    n[[2, 7]] = [2, 3]
    return {"x": x, "c": c, "n": n}


def uni_exact_data():
    """``uni_data`` with every value exactly observed: a Uniform's MLE has
    bounds on such data only (#460, #2524)."""
    data = uni_data()
    data["c"] = np.zeros_like(data["c"])
    return data


def uni_open_data():
    """``uni_data`` with its last three units still running: a Uniform's
    last age is then past them all, and hangs on every row."""
    data = uni_data()
    data["c"] = np.zeros_like(data["c"])
    data["c"][np.argsort(data["x"])[-3:]] = 1
    return data


def xcnt_data():
    """Every censoring type, with left truncation: the full data model."""
    x = np.array(
        [
            [1.0, 1.0],
            [2.0, 3.5],
            [3.0, 3.0],
            [4.0, 7.0],
            [5.5, 5.5],
            [6.0, 6.0],
            [7.5, 12.0],
            [9.0, 9.0],
            [11.0, 11.0],
            [14.0, 14.0],
        ]
    )
    c = np.array([0, 2, 0, 2, 1, -1, 2, 0, 0, 1])
    n = np.array([1, 1, 2, 1, 1, 1, 1, 2, 1, 1])
    tl = np.array([0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0])
    return {"x": x, "c": c, "n": n, "tl": tl}


def offset_data():
    d = uni_data()
    d["x"] = d["x"] + 5.0
    return d


def lfp_data():
    """A population a third of which is still running long after the rest
    have failed: a limited failure population."""
    d = uni_data()
    return {
        "x": np.r_[d["x"], 40.0, 45.0],
        "c": np.r_[d["c"], 1, 1],
        "n": np.r_[d["n"], 4, 4],
    }


def lfp_count_data():
    """Monthly return counts of 1000 units, 3% of them defective (Weibull
    scale 2 months, shape 0.7) and the rest wearing out (scale 120 months,
    shape 3), observed for 24 months: interval-censored counts, as
    warranty data come. The default start of a Weibull with ``lfp=True``
    ran ``p`` to 1 and reported a verified maximum 0.84 below the one at
    ``p = 0.032`` (#579)."""
    months = np.array([1, 2, 3, 4, 5, 6, 8, 18, 20, 22, 24.0])
    return {
        "x": np.r_[np.column_stack([months - 1, months]), [[24.0, 24.0]]],
        "c": np.r_[np.full(months.size, 2), 1],
        "n": np.array([7, 5, 4, 2, 1, 2, 1, 1, 2, 1, 1, 973]),
    }


def zi_data():
    """Two dead-on-arrival zeros in front of the usual sample."""
    d = uni_data()
    return {
        "x": np.r_[0.0, d["x"]],
        "c": np.r_[0, d["c"]],
        "n": np.r_[2, d["n"]],
    }


def mixture_data():
    x = np.r_[np.linspace(2.0, 6.0, 10), np.linspace(20.0, 40.0, 10)]
    n = np.ones(20, int)
    n[[2, 15]] = 2
    return {"x": x, "c": np.zeros(20, int), "n": n}


def discrete_data(start=0):
    x = np.array([0, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8]) + start
    c = np.zeros(12, int)
    c[[5, 10]] = 1
    n = np.ones(12, int)
    n[[2, 7]] = [2, 3]
    return {"x": x, "c": c, "n": n}


def beta_geometric_data():
    """40 draws from BetaGeometric(3, 5), right censored above 8: more
    dispersed than a Geometric, so the fit has an interior maximum (a, b =
    1.72, 3.01). ``discrete_data`` is under-dispersed for it: its fit runs
    to the geometric limit, where the likelihood has no finite maximum
    (#392), and no bound can be tested there."""
    return {
        "x": np.array([1, 2, 3, 4, 6, 7, 8]),
        "c": np.array([0, 0, 0, 0, 0, 0, 1]),
        "n": np.array([14, 9, 4, 3, 4, 1, 5]),
    }


def binary_data():
    return {
        "x": np.array([0, 1, 1, 0, 1, 1, 0]),
        "n": np.array([1, 2, 1, 1, 1, 3, 1]),
    }


def exact_event_data():
    return {
        "x": np.array([2.0, 3.0, 4.0, 5.0, 6.0]),
        "c": np.array([1, 1, -1, -1, -1]),
        "n": np.array([1, 2, 1, 1, 1]),
    }


def unit_interval_data():
    x = np.array([0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8])
    n = np.ones(10, int)
    n[[2, 6]] = 2
    return {"x": x, "c": np.zeros(10, int), "n": n}


def beta4_interior_data():
    """60 quantiles of 2 + 3 Beta(6, 6), rounded: a Beta4 fit with both
    ends outside the data and both shapes above 2, a local maximum of the
    likelihood (Smith 1985; ``maximum == "not proven"``), where
    ``unit_interval_data``'s fit has none (#1862). Two of them are counted
    twice (the counts property needs counts); ``test_beta4_no_maximum.py``
    takes each once."""
    x = np.array(
        [
            2.5613, 2.7014, 2.782, 2.8421, 2.8913, 2.9338, 2.9715, 3.0058,
            3.0374, 3.0668, 3.0946, 3.1209, 3.146, 3.1701, 3.1934, 3.2159,
            3.2378, 3.2591, 3.2799, 3.3003, 3.3203, 3.34, 3.3594, 3.3786,
            3.3976, 3.4165, 3.4352, 3.4538, 3.4723, 3.4908, 3.5092, 3.5277,
            3.5462, 3.5648, 3.5835, 3.6024, 3.6214, 3.6406, 3.66, 3.6797,
            3.6997, 3.7201, 3.7409, 3.7622, 3.7841, 3.8066, 3.8299, 3.854,
            3.8791, 3.9054, 3.9332, 3.9626, 3.9942, 4.0285, 4.0662, 4.1087,
            4.1579, 4.218, 4.2986, 4.4387,
        ]
    )  # fmt: skip
    n = np.ones(60, int)
    n[[15, 44]] = 2
    return {"x": x, "c": np.zeros(60, int), "n": n}


N_REG = 30


def reg_data():
    """30 rows, a binary and a continuous covariate, 5 right censored."""
    z0 = np.tile([0.0, 1.0], N_REG // 2)
    z1 = np.round(np.linspace(-1.0, 1.0, N_REG), 3)
    life = quantiles(N_REG, 1.0, 2.0)[scramble(N_REG)]
    x = np.round(10.0 * np.exp(-0.5 * z0 + 0.3 * z1) * life, 3)
    c = np.zeros(N_REG, int)
    c[::7] = 1
    n = np.ones(N_REG, int)
    n[[3, 11]] = 2
    return {"x": x, "Z": np.column_stack([z0, z1]), "c": c, "n": n}


def case_cohort_data():
    """A cohort of 60 units of ``reg_data``'s kind, 40 of them censored:
    the subcohort, a third of it, and every case."""
    N = 60
    z0 = np.tile([0.0, 1.0], N // 2)
    z1 = np.round(np.linspace(-1.0, 1.0, N), 3)
    life = quantiles(N, 1.0, 2.0)[scramble(N)]
    t = np.round(10.0 * np.exp(-0.5 * z0 + 0.3 * z1) * life, 3)
    c = (np.arange(N) % 3 > 0).astype(int)
    x = np.where(c == 1, np.round(0.8 * t, 3), t)
    sub = np.arange(N) // 2 % 3 == 0
    # One of the subcohort outlives every case: somebody stands for the
    # cohort at the last death, so the curve has bounds to the end
    x[np.flatnonzero(sub & (c == 1))[0]] = np.ceil(x.max()) + 1.0
    keep = sub | (c == 0)
    return {
        "x": x[keep],
        "Z": np.column_stack([z0, z1])[keep],
        "c": c[keep],
        "subcohort": sub[keep],
        "cohort_size": N,
    }


def nested_case_control_data():
    """Every case of the cohort of 30 of ``reg_data`` with two others at
    risk (every one there is, late), and the risk sets' sizes."""
    d = reg_data()
    unit, case, sets, size = [], [], [], []
    for s, i in enumerate(np.flatnonzero(d["c"] == 0)):
        at = np.flatnonzero(d["x"] >= d["x"][i])
        rest = at[at != i]
        if not rest.size:
            continue
        drawn = rest[scramble(rest.size)[:2]]
        unit += [i, *drawn]
        case += [1] + [0] * drawn.size
        sets += [s] * (1 + drawn.size)
        size += [at.size] * (1 + drawn.size)
    first = dict(zip(sets[::-1], unit[::-1]))
    return {
        "Z": d["Z"][unit],
        "case": np.array(case),
        "sets": np.array(sets),
        "x": np.array([d["x"][first[s]] for s in sets]),
        "at_risk": np.array(size),
    }


def discrete_reg_data():
    """``reg_data``'s lives counted in whole units, ``ceil(x / 2)``: counts
    1 to 9, no failure on count 5 and every unit at risk failing on count
    9 (a free baseline's hazard of 0 and of 1). For
    ``DiscreteTimeRegression``."""
    d = reg_data()
    d["x"] = np.ceil(d["x"] / 2.0)
    return d


#: Counts at which ``DiscreteTimeRegression`` is queried (one past the
#: data, where a free baseline's curve holds).
X_DREG = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 12.0])


def discrete_cr_data():
    """``cr_data``'s lives counted in whole units, ``ceil(x / 4)``, with
    its causes and covariate. For ``DiscreteTimeCompetingRisks``."""
    d = cr_data(True)
    d["x"] = np.ceil(d["x"] / 4.0)
    return d


def tail_censored_reg_data():
    """``reg_data`` with follow-up ending at 13.6: the 5 units still at
    risk then are censored. A model whose additive part is a
    least-squares fit at each event time (Aalen's, the Cox-Aalen model)
    cannot estimate an increment where so few units are at risk, as at
    ``reg_data``'s last five times, and its predictions are nan after
    where it stops."""
    d = reg_data()
    d["c"] = np.where(d["x"] > 13.6, 1, d["c"])
    return d


def ic_reg_data():
    """The regression fixture's 30 lives seen at inspections every 2: an
    interval ``(lo, lo + 2]`` for most, every fifth from the third exact,
    every seventh right censored at its last inspection, and a life
    before the first inspection left censored at 2; counts 2 on two
    rows. For ``IntervalCoxPH``."""
    z0 = np.tile([0.0, 1.0], N_REG // 2)
    z1 = np.round(np.linspace(-1.0, 1.0, N_REG), 3)
    life = quantiles(N_REG, 1.0, 2.0)[scramble(N_REG)]
    t = np.round(10.0 * np.exp(-0.5 * z0 + 0.3 * z1) * life, 3)
    lo = 2.0 * np.floor(t / 2.0)
    x = np.column_stack([lo, lo + 2.0])
    c = np.full(N_REG, 2)
    rows = np.arange(N_REG)
    exact = rows % 5 == 2
    x[exact] = t[exact, None]
    c[exact] = 0
    right = rows % 7 == 0
    x[right] = lo[right, None]
    c[right] = 1
    left = (c == 2) & (lo == 0.0)
    x[left] = 2.0
    c[left] = -1
    n = np.ones(N_REG, int)
    n[[3, 11]] = 2
    return {"x": x, "Z": np.column_stack([z0, z1]), "c": c, "n": n}


N_CURE = 60


def cure_data():
    """60 rows for the mixture-cure regressions: the regression
    fixture's covariates and lives, where 2 units in 5 with ``z0 = 0``
    and 3 in 5 with ``z0 = 1`` never fail and are still running at 60,
    far past the lives (a plateau)."""
    z0 = np.tile([0.0, 1.0], N_CURE // 2)
    z1 = np.round(np.linspace(-1.0, 1.0, N_CURE), 3)
    life = quantiles(N_CURE, 1.0, 2.0)[scramble(N_CURE)]
    x = np.round(10.0 * np.exp(-0.5 * z0 + 0.3 * z1) * life, 3)
    pair = np.arange(N_CURE) // 2
    cured = np.where(z0 == 0, pair % 5 < 2, pair % 5 < 3)
    x = np.where(cured, 60.0, x)
    n = np.ones(N_CURE, int)
    n[[3, 11]] = 2
    return {
        "x": x,
        "Z": np.column_stack([z0, z1]),
        "c": cured.astype(int),
        "n": n,
    }


N_EQUIVALENCE = 40


def equivalence_data():
    """40 units on two clocks for the equivalent-scale fits: ``x`` (hours)
    and ``x2`` (starts), each unit at its own constant start rate (0,
    0.1, 0.3 or 1 per hour), with one start worth 2 hours; every fifth
    unit still running at half its life, and two rows counted twice."""
    m = N_EQUIVALENCE
    rate = np.tile([0.0, 0.1, 0.3, 1.0], m // 4)
    life = quantiles(m, 10.0, 2.0)[scramble(m)]
    c = (np.arange(m) % 5 == 4).astype(int)
    life = np.where(c == 1, life / 2.0, life)
    x = np.round(life / (1.0 + 2.0 * rate), 3)
    n = np.ones(m, int)
    n[[3, 11]] = 2
    return {"x": x, "x2": np.round(rate * x, 3), "c": c, "n": n}


def equivalence_covariate_data():
    """``equivalence_data`` with two covariates: ``z0``, 1 on every other
    pair of units (so that it is not a rate of use), whose lives are a
    third shorter for it, and ``z1``, which rises evenly from -1 to 1 down
    the rows, without effect."""
    data = equivalence_data()
    m = N_EQUIVALENCE
    z0 = (np.arange(m) // 4 % 2).astype(float)
    z1 = np.round(np.linspace(-1.0, 1.0, m), 3)
    pace = np.where(z0 == 1, 1.5, 1.0)
    x = np.round(data["x"] / pace, 3)
    x2 = np.round(data["x2"] / pace, 3)
    return {**data, "x": x, "x2": x2, "Z": np.column_stack([z0, z1])}


def service_data():
    """40 items that age ``exp(0.25 s)`` times as fast a time ``s`` after a
    service, each serviced at an interval of its own (1, 2, 4 or 7) or, the
    last of every ten, never; every fifth still running at half its life,
    and two rows counted twice. ``services`` is an object array of each
    row's service times."""
    m = N_EQUIVALENCE
    gap = np.tile([1.0, 2.0, 4.0, 7.0, 1.0, 2.0, 4.0, 7.0, 2.0, 40.0], 4)
    aged = quantiles(m, 14.0, 2.5)[scramble(m)]
    # the age whose effective age that is: whole intervals, and the rest
    each = np.expm1(0.25 * gap) / 0.25
    done = np.floor(aged / each)
    x = done * gap + np.log1p(0.25 * (aged - done * each)) / 0.25
    c = (np.arange(m) % 5 == 4).astype(int)
    x = np.round(np.where(c == 1, x / 2.0, x), 3)
    services = np.empty(m, dtype=object)
    for j in range(m):
        services[j] = np.arange(gap[j], x[j], gap[j])
    n = np.ones(m, int)
    n[[3, 11]] = 2
    return {"x": x, "services": services, "c": c, "n": n}


def zi_reg_data():
    """60 rows for the zero-inflated regressions: the regression
    fixture's covariates and lives, where 1 unit in 10 with ``z0 = 0``
    and 2 in 10 with ``z0 = 1`` fail at time 0 (dead on arrival), and
    every seventh of the rest is right censored."""
    z0 = np.tile([0.0, 1.0], N_CURE // 2)
    z1 = np.round(np.linspace(-1.0, 1.0, N_CURE), 3)
    life = quantiles(N_CURE, 1.0, 2.0)[scramble(N_CURE)]
    x = np.round(10.0 * np.exp(-0.5 * z0 + 0.3 * z1) * life, 3)
    pair = np.arange(N_CURE) // 2
    doa = np.where(z0 == 0, pair % 10 == 0, pair % 5 == 0)
    x = np.where(doa, 0.0, x)
    c = np.zeros(N_CURE, int)
    c[1::7] = 1
    c[doa] = 0
    n = np.ones(N_CURE, int)
    n[[3, 11]] = 2
    return {"x": x, "Z": np.column_stack([z0, z1]), "c": c, "n": n}


def ah_data():
    """The regression fixture with its covariates turned to add hazard,
    for the additive hazards cases (#828): ``1 - z1`` for ``z1``, so both
    covariates are non-negative and shorten life. On ``reg_data`` a
    protective row's ``h0(t) + beta'Z`` is negative near 0, where the
    baselines' hazards start at 0, and every AH fit but the Exponential's
    and the Gumbel's ends on the boundary of its support (``H = 0`` at an
    early observation), with a warning; here each is an ordinary maximum
    inside it."""
    d = reg_data()
    d["Z"] = np.column_stack([d["Z"][:, 0], 1.0 - d["Z"][:, 1]])
    return d


def stress_data(columns=1):
    """Accelerated life data: life falls with stress (1, 2 or 3)."""
    d = reg_data()
    s = np.repeat([1.0, 2.0, 3.0], N_REG // 3)
    life = quantiles(N_REG, 1.0, 2.0)[scramble(N_REG)]
    d["x"] = np.round(30.0 * s**-1.2 * life, 3)
    stress = s[:, None]
    if columns == 2:
        stress = np.column_stack([s, np.tile([1.0, 2.0], N_REG // 2)])
    d["Z"] = stress
    return d


def grouped_reg_data():
    d = reg_data()
    d["groups"] = np.repeat(np.arange(6), N_REG // 6)
    return d


def entry_grouped_reg_data():
    """``grouped_reg_data`` with a delayed entry on every third row, and
    every fifth event known only to be before its time."""
    d = grouped_reg_data()
    row = np.arange(d["x"].size)
    d["tl"] = np.where(row % 3 == 1, np.round(0.3 * d["x"], 3), 0.0)
    d["c"] = np.where((d["c"] == 0) & (row % 5 == 0), -1, d["c"])
    return d


def interval_grouped_reg_data():
    """``grouped_reg_data`` with every other event known only to lie in an
    interval about its time, a fifth of it either way."""
    d = grouped_reg_data()
    x, row = d["x"], np.arange(d["x"].size)
    seen = (d["c"] == 0) & (row % 2 == 0)
    d["x"] = np.column_stack(
        [np.where(seen, 0.8 * x, x), np.where(seen, 1.2 * x, x)]
    )
    d["c"] = np.where(seen, 2, d["c"])
    return d


def stratified_reg_data():
    d = reg_data()
    d["strata"] = np.repeat([0, 1], N_REG // 2)
    return d


X_UNI = np.array([0.5, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 17.0, 25.0])
X_DISC = np.arange(0.0, 11.0)
X_REG = np.array([0.5, 2.0, 4.0, 6.0, 8.0, 11.0, 15.0, 22.0])
Z_REG = np.array(
    [
        [0.0, -0.8],
        [1.0, -0.5],
        [0.0, 0.0],
        [1.0, 0.3],
        [0.0, 0.9],
        [1.0, 1.0],
        [0.0, 0.4],
        [1.0, -0.2],
    ]
)
#: The query rows of ``ah_data``: ``Z_REG`` turned as its covariates are.
Z_AH = np.column_stack([Z_REG[:, 0], 1.0 - Z_REG[:, 1]])
X_STRESS = np.array([1.0, 3.0, 6.0, 10.0, 15.0, 22.0])
Z_STRESS = np.array([[1.0], [1.5], [2.0], [2.5], [3.0], [1.2]])
Z_STRESS2 = np.array(
    [[1.0, 1.0], [1.5, 2.0], [2.0, 1.0], [2.5, 2.0], [3.0, 1.0], [1.2, 2.0]]
)


def cr_data(with_Z=False):
    """24 rows, causes "a" and "b" and censored (``None``) rows."""
    size = 24
    x = np.round(quantiles(size, 10.0, 1.5), 3)
    e = np.array(["a", "b", "a", None] * (size // 4), dtype=object)
    e = e[scramble(size)]
    n = np.ones(size, int)
    n[[2, 5]] = 2
    d = {"x": x, "e": e, "n": n}
    if with_Z:
        d["Z"] = np.tile([0.0, 1.0, 1.0], size // 3)[scramble(size)][:, None]
    return d


def grouped_cr_data():
    """``cr_data``'s rows with a covariate, in six groups of four, whose
    lives are alike enough for a frailty variance above 0."""
    d = cr_data(True)
    d["groups"] = np.argsort(np.argsort(d["x"])) // 4
    d["groups"][::3] = np.arange(8) % 6
    return d


def entry_grouped_cr_data():
    """``grouped_cr_data`` with a delayed entry on every third row."""
    d = grouped_cr_data()
    late = np.arange(d["x"].size) % 3 == 1
    d["tl"] = np.where(late, np.round(0.3 * d["x"], 3), 0.0)
    return d


X_CR = np.array([0.5, 2.0, 4.0, 7.0, 10.0, 14.0, 20.0, 30.0])
Z_CR = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0], [0.5], [1.0]])


def recurrent_data(with_Z=False, with_e=False):
    """Three repairable items, each ending with a censoring row."""
    x = np.array(
        [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60, 5, 18, 30, 50, 60.0]
    )
    i = np.array([1] * 6 + [2] * 5 + [3] * 5)
    c = np.zeros(16, int)
    c[[5, 10, 15]] = 1
    d = {"x": x, "i": i, "c": c, "n": np.ones(16, int)}
    if with_Z:
        d["Z"] = np.array([0.0] * 6 + [1.0] * 5 + [0.5] * 5)[:, None]
    if with_e:
        d["e"] = np.array(
            ["a", "b", "a", "b", "a", None, "a", "b", "a", "b", None]
            + ["a", "b", "a", "a", None],
            dtype=object,
        )
    return d


def growth_data():
    """Three systems under test to t = 60 whose failures slow down after
    a steady start (9, 8 and 8 of them), each ending with a censoring
    row: data with reliability growth, for the software reliability
    growth models. The times are the quantiles of an inflection S-shaped
    curve, ``a = 9``, ``b = 0.1``, ``psi = 3``, at evenly spread counts,
    rounded to a decimal place."""
    events = (
        [2.1, 5.9, 9.3, 12.7, 16.1, 19.9, 24.3, 30.4, 42.3],
        [2.3, 6.3, 9.9, 13.5, 16.3, 20.3, 25.2, 32.3],
        [1.4, 5.4, 8.9, 12.4, 15.9, 19.8, 23.4, 29.2],
    )
    x, i, c = [], [], []
    for k, times in enumerate(events):
        x += [*times, 60.0]
        i += [k + 1] * (len(times) + 1)
        c += [0] * len(times) + [1]
    return {
        "x": np.array(x),
        "i": np.array(i),
        "c": np.array(c),
        "n": np.ones(len(x), int),
    }


def campaign_data():
    """One test campaign: twelve failure times of a program under test,
    and the end of testing at 110 with no failure since the last."""
    x = np.array([3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99, 110.0])
    c = np.zeros(13, int)
    c[-1] = 1
    return {"x": x, "c": c}


def scattered_campaign_data():
    """One test campaign: 24 failure times whose gaps lengthen and are
    more scattered than exponential times (a few long gaps early, short
    ones late), and the end of testing at 400."""
    gaps = [2, 1, 9, 3, 1, 4, 22, 2, 6, 3, 38, 5, 2, 11, 7, 61, 4, 9, 3, 15]
    gaps += [88, 6, 13, 40]
    x = np.append(np.cumsum(gaps), 400.0).astype(float)
    c = np.zeros(x.size, int)
    c[-1] = 1
    return {"x": x, "c": c}


def frailty_recurrent_data(
    with_Z=False, counts=(1, 2, 2, 3, 4, 5, 7, 8, 10, 12)
):
    """Ten repairable items watched to 60, with 1 to 12 failures each
    (more spread than Poisson counts have, so a frailty is estimated):
    item k's j-th of n failures at ``60 ((j + 0.5 + 0.3 frac(0.618 k j))
    / (n + 0.6)) ** 0.8``, rounded to 3 places."""
    x, i, c, Z = [], [], [], []
    for k, n in enumerate(counts):
        j = np.arange(n)
        shift = 0.3 * ((0.6180339887498949 * (k + 1) * (j + 1)) % 1.0)
        times = np.round(60.0 * ((j + 0.5 + shift) / (n + 0.6)) ** 0.8, 3)
        x += [*np.sort(times), 60.0]
        i += [k + 1] * (n + 1)
        c += [0] * n + [1]
        Z += [[0.0, 1.0, 0.5][k % 3]] * (n + 1)
    d = {
        "x": np.array(x),
        "i": np.array(i),
        "c": np.array(c),
        "n": np.ones(len(x), int),
    }
    if with_Z:
        d["Z"] = np.array(Z)[:, None]
    return d


def frailty_recurrent_marked_data():
    """``frailty_recurrent_data`` with its covariate and two event types:
    every third event of the fleet is of type ``b``."""
    d = frailty_recurrent_data(True)
    kinds = np.full(d["x"].size, None, dtype=object)
    events = np.flatnonzero(d["c"] == 0)
    kinds[events] = np.where(np.arange(events.size) % 3 == 1, "b", "a")
    return {**d, "e": kinds}


def nested_recurrent_data(with_Z=False):
    """As :func:`frailty_recurrent_data`, fifteen items on five sites: the
    sites differ, and so do the items of each, so both variances of a
    nested frailty are estimated."""
    counts = (1, 4, 0, 3, 9, 2, 12, 5, 21, 4, 1, 7, 26, 9, 15)
    d = frailty_recurrent_data(with_Z, counts)
    d["cluster"] = (d["i"] - 1) // 3
    return d


X_REC = np.array([1.0, 5.0, 12.0, 25.0, 40.0, 55.0])
Z_REC = np.array([[0.0], [1.0], [0.5], [0.0], [1.0], [0.2]])


def path_data():
    """6 units, 10 readings each, degrading linearly towards 150."""
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 6)
    i = np.repeat(np.arange(6), 10)
    slopes = np.repeat([0.31, 0.28, 0.44, 0.37, 0.33, 0.40], 10)
    start = np.repeat([8.0, 12.0, 10.0, 9.0, 13.0, 11.0], 10)
    y = start + slopes * x + 1.5 * np.sin(np.arange(60) * 1.7)
    return {"x": x, "y": y, "i": i}


def process_data():
    """5 units, 11 readings each, of a process with positive increments."""
    t = np.tile(np.arange(0.0, 110.0, 10.0), 5)
    i = np.repeat(np.arange(5), 11)
    steps = 5.0 + 3.0 * np.sin(np.arange(50.0)).reshape(5, 10)
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    return {"x": t, "y": y, "i": i}


def destructive_data():
    x = np.repeat([10.0, 20.0, 30.0, 40.0], 5)
    y = np.exp(4.0 - 0.02 * x + 0.1 * np.sin(np.arange(20.0)))
    return {"x": x, "y": y}


def joint_data():
    """40 items of a joint model (#891): a straight-line marker read every
    60 days with a level and rate of each item's own, a 0/1 covariate,
    and a Weibull PH lifetime in the line's current value, censored at
    730; some counted twice. Each item's line and lifetime come from
    quantiles in scrambled orders, its readings' noise from a sine."""
    from scipy.special import ndtri

    size = 40
    u = (scramble(size) + 0.5) / size
    # an order unrelated to u's (a reversed scramble is affine in it)
    v = np.argsort(np.argsort(np.sin(2.7 * np.arange(size) + 1.0))) + 0.5
    v = v / size
    level = 3.0 + 0.6 * ndtri(u)
    rate = (1.0 + 0.5 * ndtri(v)) / 365
    z = (np.arange(size) % 2).astype(float)
    # the lifetime: H(T) = E on a fine grid of ages
    order = np.argsort(np.argsort(np.sin(1.9 * np.arange(size) + 0.3)))
    E = -np.log1p(-(order + 0.5) / size)
    t = np.linspace(0.0, 4000.0, 8001)
    x, c, markers = [], [], []
    for k in range(size):
        h = (
            (2 / 800)
            * (t / 800)
            * np.exp(0.9 * (level[k] + rate[k] * t - 4.0) + 0.4 * z[k])
        )
        H = np.r_[0.0, np.cumsum((h[1:] + h[:-1]) / 2 * np.diff(t))]
        life = float(np.interp(E[k], H, t))
        end = round(min(life, 730.0), 2)
        ages = np.arange(0.0, end, 60.0)
        y = level[k] + rate[k] * ages + 0.5 * np.sin(1.3 * k + 0.7 * ages)
        x.append(end)
        c.append(0 if life < 730.0 else 1)
        markers.append(dict(zip(ages.tolist(), np.round(y, 3).tolist())))
    n = np.ones(size, int)
    n[[3, 17, 30]] = 2
    return {
        "x": np.array(x),
        "c": np.array(c),
        "n": n,
        "Z": z[:, None],
        "markers": markers,
    }


def joint_markers_data():
    """:func:`joint_data`'s items read with a second marker: a
    temperature with a level of each item's own (from quantiles in an
    order tied to the vibration's level, so the two are correlated across
    the items) and a common rate, read every 90 days, its noise from a
    cosine; the lifetimes are :func:`joint_data`'s (the hazard follows
    the vibration only). Each row's readings are ``{marker: {age:
    value}}``."""
    from scipy.special import ndtri

    d = joint_data()
    size = len(d["x"])
    u = (scramble(size) + 0.5) / size
    w = np.argsort(np.argsort(u + 0.3 * np.sin(5.1 * np.arange(size)))) + 0.5
    level = 60.0 + 4.0 * ndtri(w / size)
    markers = []
    for k, (end, vibration) in enumerate(zip(d["x"], d["markers"])):
        ages = np.arange(0.0, end, 90.0)
        y = level[k] + 0.01 * ages + 1.5 * np.cos(0.9 * k + 0.4 * ages)
        markers.append(
            {
                "vibration": dict(vibration),
                "temperature": dict(
                    zip(ages.tolist(), np.round(y, 3).tolist())
                ),
            }
        )
    return dict(d, markers=markers)


def _with_temperature(d):
    """``d``'s items read with :func:`joint_markers_data`'s second marker
    as well (a temperature with a level of each item's own, read every
    90 days); each row's readings ``{marker: {age: value}}``."""
    from scipy.special import ndtri

    size = len(d["x"])
    u = (scramble(size) + 0.5) / size
    w = np.argsort(np.argsort(u + 0.3 * np.sin(5.1 * np.arange(size)))) + 0.5
    level = 60.0 + 4.0 * ndtri(w / size)
    markers = []
    for k, (end, vibration) in enumerate(zip(d["x"], d["markers"])):
        ages = np.arange(0.0, end, 90.0)
        y = level[k] + 0.01 * ages + 1.5 * np.cos(0.9 * k + 0.4 * ages)
        markers.append(
            {
                "vibration": dict(vibration),
                "temperature": dict(
                    zip(ages.tolist(), np.round(y, 3).tolist())
                ),
            }
        )
    return dict(d, markers=markers)


def joint_marker_causes_data():
    """:func:`joint_causes_data`'s items (two failure modes, ``e``) read
    with the temperature of :func:`joint_markers_data` as well."""
    return _with_temperature(joint_causes_data())


def joint_causes_data():
    """80 items of a joint model with two failure modes: the marker and
    covariate of :func:`joint_data`'s items, each failing by the first of
    a wear failure whose Weibull PH hazard follows the line's current
    value and a random failure that does not (a Weibull of shape 1.2,
    its quantiles in an order of their own), censored at 730; ``e`` is
    the mode of each failure, ``"a"`` the wear and ``"b"`` the random
    one as every fixture's causes are named (None for an item still
    running)."""
    from scipy.special import ndtri

    size = 80
    u = (scramble(size) + 0.5) / size
    v = np.argsort(np.argsort(np.sin(2.7 * np.arange(size) + 1.0))) + 0.5
    v = v / size
    level = 3.0 + 0.6 * ndtri(u)
    rate = (1.0 + 0.5 * ndtri(v)) / 365
    z = (np.arange(size) % 2).astype(float)
    order = np.argsort(np.argsort(np.sin(1.9 * np.arange(size) + 0.3)))
    E = -np.log1p(-(order + 0.5) / size)
    other = np.argsort(np.argsort(np.sin(3.1 * np.arange(size) + 2.0)))
    E2 = -np.log1p(-(other + 0.5) / size)
    t = np.linspace(0.0, 4000.0, 8001)
    x, c, e, markers = [], [], [], []
    for k in range(size):
        h = (
            (2 / 900)
            * (t / 900)
            * np.exp(0.9 * (level[k] + rate[k] * t - 4.0) + 0.4 * z[k])
        )
        H = np.r_[0.0, np.cumsum((h[1:] + h[:-1]) / 2 * np.diff(t))]
        wear = float(np.interp(E[k], H, t))
        random = 1100.0 * (E2[k] * np.exp(0.3 * z[k])) ** (1 / 1.2)
        life = min(wear, random)
        end = round(min(life, 730.0), 2)
        ages = np.arange(0.0, end, 60.0)
        y = level[k] + rate[k] * ages + 0.5 * np.sin(1.3 * k + 0.7 * ages)
        x.append(end)
        c.append(0 if life < 730.0 else 1)
        e.append(None if life >= 730.0 else ("a" if wear < random else "b"))
        markers.append(dict(zip(ages.tolist(), np.round(y, 3).tolist())))
    n = np.ones(size, int)
    n[[3, 17, 30]] = 2
    return {
        "x": np.array(x),
        "c": np.array(c),
        "n": n,
        "Z": z[:, None],
        "markers": markers,
        "e": np.array(e, dtype=object),
    }


#: The joint model's query: an item read four times, still running at
#: 400 (``JOINT_ITEM``), at ages before and after that.
X_JOINT = np.array([100.0, 300.0, 450.0, 600.0, 900.0, 1200.0])
JOINT_ITEM = {
    "markers": {0.0: 3.1, 120.0: 3.4, 240.0: 3.6, 360.0: 3.9},
    "given": 400.0,
}


JOINT_MARKERS_ITEM = {
    "markers": {
        "vibration": {0.0: 3.1, 120.0: 3.4, 240.0: 3.6, 360.0: 3.9},
        "temperature": {0.0: 61.0, 180.0: 63.0, 360.0: 64.5},
    },
    "given": 400.0,
}


X_PATH = np.array([150.0, 250.0, 320.0, 400.0, 480.0, 600.0])
X_PROC = np.array([50.0, 120.0, 160.0, 200.0, 260.0, 350.0])
X_DESTR = np.array([5.0, 20.0, 40.0, 60.0, 80.0, 120.0])


def copula_data():
    u = (np.arange(1, 21) - 0.3) / 20.4
    swap = np.arange(20) ^ 1  # neighbours swapped: positively dependent
    x1 = 10.0 * (-np.log1p(-u)) ** 0.5
    x2 = 5.0 * (-np.log1p(-u[swap])) ** (1 / 1.4)
    n = np.ones(20, int)
    n[[3, 8]] = 2
    return {"x": np.round(np.column_stack([x1, x2]), 3), "n": n}


def copula_covariate_data():
    """``copula_data`` with two covariates of the units: a load and a
    group (``Z_COP``: one row of them for each series)."""
    return {
        **copula_data(),
        "load": np.tile([0.0, 1.5, -1.0, 0.5, 1.0], 4),
        "group": np.repeat([0.0, 1.0, 0.0, 1.0], 5),
    }


Z_COP = [[0.5], [1.0]]

X_COP = np.array(
    [[2.0, 1.0], [5.0, 2.0], [8.0, 3.0], [10.0, 5.0], [14.0, 7.0], [3.0, 6.0]]
)


def copula3_data():
    """Three positively dependent series (the two of ``copula_data`` and
    a third whose order is theirs with next-but-one neighbours
    swapped)."""
    u = (np.arange(1, 21) - 0.3) / 20.4
    swap = np.arange(20) ^ 1
    swap2 = np.arange(20) ^ 2
    x1 = 10.0 * (-np.log1p(-u)) ** 0.5
    x2 = 5.0 * (-np.log1p(-u[swap])) ** (1 / 1.4)
    x3 = 20.0 * (-np.log1p(-u[swap2])) ** (1 / 2.5)
    n = np.ones(20, int)
    n[[3, 8]] = 2
    return {"x": np.round(np.column_stack([x1, x2, x3]), 3), "n": n}


def copula3_censored_data():
    """``copula3_data`` with the second series (the middle of the vine
    case's order, so not one of its ends) right censored in its longest
    five rows, at four fifths of each life."""
    d = copula3_data()
    x = d["x"].copy()
    c = np.zeros(x.shape, int)
    rows = np.argsort(x[:, 1])[-5:]
    c[rows, 1] = 1
    x[rows, 1] = np.round(0.8 * x[rows, 1], 3)
    return {"x": x, "c": c, "n": d["n"]}


X_COP3 = np.array(
    [
        [2.0, 1.0, 8.0],
        [5.0, 2.0, 12.0],
        [8.0, 3.0, 15.0],
        [10.0, 5.0, 18.0],
        [14.0, 7.0, 25.0],
        [3.0, 6.0, 10.0],
    ]
)


# Multi-state: an illness-death model with recovery, as spells
_MS_UNITS = [
    # (spells as (tl, x, state, entered), count, covariate)
    ([(0, 2, "healthy", "ill"), (2, 5, "ill", "healthy"),
      (5, 9, "healthy", "dead")], 1, 0.0),
    ([(0, 3, "healthy", "dead")], 1, 1.0),
    ([(0, 1.5, "healthy", "ill"), (1.5, 4, "ill", "dead")], 1, 1.0),
    ([(0.5, 6, "healthy", None)], 1, 0.0),
    ([(0, 4.5, "healthy", "ill"), (4.5, 10, "ill", None)], 1, 1.0),
    ([(1, 3.5, "ill", "healthy"), (3.5, 8, "healthy", "ill"),
      (8, 12, "ill", "dead")], 1, 0.25),
    ([(0, 7, "healthy", "dead")], 2, 0.0),
    ([(2, 11, "healthy", None)], 1, 1.0),
    ([(0, 2.5, "healthy", "ill"), (2.5, 6.5, "ill", "dead")], 1, 0.5),
    ([(0, 5.5, "healthy", "ill"), (5.5, 7.5, "ill", "healthy"),
      (7.5, 12, "healthy", None)], 1, 1.0),
]  # fmt: skip


def ms_data(with_Z=False):
    """Ten units' spells in an illness-death model with recovery, some
    entering late (one in "ill"), one row counted twice."""
    rows = [
        (tl, x, st, e, n, z)
        for spells, n, z in _MS_UNITS
        for tl, x, st, e in spells
    ]
    d = {
        "x": np.array([r[1] for r in rows], dtype=float),
        "e": np.array([r[3] for r in rows], dtype=object),
        "state": np.array([r[2] for r in rows], dtype=object),
        "tl": np.array([r[0] for r in rows], dtype=float),
        "n": np.array([r[4] for r in rows], dtype=int),
        "transitions": [
            ("healthy", "ill"),
            ("healthy", "dead"),
            ("ill", "healthy"),
            ("ill", "dead"),
        ],
    }
    if with_Z:
        d["Z"] = np.array([[r[5]] for r in rows], dtype=float)
    return d


def ms_count_data(twice=False):
    """``ms_data`` with its covariate and its times counted in whole units,
    rounded up; ``twice``, the ten units and ten more, a count later in
    every move and with the covariate turned round (``1 - z``): enough for
    a baseline parameter for every count."""
    d = ms_data(True)
    d.update(x=np.ceil(d["x"]), tl=np.ceil(d["tl"]))
    if twice:
        x, tl = d["x"], d["tl"]
        for name, more in (
            ("x", x + 1),
            ("tl", np.where(tl > 0, tl + 1, 0.0)),
            ("Z", 1.0 - d["Z"]),
        ):
            d[name] = np.concatenate([d[name], more])
        for name in ("e", "state", "n"):
            d[name] = np.concatenate([d[name], d[name]])
    return d


# The rows of ``ms_data`` whose move is interval censored in
# ``ms_interval_data``, each known only to lie in (x - 1, x].
_MS_INTERVAL_ROWS = (0, 7, 9, 12, 15)


def ms_interval_data(with_Z=False):
    """``ms_data`` with five moves known only to lie in a window of one
    time unit before their recorded time (``x`` as two columns
    ``[xl, xr]``); without unit ids, each spell's ``tl`` is taken as
    known."""
    d = ms_data(with_Z)
    x = np.column_stack([d["x"], d["x"]])
    rows = list(_MS_INTERVAL_ROWS)
    assert all(d["e"][k] is not None for k in rows)
    x[rows, 0] -= 1.0
    assert np.all(x[:, 0] >= d["tl"])
    d["x"] = x
    return d


def ms_truncated_data():
    """``ms_data`` with its units (``i``) and right truncation: units 0
    and 5, which died, came from a register of deaths closing at 15, so
    were seen only because they were dead by then (``tr``, the state
    ``reached`` the absorbing "dead"); the others not truncated (``tr =
    inf``). (With every unit that died truncated, the deaths carry little
    information on the level of their hazards, only through their
    timing, and the units seen alive push those hazards to 0, where the
    truncated likelihood keeps a finite limit: the fit then warns that it
    has no finite maximum, tested in test_parametric_truncation.py.)"""
    d = ms_data()
    i, tr = [], []
    for u, (spells, _, _) in enumerate(_MS_UNITS):
        assert u not in (0, 5) or spells[-1][3] == "dead"
        i += [u] * len(spells)
        tr += [15.0 if u in (0, 5) else np.inf] * len(spells)
    d["i"] = np.array(i)
    d["tr"] = np.array(tr, dtype=float)
    return d


X_MS = np.array([0.5, 1.75, 3.0, 4.25, 6.0, 7.25, 8.5, 11.5])
# The Cox model's predictions: from 7.5 on, the one unit left at risk in
# "ill" makes the predicted hazards of leaving it add up to more than 1
# for the other covariate rows (a property of the fit to so few, which the
# model warns of).
X_MSR = np.array([0.5, 1.75, 3.0, 4.25, 5.0, 6.0, 6.75, 7.25])
Z_MS = np.array([[0.0], [1.0], [0.5], [0.0], [1.0], [0.0], [1.0], [0.5]])


def joint_frailty_data():
    """60 units of a joint frailty model: a gamma frailty (variance 0.5)
    from quantiles in a scrambled order acts on Weibull recurrent events
    (scale 10, shape 1.2, on the age) and, as ``u ** 1``, on a Weibull
    terminal event (scale 20, shape 1.5), each followed to 15; the
    terminal ages' and the event steps' exponential draws from fixed
    sequences of fractional parts. Covariate ``z`` 0 or 1 (effects 0.5
    and 0.3)."""
    from scipy.stats import gamma

    size = 60
    u = gamma.ppf((scramble(size) + 0.5) / size, 2.0, scale=0.5)
    p_end = ((np.arange(size) * 29 + 7) * 0.4142135623730951) % 1.0
    z = (np.arange(size) % 2).astype(float)
    x, i, c, term, Z = [], [], [], [], []
    for k in range(size):
        death = 20.0 * (-np.log(p_end[k]) / (u[k] * np.exp(0.3 * z[k]))) ** (
            1 / 1.5
        )
        stop = round(min(death, 15.0), 3)
        rate = u[k] * np.exp(0.5 * z[k])
        cum, j = 0.0, 0
        while True:
            q = ((k * 37 + j * 11 + 1) * 0.6180339887498949) % 1.0
            cum += -np.log(q) / rate
            t = round(10.0 * cum ** (1 / 1.2), 3)
            if t >= stop:
                break
            x.append(t), i.append(k), c.append(0), term.append(0)
            Z.append(z[k])
            j += 1
        x.append(stop), i.append(k), c.append(1)
        term.append(int(death <= 15.0)), Z.append(z[k])
    return {
        "x": np.array(x),
        "Z": np.array(Z)[:, None],
        "i": np.array(i),
        "c": np.array(c),
        "terminal": np.array(term),
    }


def terminal_mcf_data():
    """The joint frailty fixture's units without their covariate."""
    d = joint_frailty_data()
    return {k: v for k, v in d.items() if k != "Z"}


X_JF = np.array([1.0, 3.0, 6.0, 9.0, 12.0, 14.0])
Z_JF = np.array([[0.0], [1.0], [0.5], [0.0], [1.0], [0.2]])
# Panel data: fourteen units of an illness-death model with recovery seen
# at visits: (unit, time, state seen, covariate). "dead" is entered at an
# exact time; "alive" is a last visit that saw only that the unit was
# alive (healthy or ill).
_PANEL_ROWS = [
    (1, 0.0, "healthy", 0.0),
    (1, 1.0, "healthy", 0.0),
    (1, 2.0, "ill", 0.0),
    (1, 3.5, "dead", 0.0),
    (2, 0.0, "healthy", 1.0),
    (2, 1.5, "ill", 1.0),
    (2, 2.5, "healthy", 1.0),
    (2, 4.0, "ill", 1.0),
    (3, 0.0, "healthy", 0.5),
    (3, 1.0, "healthy", 0.5),
    (3, 2.0, "healthy", 0.5),
    (3, 3.0, "alive", 0.5),
    (4, 0.0, "ill", 0.0),
    (4, 1.0, "ill", 0.0),
    (4, 2.0, "ill", 0.0),
    (4, 2.2, "dead", 0.0),
    (5, 0.0, "healthy", 1.0),
    (5, 2.0, "ill", 1.0),
    (5, 3.0, "ill", 1.0),
    (5, 5.0, "healthy", 1.0),
    (6, 0.0, "healthy", 0.0),
    (6, 1.2, "healthy", 0.0),
    (6, 3.9, "healthy", 0.0),
    (6, 4.1, "dead", 0.0),
    (7, 0.0, "healthy", 0.5),
    (7, 1.0, "ill", 0.5),
    (7, 2.0, "ill", 0.5),
    (7, 3.0, "healthy", 0.5),
    (7, 4.5, "healthy", 0.5),
    (8, 0.0, "ill", 1.0),
    (8, 1.5, "healthy", 1.0),
    (8, 3.0, "alive", 1.0),
    (9, 0.0, "healthy", 0.0),
    (9, 2.5, "healthy", 0.0),
    (9, 3.0, "dead", 0.0),
    (10, 0.0, "healthy", 1.0),
    (10, 1.0, "ill", 1.0),
    (10, 1.8, "dead", 1.0),
    (11, 0.0, "healthy", 0.5),
    (11, 2.0, "healthy", 0.5),
    (11, 4.0, "healthy", 0.5),
    (11, 4.3, "dead", 0.5),
    (12, 0.0, "ill", 0.0),
    (12, 1.0, "healthy", 0.0),
    (12, 2.0, "ill", 0.0),
    (12, 3.0, "ill", 0.0),
    (13, 0.0, "ill", 1.0),
    (13, 0.8, "ill", 1.0),
    (13, 1.0, "dead", 1.0),
    (14, 0.0, "healthy", 0.5),
    (14, 1.0, "ill", 0.5),
    (14, 1.2, "dead", 0.5),
]


def panel_data(with_Z=False):
    """Visits of fourteen units in an illness-death model with recovery,
    with exactly timed deaths and two last visits that saw only
    "alive"."""
    d = {
        "x": np.array([r[1] for r in _PANEL_ROWS], dtype=float),
        "s": np.array([r[2] for r in _PANEL_ROWS], dtype=object),
        "i": np.array([r[0] for r in _PANEL_ROWS], dtype=int),
        "transitions": [
            ("healthy", "ill"),
            ("healthy", "dead"),
            ("ill", "healthy"),
            ("ill", "dead"),
        ],
        "censored": {"alive": ("healthy", "ill")},
        "exact_entry": "dead",
    }
    if with_Z:
        d["Z"] = np.array([[r[3]] for r in _PANEL_ROWS], dtype=float)
    return d


X_PANEL = np.array([0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0])


# Panel data whose visits can record the wrong state: 120 units of the
# same illness-death model with recovery, each a (visit times, states
# recorded) pair, H healthy, I ill, D dead (at its exact time) and A a
# last visit that knew only that the unit was alive. Simulated once
# (healthy -> ill 0.3, healthy -> dead 0.05, ill -> healthy 0.2, ill ->
# dead 0.25, every intensity times exp(0.6 z); a healthy unit recorded
# as ill with probability 0.15 and an ill one as healthy with 0.2; 35%
# ill at the first visit) and kept as literals. The covariate of unit k
# is 0, 1 or 0.5 in turn. Fourteen units are too few for a hidden
# Markov model: the fit runs to an edge.
_PANEL_MISCLASSIFIED = (
    ("0 0.5 1.8 1.9", "IIHD"),
    ("0 1.5 2.2", "III"),
    ("0 0.7 1.6", "HHI"),
    ("0 0.8 1.5 2.8 3.7 5.1 6", "HHIHHIA"),
    ("0 0.8 1.3", "IID"),
    ("0 0.7 2.1 3.2 3.6", "HIIID"),
    ("0 0.9 2 3.3 3.8", "IIIID"),
    ("0 0.5 1.8 3.1 3.7 4.6 5.9 6.5 6.6", "HHHHHHHHI"),
    ("0 0.9 1.6", "HHD"),
    ("0 0.6 1.5", "III"),
    ("0 1.3 2 2.1", "IIHD"),
    ("0 1.1", "ID"),
    ("0 0.5 1.6 2.3 3.5 4 4.8 5.1", "IIHHHHHH"),
    ("0 0.8 2.2 2.3", "IIID"),
    ("0 0.7", "ID"),
    ("0 1.4 2.3 3.1 3.6", "HHIHI"),
    ("0 1.1 1.9 2", "HIHD"),
    ("0 0.9 1.5", "HHD"),
    ("0 0.7 1.5 2.5 3.3", "IHHHH"),
    ("0 1.3", "II"),
    ("0 1.4 2.3 2.7", "HHID"),
    ("0 0.6 1.3", "HHH"),
    ("0 0.6 2.1 3.1", "IHHI"),
    ("0 1 1.7 2.8 3.4", "HHHHD"),
    ("0 1.4 2.1 2.7 3.3 4.8 5.1", "HIHHHIA"),
    ("0 1.3 2.6 2.9", "HIID"),
    ("0 0.8 2.3 2.5", "IHID"),
    ("0 1.5 2.4 3", "IIID"),
    ("0 1 1.9 3.1 3.8", "HHHHI"),
    ("0 0.7 1.4 1.9", "HHHD"),
    ("0 1.3 2.5 3.6 3.8", "IIIID"),
    ("0 1.2", "HD"),
    ("0 0.9 1", "IID"),
    ("0 0.9 1.6 3 3.5", "HIHHD"),
    ("0 1 1.8 1.9", "HHHD"),
    ("0 0.7 1.9 2.8 3.9 4.7 5.6 5.9", "IIIHHHHH"),
    ("0 1.4 2.6 3.7 5 6.1", "IHIIHI"),
    ("0 0.5 0.6", "HHD"),
    ("0 1.4 2.6 3.1 3.2", "HIIHD"),
    ("0 1.4 2.9 4 4.3", "HHIHH"),
    ("0 1.3 1.8", "IID"),
    ("0 1.2 1.9 2.7 4.1 4.9 6.1 6.6", "IHIHIHHH"),
    ("0 0.8 2.1 2.3", "HHHD"),
    ("0 0.4", "ID"),
    ("0 0.7 2 3.4 3.7", "HHHHI"),
    ("0 0.6", "ID"),
    ("0 1 1.9 3.3", "HHHH"),
    ("0 0.8 1.9 3.1 3.3", "HHHII"),
    ("0 1.2 2.1 2.9 3.7", "HHHHI"),
    ("0 0.9 1.6 2.4 3.4", "HHHID"),
    ("0 0.6 1.6 2.5 3.5 3.6", "HHIIII"),
    ("0 0.8 2 2.8 3.4 4.4 4.6", "IHIIHII"),
    ("0 0.5 2 2.1", "IHHD"),
    ("0 0.9 2.2 2.6", "IIID"),
    ("0 0.9 1.8 2.5 3 4.3 5.3 6.5 6.7", "HHHHHHIID"),
    ("0 1.3 2.1 3.2 3.7", "HHHHH"),
    ("0 0.7 1.5 2.2 3.6 4.4 5.5 5.8", "IHHHHHHH"),
    ("0 1.4 2.4 3.1", "HIII"),
    ("0 0.7", "HD"),
    ("0 1.2", "HD"),
    ("0 1 1.5", "IID"),
    ("0 1.4 2.2 3 4.4 4.6", "HHIHHI"),
    ("0 0.6 1.3 2.2 3.5 4.3", "HHHHHD"),
    ("0 0.6 1.3 1.8 2.9 3.7 3.8", "HHHIIHH"),
    ("0 0.8 1.9 3.4 3.9 5.2 6.3 6.4", "HHHHHIII"),
    ("0 0.7 0.8", "IHD"),
    ("0 0.6 1.2 1.9 2.6 3.2 3.5", "IIIIIIA"),
    ("0 0.9 1.9 3.3 4.4 5 5.7 6.6", "HIIHHIHI"),
    ("0 0.6 1.7 2.8 3.7 4.1", "HHIIID"),
    ("0 1.3 2 3.1 4", "IIIHH"),
    ("0 0.5 2 2.2", "HHID"),
    ("0 0.5 0.8", "IID"),
    ("0 1.2 2.6 3.2 4.3 5.7 6.6", "HHIHIHI"),
    ("0 0.5 1.2 2.1 2.7", "IHHID"),
    ("0 1.1 1.7 2.6 3.2", "HIHHD"),
    ("0 1.3 2.3 3", "IIID"),
    ("0 0.8 1.4 2.3", "HIID"),
    ("0 0.2", "ID"),
    ("0 1", "ID"),
    ("0 1.5", "HH"),
    ("0 0.3", "HD"),
    ("0 1.1 2.3 3.4", "HHHD"),
    ("0 0.6 1.7 2.2 3.5", "IIIID"),
    ("0 0.5 1.8 2.5 3.3", "IIIII"),
    ("0 1.3 2.2 3.3 4.7 5.6 5.9", "HIIHIHH"),
    ("0 0.6", "ID"),
    ("0 0.5", "ID"),
    ("0 1.4 1.9 3.2 4 5.2", "HIIIID"),
    ("0 1.1 1.6 2.6 3.3 4.2 4.3", "IHHIHID"),
    ("0 0.9 2.2 2.8 3.1", "HIHHD"),
    ("0 1.5 2.6 3.5", "IHHH"),
    ("0 0.7 1.9 3.1 4 4.5", "HHHHII"),
    ("0 1", "ID"),
    ("0 0.9 1.8 3.1 4.2", "IIHIH"),
    ("0 0.3", "ID"),
    ("0 1.4 2.1 3.5 4.9 5", "HHHHHH"),
    ("0 1 1.5 2.7 3.4 4.7 5.7 6.7", "HHIHHHHH"),
    ("0 1.2 2 2.9 3.8", "HHIHI"),
    ("0 0.6 1.3 2.1 2.9 3.3", "IHIIID"),
    ("0 1.1 2.6 3.2 3.6", "HIHID"),
    ("0 0.6 1.3 1.9 2.6 3.3 3.5", "HHHHHID"),
    ("0 0.8 1.3 2.7 3.5 4.2", "HIHHID"),
    ("0 0.9 1.8 3.3 4.1", "IIIHH"),
    ("0 1.4 2.5 2.6", "IIHD"),
    ("0 0.9 1.7 2.6 3.5 4.3 5.1", "HHIIIHH"),
    ("0 0.7 1.9 2.6 3.3", "IIHID"),
    ("0 1 2.2 3 4.2 5.4 6.4", "HIHIIII"),
    ("0 0.5 1.5 2.2 2.7 4", "HHHHII"),
    ("0 1.3 2.5 3.7", "HIIA"),
    ("0 0.7 1.9 2.6 3.9 4.6 4.7", "HHIIHID"),
    ("0 0.6 1.3 2.3 3.2 3.7", "HIIIHD"),
    ("0 1.2 2.3 3 4.5 4.7", "HHIHII"),
    ("0 1.2 2.1 3.4 4.7 5.5 6.8", "IHHIIIH"),
    ("0 0.3", "ID"),
    ("0 0.6 2 3.4 4 4.8", "IHHHHH"),
    ("0 0.8 1.9 3.4 3.7", "IHHHA"),
    ("0 0.7 1.5 2.9 3.9", "IIHHD"),
    ("0 1.1 2 2.6", "HIID"),
    ("0 0.9 2.1 3.1", "IHHH"),
    ("0 0.9 1.5", "HHD"),
)
_PANEL_CODES = {"H": "healthy", "I": "ill", "D": "dead", "A": "alive"}


def panel_misclassified_data(with_Z=False, on_probabilities=False):
    """Visits of 120 units in an illness-death model with recovery whose
    living states can be misread, with exactly timed deaths and last
    visits that saw only "alive". "ill recorded as healthy" is held at
    0.2 and "healthy recorded as ill" estimated, with the first states'
    probabilities. With ``on_probabilities`` the covariate acts on
    both."""
    x, s, i, z = [], [], [], []
    for unit, (times, seen) in enumerate(_PANEL_MISCLASSIFIED):
        for t, code in zip(times.split(), seen):
            x.append(float(t)), s.append(_PANEL_CODES[code])
            i.append(unit), z.append((0.0, 1.0, 0.5)[unit % 3])
    d = {
        "x": np.array(x),
        "s": np.array(s, dtype=object),
        "i": np.array(i),
        "transitions": [
            ("healthy", "ill"),
            ("healthy", "dead"),
            ("ill", "healthy"),
            ("ill", "dead"),
        ],
        "censored": {"alive": ("healthy", "ill")},
        "exact_entry": "dead",
        "misclassification": {
            ("healthy", "ill"): None,
            ("ill", "healthy"): 0.2,
        },
        "initial_probabilities": "estimate",
    }
    if with_Z:
        d["Z"] = np.array(z)[:, None]
    if on_probabilities:
        d["misclassification_covariates"] = {("healthy", "ill"): 0}
        d["initial_covariates"] = 0
    return d


def panel_count_data(with_Z=False):
    """Four units, each inspected at its own times, with the number of
    events found since the previous inspection (some 0)."""
    x = np.array([5.0, 20, 35, 60, 10, 25, 60, 15, 40, 60, 8, 30, 50])
    n = np.array([1.0, 2, 0, 3, 1, 1, 2, 2, 1, 2, 0, 2, 1])
    i = np.array([1] * 4 + [2] * 3 + [3] * 3 + [4] * 3)
    d = {"x": x, "n": n, "i": i}
    if with_Z:
        d["Z"] = np.array([0.0] * 4 + [1.0] * 3 + [0.5] * 3 + [0.0] * 3)[
            :, None
        ]
    return d


def panel_causes_data(with_Z=False):
    """:func:`panel_count_data`'s counts as cause ``a``'s, and as many of a
    cause ``b`` at the same inspections."""
    d = panel_count_data(with_Z)
    b = np.array([0.0, 1, 1, 1, 0, 2, 1, 1, 0, 1, 1, 0, 1])
    out = {k: np.concatenate([d[k], d[k]]) for k in d if k != "n"}
    out["n"] = np.concatenate([d["n"], b])
    out["e"] = np.repeat(np.array(["a", "b"], dtype=object), b.size)
    return out


# ---------------------------------------------------------------------------
# Relative survival (a rate table of population hazards beside the data)
# ---------------------------------------------------------------------------
def relative_rate_table():
    """Population hazards by age band, calendar year and stratum (0, 1):
    small beside the fixtures' own hazards, as a population's are beside
    a disease's."""
    import surpyval as sp

    ages = np.array([0.0, 50.0, 60.0, 70.0, 80.0])
    base = np.array([0.002, 0.006, 0.015, 0.035, 0.08])
    rates = {
        0: np.column_stack([base, 0.8 * base]),
        1: np.column_stack([1.4 * base, 1.1 * base]),
    }
    return sp.RateTable(rates, ages, years=np.array([2000.0, 2010.0]))


def _relative_columns(size):
    """Each unit's age, calendar year and stratum at time 0."""
    return {
        "age": np.round(np.linspace(42.0, 78.0, size)[scramble(size)], 1),
        "year": np.round(np.linspace(1998.0, 2016.0, size), 2),
        "stratum": np.tile([0.0, 1.0], size // 2 + 1)[:size],
    }


def relative_data():
    """``uni_data``'s 12 rows, each unit with its age, year and stratum, and
    the rate table, for ``RelativeSurvival``."""
    d = uni_data()
    columns = _relative_columns(d["x"].size)
    return {**d, **columns, "rate_table": relative_rate_table()}


def relative_reg_data():
    """``reg_data``'s 30 rows with each unit's age, year and stratum, the
    rate table and a baseline excess hazard on two intervals (split at the
    events' median), for ``ExcessHazard``."""
    d = reg_data()
    columns = _relative_columns(d["x"].size)
    return {**d, **columns, "rate_table": relative_rate_table(), "breaks": 2}
