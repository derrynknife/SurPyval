"""The proof that a NegativeBinomial fit of counts seen through windows is the
maximum (``_negative_binomial_windows``): each of its steps against a
reference of its own, and the whole against a separate search."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _negative_binomial_windows as nbw
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

WINDOWS = {"late": (0.7, 0.0), "cut": (0.0, 0.7), "both": (0.6, 0.6)}


def sample(rng, windows, size, censored=True):
    """``(first, last, low, high, n)`` of ``y = k - 1`` and of its window for
    the rows of a sample, and the same as data."""
    late, cut = WINDOWS[windows]
    r, m = np.exp(rng.uniform(-2.0, 2.0)), np.exp(rng.uniform(0.0, 2.5))
    low = np.where(rng.random(size) < late, rng.integers(1, 6, size), 0)
    wide = rng.integers(3, 25, size)
    high = np.where(rng.random(size) < cut, low + wide, np.inf)
    # (drawn from the law in the window, by its quantiles)
    law = stats.nbinom(r, r / (r + m))
    top = law.cdf(np.where(np.isinf(high), 60, high))
    under = np.where(low > 0, law.cdf(low - 1), 0.0)
    y = law.ppf(under + rng.random(size) * (top - under))
    y = np.clip(y, low, np.where(np.isinf(high), 60, high))
    n = rng.integers(1, 4, size)
    kind = rng.random(size) if censored else np.ones(size)
    running = (kind < 0.2) & (y + 1 < high)
    early = (kind > 0.2) & (kind < 0.3)
    first = np.where(running, y + 1, np.where(early, low, y))
    last = np.where(running, high, y)
    c = np.where(running, 1, np.where(early, -1, 0))
    # a window low..high of y is (low, high + 1] of k
    data = sp.SurpyvalData(y + 1, c, n, t=np.column_stack([low, high + 1]))
    return (first, last, low, high, n), data


def by_scipy(rows, log_r, log_odds):
    """The log-likelihood from scipy's distribution."""
    first, last, low, high, n = rows
    law = stats.nbinom(np.exp(log_r), 1.0 / (1.0 + np.exp(log_odds)))

    def chance(a, b):
        b_ = np.where(np.isinf(b), 0, b)
        by_upper = law.sf(a - 1) - np.where(np.isinf(b), 0.0, law.sf(b_))
        return np.where(a == b, law.pmf(a), by_upper)

    with np.errstate(all="ignore"):
        value = float(
            n @ (np.log(chance(first, last)) - np.log(chance(low, high)))
        )
    return value if np.isfinite(value) else -np.inf


def highest(rows):
    """The highest log-likelihood that a grid and a search from its three
    best points find."""
    grid = [
        (by_scipy(rows, a, m - a), a, m - a)
        for a in np.linspace(-6, 6, 13)
        for m in np.linspace(-1.5, 5, 12)
    ]
    found = -np.inf
    for value, a, o in sorted(grid, reverse=True)[:3]:
        res = minimize(
            lambda v: -max(by_scipy(rows, *v), -1e10),
            [a, o],
            method="Nelder-Mead",
            options=dict(xatol=1e-8, fatol=1e-11, maxiter=600),
        )
        found = max(found, value, -res.fun)
    return found


def quiet_fit(data, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return sp.NegativeBinomial.fit(data, **options)
        except NoFiniteMaximumError:
            return None


@pytest.mark.parametrize("windows", WINDOWS)
def test_a_proven_fit_is_the_best_a_search_finds(windows):
    rng = np.random.default_rng([20281, list(WINDOWS).index(windows)])
    proven = 0
    for size in (4, 5, 6, 8, 12, 25, 60):
        rows, data = sample(rng, windows, size)
        model = quiet_fit(data)
        if model is None:
            continue
        check = model.maximum_check()
        # not proven only where the search ran to an edge
        assert model.maximum in ("not proven", "no finite maximum")
        assert (check.status == "proven") == (model.maximum == "not proven")
        if check.status != "proven":
            continue
        proven += 1
        assert check.maximum_exists is True
        assert check.gap <= PROVEN_WITHIN
        r, p = model.params
        at = by_scipy(rows, np.log(r), np.log1p(-p) - np.log(p))
        assert -model.neg_ll() == pytest.approx(at, abs=1e-7)
        assert highest(rows) <= at + PROVEN_WITHIN
    assert proven >= 1


def _exact(rows, a, q):
    """The log-likelihood at 40 digits."""
    a, q = mp.mpf(float(a)), mp.mpf(float(q))
    total = mp.mpf(0)
    for first, last, low, high, n in zip(*rows):
        e = int(low)

        def mass(s, b):
            weight = mp.mpf(1)
            for j in range(e, int(s)):
                weight *= (a + q * j) / (j + 1)
            out = mp.mpf(0)
            y = int(s)
            while y <= b:
                out += weight
                weight *= (a + q * y) / (y + 1)
                y += 1
                if weight < out * mp.mpf(10) ** -30 and y > 2 * a + 60:
                    break
            return out

        total += int(n) * mp.log(mass(first, last) / mass(low, high))
    return total


def test_the_log_likelihood_is_within_the_rounding_allowed_for():
    rng = np.random.default_rng(20282)
    with mp.workdps(40):
        for i in range(24):
            rows, _ = sample(rng, list(WINDOWS)[i % 3], 6)
            a, q = np.exp(rng.uniform(-30, 4)), np.exp(rng.uniform(-30, -0.1))
            u, v = np.log([a]), np.log([q])
            value, off = nbw._Rows(*rows).at(u, v)
            exact = _exact(rows, np.exp(u[0]), np.exp(v[0]))
            assert abs(mp.mpf(float(value[0])) - exact) <= off[0]
            assert off[0] < 1e-9


def test_no_law_in_a_cell_is_above_its_ceilings():
    rng = np.random.default_rng(20283)
    for i in range(30):
        rows, _ = sample(rng, list(WINDOWS)[i % 3], 8)
        of = nbw._Rows(*rows)
        k = 40
        u0, v1 = rng.uniform(-6, 4, k), -np.exp(rng.uniform(-6, 1.5, k))
        u1 = u0 + np.exp(rng.uniform(-5, 1, k))
        v0 = v1 * (1 + np.exp(rng.uniform(-5, 1, k)))
        # some on the edges
        u0[:8], v0[4:12], u1[12:14], v1[14:20] = -np.inf, -np.inf, np.inf, 0
        cells = np.column_stack([u0, u1, v0, v1])
        inside = np.isfinite(u1) & (of.all_far | (v1 < 0))
        ceilings = [(of.rough(cells), np.ones(k, dtype=bool))]
        fine = np.full(k, np.inf)
        fine[inside] = of.fine(cells[inside])[0]
        ceilings.append((fine, inside))
        some = np.isfinite(u1)
        if of.early:
            fine = np.full(k, np.inf)
            fine[some] = of.corner(cells[some])
            ceilings.append((fine, some))
        if of.ended is not None:
            fine = np.full(k, np.inf)
            fine[some] = of.ended.fine(cells[some])[0]
            ceilings.append((fine, some))
        for _ in range(12):
            s, t = rng.random((2, k))
            corner = rng.random((2, k)) < 0.3
            s, t = np.where(corner, np.round([s, t]), [s, t])
            low_u = np.where(np.isinf(u0), u1 - 30, u0)
            low_v = np.where(np.isinf(v0), v1 - 30, v0)
            high_u = np.where(np.isinf(u1), low_u + 5, u1)
            v = np.minimum(low_v + t * (v1 - low_v), -1e-9)
            value, off = of.at(low_u + s * (high_u - low_u), v)
            for top, some in ceilings:
                assert np.all(value[some] <= top[some] + off[some])


def test_the_edges_are_limits_of_the_family():
    """The best log-series law and the best Poisson, of the same windows, are
    what ``r`` near 0 and a large ``r`` come to."""
    rng = np.random.default_rng(20284)
    for i in range(12):
        rows, _ = sample(rng, "late", 10)
        first, last, low, high, n = rows
        found = {edge.kind: edge for edge in nbw.edges(nbw._Rows(*rows))}
        mu = found["poisson"].value
        with np.errstate(divide="ignore"):
            log_p = np.where(
                first == last,
                stats.poisson.logpmf(first, mu),
                np.log(
                    stats.poisson.sf(first - 1, mu)
                    - stats.poisson.sf(last, mu)
                ),
            )
        value = n @ (log_p - stats.poisson.logsf(low - 1, mu))
        assert found["poisson"].log_likelihood == pytest.approx(value)
        near = by_scipy(rows, np.log(mu) + 14, -14.0)
        assert near == pytest.approx(value, abs=1e-2)


#: Units that all entered after the first trial, of which most fail at once
#: and a few much later
_LOG_SERIES = dict(x=[2, 2, 9, 14, 2], tl=[1] * 5)


def test_late_entries_alone_can_run_to_a_log_series_law():
    with pytest.warns(UserWarning, match="log-series law"):
        model = sp.NegativeBinomial.fit(**_LOG_SERIES)
    assert model.maximum == "no finite maximum"
    # in proportion to q^y / y, from y = 1: the logarithmic distribution
    y = np.array(_LOG_SERIES["x"]) - 1
    q = np.linspace(0.5, 0.999, 2000)
    best = np.max(np.sum(stats.logser.logpmf(y[:, None], q), axis=0))
    assert -model.neg_ll() == pytest.approx(best, abs=1e-5)
    assert -model.neg_ll() <= best + 1e-5


def test_a_share_that_never_fails_goes_with_windows_that_end():
    """Units seen from the start for good, of which a share never fails, and
    others in windows that end: together a way out that neither the laws with
    ``r`` at 0 nor those with ``p`` at 0 are."""
    inf = np.inf
    data = sp.SurpyvalData(
        [1, 16, 1, 10, 12, 32, 5],
        [0, 1, -1, 0, 0, 1, 0],
        t=[[0, inf], [5, 22], [0, inf], [1, 23], [5, 14], [4, inf], [2, 21]],
    )
    with pytest.warns(UserWarning, match="never fails and the others fail"):
        model = sp.NegativeBinomial.fit(data)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is None
    # (the units from the start all fail at once, and the others have chances
    # in proportion to 1 / y in their windows)
    limit = 0.0
    for first, last, low, high in (
        (16, 21, 5, 21),
        (9, 9, 1, 22),
        (11, 11, 5, 13),
        (4, 4, 2, 20),
    ):
        inside = np.sum(1.0 / np.arange(first, last + 1))
        limit += np.log(inside / np.sum(1.0 / np.arange(low, high + 1)))
    assert -model.neg_ll() <= limit
    assert -model.neg_ll() == pytest.approx(limit, abs=0.1)


@pytest.mark.parametrize(
    "data, value",
    [
        (dict(x=[2, 3, 3], tl=[1, 2, 2]), "first"),
        (dict(x=[1, 1, 3], tl=[0, 0, 2], tr=[5, 5, 9]), "first"),
        (dict(x=[5, 5, 9], tr=[5, 5, 9]), "last"),
    ],
)
def test_nothing_is_left_to_find(data, value):
    """All of the mass can go where every row allows it."""
    with pytest.raises(NoFiniteMaximumError, match=f"the {value} value"):
        sp.NegativeBinomial.fit(**data)


def test_one_unit_past_its_first_trial_is_not_refused():
    for data in (
        dict(x=[2, 3, 8], tl=[1, 2, 2]),
        dict(x=[2, 3, 3], c=[0, 0, 1], tl=[1, 2, 2]),
        dict(x=[4, 5, 9], tr=[5, 5, 9]),
    ):
        assert quiet_fit(sp.SurpyvalData(**data)) is not None


def test_a_late_entry_is_not_log_concave_in_the_odds():
    """Why the argument without windows does not carry over: at ``r = 0.01``
    the chance of a failure at the trial after an entry at 30 is not
    log-concave in the log of ``(1 - p) / p``."""
    with mp.workdps(40):

        def log_chance(odds):
            q = 1 / (1 + mp.exp(-odds))
            return -mp.log(mp.hyp2f1(mp.mpf("30.01"), 1, 31, q))

        bend = max(mp.diff(log_chance, o, 2) for o in np.linspace(0, 12, 25))
    assert bend > 0.01


def test_a_fit_that_is_not_the_best_is_not_proven():
    data = sp.SurpyvalData([2, 3, 3, 6, 10, 15], tl=[1, 1, 0, 0, 1, 4])
    model = sp.NegativeBinomial.fit(data)
    assert nbw.shortfall(data, model.params) <= PROVEN_WITHIN
    assert nbw.shortfall(data, model.params * [1.01, 1.0]) is None
    assert nbw.shortfall(data, [np.inf, 0.5]) is None
    # counts longer than are looked at
    long = sp.SurpyvalData([2, 5, 4000], tl=[1, 1, 1])
    assert nbw.shortfall(long, [1.0, 0.01]) is None


def test_a_best_law_far_along_an_edge_is_not_taken_for_a_maximum():
    """With many late units still running the best log-series law is at
    ``log q = -e^-27.95``, past where a search once stopped: the fit was above
    what it had found, and was said to prove that there is a maximum."""
    data = sp.SurpyvalData(
        [3, 6, 6, 8], [0, 0, 1, 1], [2, 2, 31, 39], tl=[2] * 4
    )
    with pytest.warns(UserWarning, match="log-series law"):
        model = sp.NegativeBinomial.fit(data)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is None
    true_edge = -21.669589  # at 60 digits
    found = {edge.kind: edge for edge in nbw.edges(nbw.windowed(data))}
    assert found["log-series"][0] == pytest.approx(true_edge, abs=1e-5)


def test_a_fit_above_the_edges_found_proves_nothing_by_itself(monkeypatch):
    """The edges come from a search, which can be short: only the cells, which
    cover them, say that there is a maximum."""
    data = sp.SurpyvalData([2, 3, 3, 6, 10, 15], tl=[1, 1, 0, 0, 1, 4])
    model = sp.NegativeBinomial.fit(data)
    assert model.maximum == "not proven" and model.maximum_exists is None
    assert model.maximum_check().maximum_exists is True
    monkeypatch.setattr(nbw, "_over_every_law", lambda rows, fit: None)
    check = model.maximum_check()
    assert check.status == "not known" and check.maximum_exists is None


@pytest.mark.parametrize(
    "options",
    [
        dict(x=[2, 3, 3, 6, 10], tl=[1] * 5, fixed={"r": 2.0}),
        dict(x=[2, 3, 3, 6, 10], tl=[1] * 5, hr=2.0),
    ],
)
def test_the_check_knows_what_it_does_not_cover(options):
    check = quiet_fit(options.pop("x"), **options).maximum_check()
    assert check.status in ("not known", "proven")
    if "hr" in options:
        assert check.status == "not known"


#: Data on which the search ran to a Poisson past a maximum hardly above it,
#: with the size of the best member, how near a fit is to it, and how far it
#: is above. (At 379 the likelihood is so level that a fit to 1e-6 of the top
#: ends a few per cent from it, where depends on the processor.)
_PAST = {
    "0.17": (
        dict(
            x=[1, 2, 1, 1, 1, 1],
            c=[0, -1, 0, 1, 0, 0],
            n=[4, 4, 2, 1, 4, 1],
            tr=[7, 5, 12, 6, 2, 11],
        ),
        0.174670,
        1e-3,
        4.6e-4,
    ),
    "379": (
        dict(
            x=[2, 3, 2, 1, 2, 6, 3, 6, 1, 6, 2, 1, 3, 1, 4],
            c=[0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 1, 1, 1, 0],
            n=[3, 5, 5, 1, 2, 5, 3, 2, 4, 2, 2, 2, 4, 4, 5],
            tl=[0, 0, 0, 0, 0, 0, 2, 5, 0, 5, 0, 0, 2, 0, 0],
        ),
        379.32,
        0.2,
        2.9e-4,
    ),
}


@pytest.mark.parametrize("name", _PAST)
def test_a_maximum_hardly_above_an_edge_is_found(name):
    data, size, near, above = _PAST[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.NegativeBinomial.fit(**data)
    assert model.params[0] == pytest.approx(size, rel=near)
    best = max(edge[0] for edge in nbw.edges(nbw.windowed(model.surv_data)))
    assert -model.neg_ll() - best == pytest.approx(above, rel=0.05)
    assert model.maximum == "not proven"
    assert model.maximum_check().status == "proven"


def test_the_rounding_allowed_for_holds_far_from_the_start():
    """Units that entered at 1,000 to 2,900: the logs of the masses before
    their entry are large, and cancel."""
    rng = np.random.default_rng(20286)
    with mp.workdps(60):
        for _ in range(12):
            low = rng.integers(1000, 2900, 4).astype(float)
            first = low + rng.integers(0, 30, 4)
            last = np.where(rng.random(4) < 0.4, np.inf, first)
            rows = (first, last, low, np.full(4, np.inf), np.ones(4))
            a, q = np.exp(rng.uniform(-3, 3)), 1 - np.exp(rng.uniform(-7, -3))
            u, v = np.log([a]), np.log([q])
            value, off = nbw._Rows(*rows).at(u, v)
            if np.isnan(value[0]):
                continue
            exact = _late(rows, mp.exp(mp.mpf(u[0])), mp.exp(mp.mpf(v[0])))
            assert abs(mp.mpf(float(value[0])) - exact) <= off[0] < 1e-6


def _late(rows, a, q):
    """The log-likelihood of late entries from hypergeometric tails."""

    def log_rising(e, y):
        # the log of w_e(y)
        r = a / q
        return (
            mp.loggamma(r + y)
            - mp.loggamma(r + e)
            - mp.loggamma(y + 1)
            + mp.loggamma(e + 1)
            + (y - e) * mp.log(q)
        )

    def log_tail(k):
        return mp.log(mp.hyp2f1(k + a / q, 1, k + 1, q))

    total = mp.mpf(0)
    for first, last, low, _, _ in zip(*rows):
        total += log_rising(low, first) - log_tail(low)
        total += log_tail(first) if np.isinf(last) else 0
    return total


def test_a_maximum_on_a_long_ridge_is_not_said_to_run_off():
    """At ``r = 347`` Newton's method may not converge along ``r``, by the
    last digits, which looks like a run to the Poisson: 7.7e-5 lower, and the
    ceiling proves the fit."""
    data = sp.SurpyvalData(
        [3, 5, 5, 5, 6, 4, 6, 2],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [1, 1, 3, 3, 1, 1, 1, 2],
        tl=[2, 2, 4, 4, 4, 3, 5, 0],
        tr=[7, np.inf, np.inf, 15, 29, np.inf, np.inf, np.inf],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.NegativeBinomial.fit(data)
    assert model.maximum in ("verified", "not proven")
    assert model.maximum_check().status == "proven"
    best = max(edge[0] for edge in nbw.edges(nbw.windowed(data)))
    assert -model.neg_ll() - best == pytest.approx(7.7e-5, abs=2e-6)
    # where it does look like a run
    results = {"params": model.params}
    said = (["r"], None, False, "not proven")
    said = model.dist._unless_proven(data, results, True, said)
    assert said == ([], None, False, "verified")
    assert results["maximum_gap"] <= PROVEN_WITHIN


@pytest.mark.parametrize(
    "data, status, why",
    [
        # 0.033 above the best Poisson, at the top of a ridge
        (
            dict(
                x=[18, 13, 1, 4, 1, 17, 2, 11],
                c=[0, -1, 0, 0, 1, 0, 1, 0],
                n=[1, 3, 3, 2, 3, 1, 2, 2],
                tl=[17, 12, 0, 0, 0, 15, 0, 10],
            ),
            "proven",
            "every law at an edge of the family is below",
        ),
        (
            dict(
                x=[34, 36, 27, 84],
                c=[0, 1, 0, -1],
                n=[2, 50, 1, 3],
                tl=[0, 0, 0, 56],
                tr=[78, np.inf, np.inf, 132],
            ),
            "not known",
            "within 20,000 boxes",
        ),
        (
            dict(x=[2, 3, 3, 6, 10, 15], tl=[1, 1, 2, 2, 1, 4], n=[10**7] * 6),
            "not known",
            "weights that add up to this much",
        ),
        (dict(x=[2, 5, 4000], tl=[1] * 3), "not known", "go past 3000"),
        (_LOG_SERIES, "not known", "no higher than the best law found"),
    ],
)
def test_the_check_says_what_is_in_the_way(data, status, why):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.NegativeBinomial.fit(**data)
    check = model.maximum_check()
    assert check.status == status and why in check.why
    if status == "proven":
        assert model.maximum != "no finite maximum"
    else:
        assert model.maximum_exists is None


@pytest.mark.parametrize(
    "first, last, u, v",
    [
        # the logs of ratios near 1, and long running sums of them
        (2000, 3000, 0.255139, -3.85593e-6),
        (3000, np.inf, -0.6071342, -0.00023525115),
        (3000, np.inf, 7.55167, -1.03291),
    ],
)
def test_the_rounding_of_long_sums_is_allowed_for(first, last, u, v):
    """The points at which the allowance was 9.5, 3.3 and 1.2 times too
    small."""
    low, high = np.array([float(first)]), np.array([float(last)])
    rows = nbw._Rows(low + 1, high, low, high, np.ones(1))
    value, size = rows.looked(np.array([u]), np.array([v]))
    off = nbw._ULPS * nbw._EPS * size[0]
    with mp.workdps(50):
        a, q = mp.exp(mp.mpf(u)), mp.exp(mp.mpf(v))
        if np.isinf(last):
            exact = mp.log(mp.hyp2f1(first + a / q, 1, first + 1, q))
        else:
            term = total = mp.mpf(1)
            for y in range(first, last):
                term *= (a + q * y) / (y + 1)
                total += term
            exact = mp.log(total)
        assert abs(mp.mpf(float(value[0])) - exact) <= off < 1e-9


def test_a_maximum_on_a_ridge_to_the_poisson_is_found():
    """3e-6 above the best Poisson, at r = 2226: the climbs over the family
    stopped short of it, and the fit said that there is none."""
    x = [3, 3, 3, 6, 3, 3, 3, 3, 3, 8, 2, 3]
    c = [1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1]
    data = sp.SurpyvalData(x, c, tl=[0, 2, 1, 5, 0, 2, 1, 1, 2, 5, 0, 2])
    poisson = max(
        edge.log_likelihood for edge in nbw.edges(nbw.windowed(data))
    )
    best = nbw.member_above(data, poisson)
    assert best is not None
    model = sp.NegativeBinomial.fit(data)
    assert -model.neg_ll() > poisson + 2e-6
    # (too level for the checks of where it stopped: the ceiling says it)
    assert model.maximum == "verified"
