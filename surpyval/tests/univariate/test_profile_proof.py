"""Proof of the maximum of the two-clock fits (``Equivalence``) and of the
lives that age with the time since a service, exponential rate
(``ServiceAgeing``): :mod:`surpyval.univariate._profile_proof`.

The likelihoods and the search here are written apart from the package's. The
seeds were fixed before any result was seen."""

import json
import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from scipy import special
from scipy.optimize import brentq, minimize

import surpyval as sp
from surpyval.univariate import _equivalence_proof as two_clocks
from surpyval.univariate import _profile_proof as proof
from surpyval.univariate import _service_proof as service
from surpyval.univariate._service_data import ServiceData
from surpyval.univariate.equivalence import _Data
from surpyval.utils.aliases import is_own
from surpyval.utils.no_maximum import NoFiniteMaximumError, estimates_only

FAMILIES = ("Weibull", "LogNormal", "LogLogistic", "Exponential", "Gamma")
KINDS = np.array([0, 1, -1, 2])


def _log_sf(name, t, a, s):
    z = a + s * np.log(np.where(t > 0, t, 1.0))
    if name == "LogNormal":
        out = special.log_ndtr(-z)
    elif name == "LogLogistic":
        out = -np.logaddexp(0.0, z)
    else:
        out = -np.exp(z)
    return np.where(t > 0, out, 0.0)


def _terms(name, t, low, kind, a, s):
    """Each row's log-likelihood, a failure's as the density of its log
    age. For a Gamma ``s`` is its shape, and all rows are failures."""
    if name == "Gamma":
        x = a + np.log(t)
        return s * x - np.exp(x) - special.gammaln(s)
    if name == "Exponential":
        s = 1.0
    z = a + s * np.log(t)
    density = {
        "Weibull": z - np.exp(z),
        "Exponential": z - np.exp(z),
        "LogNormal": -0.5 * z**2 - 0.5 * np.log(2 * np.pi),
        "LogLogistic": z - 2.0 * np.logaddexp(0.0, z),
    }[name] + np.log(s)
    after, before = _log_sf(name, t, a, s), _log_sf(name, low, a, s)
    before = np.where(kind == -1, 0.0, before)
    failed = before + np.log(-np.expm1(after - before))
    return np.where(kind == 0, density, np.where(kind == 1, after, failed))


def _clocks(rng, name):
    """A small sample on two clocks, awkward on purpose."""
    size = int(rng.integers(4, 10))
    h = np.round(rng.exponential(3.0, size) + 0.05, 2)
    s = np.round(rng.exponential(3.0, size) + 0.05, 2)
    kind = np.zeros(size, dtype=int)
    if name != "Gamma" and rng.random() < 0.7:
        kind = rng.choice(KINDS, size, p=[0.5, 0.25, 0.1, 0.15])
    kind[0] = 0
    if rng.random() < 0.3:
        h[1] = 0.0
    if rng.random() < 0.3:
        s[2] = 0.0
    part = np.where(kind == 2, rng.random(size), 1.0)
    part_s = np.where(kind == 2, rng.random(size), 1.0)
    n = rng.integers(1, 4, size)
    x = np.column_stack([h * part, h])
    x2 = np.column_stack([s * part_s, s])
    return x, x2, kind, n


def _clock_value(name, x, x2, kind, n, params):
    """The log-likelihood in the first clock's units."""
    *own, k = params
    if name == "Exponential":
        a, s = np.log(own[0]), 1.0
    elif name == "Gamma":
        a, s = np.log(own[1]), own[0]
    elif name == "LogNormal":
        a, s = -own[0] / own[1], 1.0 / own[1]
    else:
        a, s = -own[1] * np.log(own[0]), own[1]
    out = _terms(
        name, x[:, 1] + k * x2[:, 1], x[:, 0] + k * x2[:, 0], kind, a, s
    )
    clock = np.where(x[:, 1] > 0, x[:, 1], x2[:, 1])
    return float(n @ (out - np.where(kind == 0, np.log(clock), 0.0)))


def _climbed(value, starts):
    """The best of Nelder and Mead's climbs from ``starts``."""

    def fall(v):
        with np.errstate(all="ignore"):
            out = value(v)
        return -out if np.isfinite(out) else 1e10

    best = -np.inf
    for start in starts:
        found = minimize(
            fall,
            start,
            method="Nelder-Mead",
            options={"maxiter": 500, "xatol": 1e-7, "fatol": 1e-10},
        )
        best = max(best, -found.fun)
    return best


@pytest.mark.parametrize("name", FAMILIES)
def test_no_search_beats_a_proven_two_clock_fit(name):
    rng = np.random.default_rng([2026, FAMILIES.index(name)])
    fitter, proven = getattr(sp, name + "Equivalence"), 0
    for _ in range(12):
        x, x2, kind, n = _clocks(rng, name)
        try:
            model = fitter.fit(x, x2, c=kind, n=n)
        except NoFiniteMaximumError:
            continue
        except ValueError as refused:
            assert "same rate" in str(refused)
            continue
        own = _clock_value(name, x, x2, kind, n, model.params)
        assert own == pytest.approx(-model.neg_ll(), abs=1e-7)
        if model.maximum != "verified":
            continue
        proven += 1
        assert 0.0 <= model.maximum_gap <= 1e-6

        def value(v):
            head = [v[0]] if name == "LogNormal" else [np.exp(v[0])]
            tail = [np.exp(u) for u in v[1:]]
            return _clock_value(name, x, x2, kind, n, [*head, *tail])

        size = len(model.params)
        starts = [
            np.r_[np.full(size - 1, 0.5), k] for k in (-5.0, -1.0, 1.0, 5.0)
        ]
        best = _climbed(value, starts)
        assert best <= own + model.maximum_gap + 1e-9
    assert proven >= 6


def _serviced(rng, name):
    """A small sample of serviced items."""
    size = int(rng.integers(4, 10))
    t = np.round(rng.exponential(5.0, size) + 0.3, 2)
    kind = np.zeros(size, dtype=int)
    if name != "Gamma" and rng.random() < 0.6:
        kind = rng.choice(KINDS, size, p=[0.5, 0.25, 0.1, 0.15])
    kind[0] = 0
    services = []
    for end in t:
        gap = rng.choice([1.0, 2.5, 4.0])
        some = np.round(np.sort(rng.random(2)) * 0.9 * end + 0.01, 2)
        services.append(
            [[], list(np.arange(gap, end, gap)), list(some)][rng.integers(3)]
        )
    low = np.where(kind == 2, np.round(t * rng.random(size), 2), t)
    return np.column_stack([low, t]), services, kind, rng.integers(1, 4, size)


def _aged(t, services, b):
    edges = np.concatenate([[0.0], [u for u in services if u < t], [t]])
    gaps = np.diff(edges)
    age = gaps.sum() if b == 0 else np.sum(np.expm1(b * gaps)) / b
    return age, gaps[-1]


@pytest.mark.parametrize("name", FAMILIES)
def test_no_search_beats_a_proven_service_fit(name):
    rng = np.random.default_rng([2027, FAMILIES.index(name)])
    fitter, proven = getattr(sp, name + "ServiceAgeing"), 0
    for _ in range(12):
        x, services, kind, n = _serviced(rng, name)
        if not any(len(q) for q in services):
            continue

        def value(a, s, b):
            ages = np.array(
                [_aged(t, q, b) for t, q in zip(x[:, 1], services)]
            )
            low = [
                _aged(t, q, b)[0] if t else 0.0
                for t, q in zip(x[:, 0], services)
            ]
            out = _terms(name, ages[:, 0], np.array(low), kind, a, s)
            more = b * ages[:, 1] - np.log(ages[:, 0])
            return float(n @ (out + np.where(kind == 0, more, 0.0)))

        # (a small sample says little of the rate, which the fit warns of)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = fitter.fit(x, services, c=kind, n=n)
            except NoFiniteMaximumError:
                continue
        if model.maximum != "verified":
            continue
        proven += 1
        own = -model.neg_ll()
        m = max(
            float(np.max(np.diff([0.0, *q, t])))
            for t, q in zip(x[:, 1], services)
        )
        best = _climbed(
            lambda v: value(v[0], np.exp(v[1]), v[2] / m),
            [np.array([-1.0, 0.3, b]) for b in (-6.0, -1.0, 1.0, 6.0)],
        )
        assert best <= own + model.maximum_gap + 1e-9
    assert proven >= 5


def _paths(rng, name):
    """A path of each kind through a sample."""
    dist = getattr(sp, name)
    while True:
        x, x2, kind, n = _clocks(rng, name)
        try:
            made = two_clocks.path_of(dist, _Data(x, x2, kind, n), 1.0)
        except ValueError:
            continue
        if made is not None:
            break
    x, services, kind, n = _serviced(rng, name)
    other = service.path_of(dist, ServiceData(x, services, kind, n), 0.0)
    return made[0], other


@pytest.mark.parametrize("name", FAMILIES)
def test_a_range_is_nowhere_above_its_ceiling(name):
    """The best fit at any value of the number between two others is at most
    the ceiling of either's range, wide or narrow, and close to it where the
    range is narrow."""
    rng = np.random.default_rng([2028, FAMILIES.index(name)])
    looked = 0
    with np.errstate(all="ignore"):
        for _ in range(15):
            clocks, serviced = _paths(rng, name)
            for path, centre in (
                (clocks, np.exp(rng.normal(0.0, 1.5))),
                (serviced, rng.normal(0.0, 3.0)),
            ):
                for width in (0.02, 0.3, 2.0):
                    step = width * rng.choice([-1.0, 1.0])
                    to = (
                        centre * np.exp(step)
                        if path is clocks
                        else centre + step
                    )
                    q = np.array([centre])
                    y, gone, c = path.ages(q)
                    node = proof.fit_nodes(path.rows, y, None, gone)
                    if not node.found[0]:
                        continue
                    top = path.half(node, y, q, np.array([to]))[0] + c[0]
                    at = centre + (to - centre) * np.linspace(0.0, 1.0, 9)
                    y, gone, c = path.ages(at)
                    inside = proof.fit_nodes(path.rows, y, None, gone)
                    there = (inside.value + c)[inside.found]
                    assert np.all(there <= top + 1e-9)
                    looked += there.size
                    if width == 0.02 and np.isfinite(top):
                        assert top - there.max() < 0.1
    assert looked > 300


def test_one_combined_age_is_refused_in_fractions():
    fit = sp.WeibullEquivalence.fit
    # 10 + 3 x 1 = 4 + 3 x 3
    with pytest.raises(NoFiniteMaximumError, match="k = 3 puts every"):
        fit([10, 4], [1, 3])
    # ... which a unit running at 17 there does not suit, and one at 13 does
    model = fit([10, 4, 2], [1, 3, 5], c=[0, 0, 1])
    assert model.maximum == "verified"
    with pytest.raises(NoFiniteMaximumError, match="k = 3 puts every"):
        fit([10, 4, 1], [1, 3, 4], c=[0, 0, 1])
    # They cross where k would be below 0
    assert fit([10, 4], [3, 1]).maximum == "verified"
    # An Exponential can't concentrate: it is likeliest where the mean of
    # the ages is nearest to their geometric mean, which is there too
    model = sp.ExponentialEquivalence.fit([10, 4], [1, 3])
    assert model.maximum == "verified"
    assert model.k == pytest.approx(3.0, abs=1e-3)


def test_no_failure_seen_and_one_age_for_all():
    x = [[1, 10], [2, 12], [3, 20]]
    x2 = [[1, 3], [1, 6], [0, 4]]
    with pytest.raises(NoFiniteMaximumError, match="inside the range"):
        sp.LogNormalEquivalence.fit(x, x2, c=[2, 2, 2])


@pytest.mark.parametrize("name", FAMILIES)
def test_a_life_of_the_second_clock_alone_is_refused(name):
    """Lives in starts, on hours that say nothing: k has no best value, and
    with the clocks swapped it is 0."""
    rng = np.random.default_rng(0)
    starts = 20 * rng.weibull(12, 15)
    hours = rng.exponential(5, 15) + 0.1
    fitter = getattr(sp, name + "Equivalence")
    with pytest.raises(NoFiniteMaximumError, match="goes to infinity"):
        fitter.fit(hours, starts)
    swapped = fitter.fit(starts, hours)
    assert swapped.k == 0 and swapped.maximum == "verified"


def test_covariates_and_the_gap_are_kept():
    rng = np.random.default_rng(5)
    hot = np.tile([0, 1], 30)
    rate = rng.choice([0.02, 0.1, 0.5], 60)
    hours = 2000 * rng.weibull(2.0, 60) / (1 + 10 * rate) * 0.7**hot
    model = sp.WeibullEquivalence.fit(hours, rate * hours, Z=hot)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    back = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert back.maximum == "verified"
    assert back.maximum_gap == model.maximum_gap


def test_the_rate_of_ageing_at_both_ends():
    """The ceilings that go to infinity, against the best fits far out."""
    rng = np.random.default_rng(17)
    looked = 0
    with np.errstate(all="ignore"):
        for turn in range(60):
            name = FAMILIES[turn % 5]
            path = _paths(rng, name)[1]
            for start in (4.0, -6.0):
                q = np.array([start])
                y, _, c = path.ages(q)
                node = proof.fit_nodes(path.rows, y)
                top = path.to_end(node, y, q, start > 0)[0] + c[0]
                if not np.isfinite(top):
                    continue
                far = start * np.array([1.0, 1.01, 1.3, 2.0, 5.0, 20.0])
                y, _, c = path.ages(far)
                there = proof.fit_nodes(path.rows, y)
                values = (there.value + c)[there.found]
                assert np.all(values <= top + 1e-9)
                looked += values.size
    assert looked > 100


def _aged_by_power(t, services, kappa, p):
    edges = np.concatenate([[0.0], [u for u in services if u < t], [t]])
    gaps = np.diff(edges)
    return np.sum(gaps + kappa * gaps ** (p + 1) / (p + 1)), gaps[-1]


@pytest.mark.parametrize("name", FAMILIES)
def test_no_search_beats_a_proven_fit_with_a_power_rate(name):
    """With ``p`` held. A refusal is right where the likelihood is higher the
    larger ``kappa``, one over ``theta^p``, is."""
    rng = np.random.default_rng([2029, FAMILIES.index(name)])
    fitter, proven = getattr(sp, name + "ServiceAgeing"), 0
    for turn in range(12):
        x, services, kind, n = _serviced(rng, name)
        if not any(len(q) for q in services):
            continue
        p = (0.5, 1.0, 2.5)[turn % 3]

        def value(a, s, kappa):
            ages = np.array(
                [
                    _aged_by_power(t, q, kappa, p)
                    for t, q in zip(x[:, 1], services)
                ]
            )
            low = [
                _aged_by_power(t, q, kappa, p)[0] if t else 0.0
                for t, q in zip(x[:, 0], services)
            ]
            out = _terms(name, ages[:, 0], np.array(low), kind, a, s)
            more = np.log1p(kappa * ages[:, 1] ** p) - np.log(ages[:, 0])
            return float(n @ (out + np.where(kind == 0, more, 0.0)))

        def climb(at):
            return _climbed(
                lambda v: value(v[0], np.exp(v[1]), np.exp(v[2])),
                [np.array([-1.0, 0.3, u]) for u in at],
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = fitter.fit(
                    x, services, c=kind, n=n, rate="power", fixed={"p": p}
                )
            except NoFiniteMaximumError as refused:
                if "as theta" in str(refused):
                    far = [
                        _climbed(
                            lambda v: value(v[0], np.exp(v[1]), kappa),
                            [
                                np.array([-u * np.log(kappa + 1), np.log(u)])
                                for u in (0.5, 1.0, 2.0, 4.0)
                            ],
                        )
                        for kappa in (1e2, 1e4, 1e6)
                    ]
                    assert far[0] < far[1] + 1e-7 and far[1] < far[2] + 1e-7
                continue
        if model.maximum != "verified":
            continue
        proven += 1
        best = climb((-4.0, -1.0, 1.0, 4.0))
        assert best <= -model.neg_ll() + model.maximum_gap + 1e-9
    assert proven >= 4


@pytest.mark.parametrize("p", [0.3, 1.0, 4.0])
def test_a_range_of_a_power_rate_is_nowhere_above_its_ceiling(p):
    rng = np.random.default_rng([2030, int(10 * p)])
    looked = 0
    with np.errstate(all="ignore"):
        for turn in range(40):
            name = FAMILIES[turn % 5]
            x, services, kind, n = _serviced(rng, name)
            d = ServiceData(x, services, kind, n)
            path = service.power_path_of(getattr(sp, name), d, 1.0, p)[0]
            centre = float(np.exp(rng.normal(0.0, 2.0)))
            for to in (0.0, 0.5 * centre, 1.05 * centre, np.inf):
                for q, end in ((centre, to), (to, centre)):
                    y, gone, c = path.ages(np.array([q]))
                    node = proof.fit_nodes(path.rows, y, None, gone)
                    if not node.found[0]:
                        continue
                    top = path.half(node, y, np.array([q]), np.array([end]))[0]
                    low, high = sorted((centre, to))
                    share = np.linspace(
                        low / (1.0 + low),
                        1.0 if np.isinf(high) else high / (1.0 + high),
                        9,
                    )[:-1]
                    y, gone, c_at = path.ages(share / (1.0 - share))
                    inside = proof.fit_nodes(path.rows, y, None, gone)
                    there = (inside.value + c_at)[inside.found]
                    assert np.all(there <= top + c[0] + 1e-9)
                    looked += there.size
    assert looked > 500


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Exponential"])
def test_inspections_with_no_failure_seen(name):
    """Units looked at now and then: every failure between two inspections,
    some of them between the start and the first."""
    rng = np.random.default_rng(6)
    rate = rng.choice([0.1, 0.5, 2.0], 60)
    hours = 20 * rng.weibull(2.0, 60) / (1 + 2 * rate)
    seen = rng.uniform(3, 40, 60) / (1 + 2 * rate)
    last = 4 * np.ceil(hours / 4)
    c = np.where(last <= seen, 2, 1)
    x = np.where((c == 2)[:, None], np.c_[last - 4, last], np.c_[seen, seen])
    assert np.any(x[:, 0] == 0) and not np.any(c == 0)
    model = getattr(sp, name + "Equivalence").fit(x, x * rate[:, None], c=c)
    assert model.maximum == "verified"
    kind = c.astype(int)
    k = model.k

    def value(v):
        return _clock_value(
            name,
            x,
            x * rate[:, None],
            kind,
            np.ones(60),
            [*own(v), np.exp(v[-1])],
        )

    def own(v):
        first = v[0] if name == "LogNormal" else np.exp(v[0])
        return [first] if name == "Exponential" else [first, np.exp(v[1])]

    start = np.array(model.params[:-1], dtype=float)
    start[1:] = np.log(start[1:])
    if name != "LogNormal":
        start[0] = np.log(start[0])
    best = _climbed(
        value,
        [
            np.r_[start, np.log(k)],
            np.r_[start, np.log(k) + 2],
            np.r_[start, np.log(k) - 2],
        ],
    )
    assert best <= -model.neg_ll() + model.maximum_gap + 1e-9


def test_an_exponential_with_late_entry():
    """Two clocks with any censoring, and a rate of ageing with failures and
    units running, both with items first seen late: proven, and no search
    does better."""
    rng = np.random.default_rng(8)
    rate = rng.choice([0.1, 0.5, 2.0], 80)
    pace = 1 + 2 * rate
    since = rng.uniform(0, 6, 80)
    hours = since / pace + rng.exponential(10, 80) / pace
    seen = since / pace + rng.uniform(2, 25, 80) / pace
    c = np.where(hours <= seen, 0, 1)
    h = np.minimum(hours, seen)
    x = np.c_[h, h]
    found = np.flatnonzero(c == 1)[:5]
    c[found] = 2
    x[found, 0] = 0.8 * h[found] + 0.2 * since[found] / pace[found]
    entry = since / pace
    x2 = sp.SecondaryClock(x * rate[:, None], tl=entry * rate)
    model = sp.ExponentialEquivalence.fit(x, x2, c=c, tl=entry)
    assert model.maximum == "verified"

    def value(v):
        lam, k = np.exp(v)
        low = lam * x[:, 0] * (1 + k * rate)
        high = lam * x[:, 1] * (1 + k * rate)
        rows = np.where(c == 1, -high, np.log(lam * (1 + k * rate)) - high)
        rows[found] = np.log(np.exp(-low[found]) - np.exp(-high[found]))
        return float(np.sum(rows + lam * entry * (1 + k * rate)))

    best = _climbed(value, [np.array([-2.0, u]) for u in (-2.0, 0.0, 2.0)])
    assert best == pytest.approx(-model.neg_ll(), abs=1e-6)

    gaps = rng.choice([2.0, 5.0, 9.0], 80)
    life = since + rng.exponential(12, 80)
    c = np.where(life < 30, 0, 1)
    life = np.minimum(life, 30.0)
    services = [np.arange(g, t, g) for g, t in zip(gaps, life)]
    model = sp.ExponentialServiceAgeing.fit(life, services, c=c, tl=since)
    assert model.maximum == "verified"

    def aged(v):
        lam, b = np.exp(v[0]), v[1]
        out = 0.0
        for t, q, late, kind in zip(life, services, since, c):
            v_t, s = _aged(t, q, b)
            v_l = _aged(late, q, b)[0] if late > 0 else 0.0
            out += -lam * (v_t - v_l) + (kind == 0) * (np.log(lam) + b * s)
        return out

    best = _climbed(aged, [np.array([-2.0, u]) for u in (-0.2, 0.0, 0.2)])
    assert best == pytest.approx(-model.neg_ll(), abs=1e-6)


def test_whether_there_is_a_maximum_is_known_without_a_fit():
    """What the private functions say of a sample agrees with what its fit
    comes to, and two-clock data without late entry are always decided."""
    rng = np.random.default_rng(2031)
    said = {True: 0, False: 0, None: 0}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for turn in range(60):
            name = FAMILIES[turn % 5]
            if turn % 3 == 0:
                fitter = getattr(sp, name + "Equivalence")
                x, x2, kind, n = _clocks(rng, name)
                try:
                    d = _Data(x, x2, kind, n)
                except ValueError:
                    continue
                found = two_clocks.maximum_exists(fitter.name, fitter.dist, d)
                assert found.exists is not None
                args, shape = (x, x2), {}
            else:
                fitter = getattr(sp, name + "ServiceAgeing")
                x, services, kind, n = _serviced(rng, name)
                if not any(len(q) for q in services):
                    continue
                shape = {"rate": "exponential", "fixed": {}}
                if turn % 3 == 1:
                    shape = {"rate": "power", "fixed": {"p": 1.0}}
                found = service.maximum_exists(
                    fitter, ServiceData(x, services, kind, n), *shape.values()
                )
                args = (x, services)
            said[found.exists] += 1
            try:
                state = fitter.fit(*args, c=kind, n=n, **shape).maximum
            except NoFiniteMaximumError:
                state = "refused"
            if found.exists:
                assert state == "verified"
            else:
                assert found.reason
            if found.exists is False:
                # (or a peak short of the limit that does better)
                short = ("refused", "no finite maximum", "local maximum")
                assert state in short
    assert said[True] >= 35 and said[False] >= 3


def _on_two_schedules(seed, size):
    rng = np.random.default_rng(seed)
    life = 20 * rng.weibull(2.0, size) + 0.2
    gaps = rng.choice([2, 5, 9], size)
    services = [np.arange(g, t, g) for g, t in zip(gaps, life)]
    return life, services, (rng.random(size) < 0.3).astype(int)


@pytest.mark.parametrize("name", FAMILIES)
def test_a_power_rate_with_theta_held(name):
    """``p`` free: proven, and no ``p`` on a wide grid does better."""
    fitter, proven = getattr(sp, name + "ServiceAgeing"), 0
    for seed, theta in ((0, 3.0), (3, 8.0), (4, 8.0), (6, 60.0)):
        x, services, c = _on_two_schedules(seed, (12, 40)[seed % 2])
        c = None if name == "Gamma" else c
        model = fitter.fit(
            x, services, c=c, rate="power", fixed={"theta": theta}
        )
        if model.maximum != "verified":
            continue
        proven += 1
        assert model.maximum_gap <= 1e-6
        for p in (0.06, 0.2, 0.7, 1.5, 3.0, 6.0, 9.0):
            held = fitter.fit(
                x, services, c=c, rate="power", fixed={"theta": theta, "p": p}
            )
            assert -held.neg_ll() <= -model.neg_ll() + model.maximum_gap
    assert proven >= 3


def test_the_ceilings_with_theta_held():
    rng = np.random.default_rng(2032)
    looked = 0
    with np.errstate(all="ignore"):
        for turn in range(60):
            name = FAMILIES[turn % 5]
            x, services, kind, n = _serviced(rng, name)
            d = ServiceData(x, services, kind, n)
            rows, points = service._points(getattr(sp, name), d)
            theta = d.longest * float(np.exp(rng.normal(-0.3, 0.7)))
            path = service.ByPower(rows, d, points, theta)
            for start, to in ((1.0, 1.1), (1.0, 3.0), (2.0, 0.0), (0.0, 0.5)):
                q = np.array([start])
                y, _, c = path.ages(q)
                node = proof.fitted(rows, y, -np.inf)
                if not node.found[0]:
                    continue
                top = path.half(node, y, q, np.array([to]))[0] + c[0]
                y, _, c = path.ages(np.linspace(start, to, 9))
                inside = proof.fit_nodes(rows, y)
                there = (inside.value + c)[inside.found]
                assert np.all(there <= top + 1e-9)
                looked += there.size
            for start in (3.0, 20.0):
                q = np.array([start])
                y, _, c = path.ages(q)
                node = proof.fitted(rows, y, -np.inf)
                top = path.to_end(node, y, q, True)[0] + c[0]
                y, _, c = path.ages(start * np.array([1, 1.1, 2, 5, 20.0]))
                inside = proof.fit_nodes(rows, y)
                there = (inside.value + c)[inside.found]
                assert np.all(there <= top + 1e-9)
    assert looked > 1000


def test_a_p_that_no_effect_beats_is_said_to_run_off():
    """No gap is as long as ``theta``, and the larger ``p`` the nearer to a
    constant rate, which does best: the search only stops where the
    likelihood is flat."""
    x, services, c = _on_two_schedules(7, 40)
    held = {"rate": "power", "fixed": {"theta": 60.0}}
    with pytest.warns(UserWarning, match="No finite maximum: p"):
        model = sp.WeibullServiceAgeing.fit(x, services, c=c, **held)
    assert model.maximum == "no finite maximum"
    assert -sp.Weibull.fit(x, c).neg_ll() >= -model.neg_ll()


TWO_PEAKS = {
    "x": [
        [2.2, 2.2],
        [0.93, 1.02],
        [1.24, 1.24],
        [2.33, 2.33],
        [11.84, 11.84],
        [8.67, 8.67],
    ],
    "services": [
        [0.56, 1.06],
        [],
        [0.41, 1.02],
        [1.69, 1.85],
        [2.39, 6.81],
        [],
    ],
    "c": [0, 2, -1, -1, 0, 0],
    "n": [2, 2, 2, 3, 2, 1],
}


def test_a_fit_leaves_a_lower_peak():
    """Two peaks in ``b``, 0.23 apart in the log-likelihood: the search alone
    stops at the lower one, and the proof leads to the other."""
    x = np.array(TWO_PEAKS["x"])
    given = {k: TWO_PEAKS[k] for k in ("services", "c", "n")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with estimates_only():
            alone = sp.WeibullServiceAgeing.fit(x, **given)
        model = sp.WeibullServiceAgeing.fit(x, **given)
    assert alone.maximum == "not proven" and model.maximum == "verified"
    assert alone.neg_ll() - model.neg_ll() > 0.2


@pytest.mark.parametrize("name", FAMILIES)
def test_rows_that_become_certain_leave_no_maximum(name):
    """Every failure at 0 starts, and one unit found failed that had some:
    the larger k, the surer that it had."""
    fitter = getattr(sp, name + "Equivalence")
    hours, starts = [10.0, 14.0, 11.0, 5.0], [0.0, 0.0, 0.0, 3.0]
    c = [0, 0, 0, -1]
    with pytest.raises(NoFiniteMaximumError, match="as k goes to infinity"):
        fitter.fit(hours, starts, c=c)
    with pytest.raises(NoFiniteMaximumError, match="as k goes to 0"):
        fitter.fit(starts, hours, c=c)
    # A unit running with some has k held down
    model = fitter.fit([*hours, 6.0], [*starts, 4.0], c=[*c, 1])
    assert np.isfinite(model.k)


def test_a_fitted_model_says_what_is_proven():
    model = sp.GammaEquivalence.fit(
        [10, 4, 7, 9], [3, 1, 2.5, 1], [0, 0, 0, 1]
    )
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"
    model = sp.WeibullEquivalence.fit([10, 4, 7, 9], [3, 1, 2.5, 1])
    assert model.maximum_exists and model.maximum_check().status == "proven"
    # A fit that was not proven when it was made
    model.maximum, model.maximum_gap = "not proven", None
    assert model.maximum_exists
    assert model.maximum_check().status == "proven"
    x, given = np.array(TWO_PEAKS["x"]), dict(TWO_PEAKS)
    given.pop("x")
    with warnings.catch_warnings(), estimates_only():
        warnings.simplefilter("ignore")
        model = sp.WeibullServiceAgeing.fit(x, **given)
    check = model.maximum_check()
    assert check.status == "beaten"
    held = {"b": float(check.params[-1])}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # (the best life at that rate is at least as good as the one given)
        there = sp.WeibullServiceAgeing.fit(x, fixed=held, **given)
        best = sp.WeibullServiceAgeing.fit(x, **given)
    assert model.neg_ll() - there.neg_ll() >= check.by - 1e-6 > 0
    assert best.neg_ll() <= there.neg_ll()


def test_failures_that_draw_together_as_b_runs_off():
    """No finite rate gives them one effective age, and there is no upper
    limit all the same: Theorem 8 of docs/proofs/equivalence_ageing.rst."""
    fit = sp.LogNormalServiceAgeing.fit
    # gaps (3, 10) and (10, 1): 2 x 7 is more than the 9 taken back
    with pytest.raises(NoFiniteMaximumError, match="as b grows"):
        fit([13.0, 11.0], [[3.0], [10.0]])
    # gaps (3, 1) and (5, 1): 2 x 3 is more than 1 + 1
    with pytest.raises(NoFiniteMaximumError, match="as b falls"):
        fit([4.0, 6.0], [[3.0], [5.0]])

    def highest(b, gaps):
        y = np.log([np.sum(np.expm1(b * np.array(g))) / b for g in gaps])
        last = sum(g[-1] for g in gaps)
        return -2 * np.log(np.std(y)) + b * last - y.sum()

    up = [highest(b, [(3, 10), (10, 1)]) for b in (0.5, 1.0, 2.0, 4.0)]
    down = [highest(-b, [(3, 1), (5, 1)]) for b in (1.0, 2.0, 4.0, 8.0)]
    assert np.all(np.diff(up) > 0) and np.all(np.diff(down) > 0)


def test_an_exponential_that_every_k_fits_is_refused():
    """The failures use the clocks in one proportion, and so do all units
    together: Theorem 4a of docs/proofs/equivalence_ageing.rst."""
    fit = sp.ExponentialEquivalence.fit
    hours, starts, c = [1, 2, 3, 1], [1, 2, 1, 3], [0, 0, 1, 1]
    with pytest.raises(ValueError, match="Every k fits"):
        fit(hours, starts, c=c)
    at = [
        2 * np.log(1 + k)
        - 2
        * np.log(np.dot([1, 1, 1, 1], np.add(hours, np.multiply(k, starts))))
        for k in (0.0, 0.5, 2.0, 50.0)
    ]
    np.testing.assert_allclose(at, at[0], atol=1e-12)
    # More starts among the units running, and k = 0 is best; fewer, infinity
    assert fit(hours, [1, 2, 2, 3], c=c).k == 0
    with pytest.raises(NoFiniteMaximumError, match="goes to infinity"):
        fit(hours, [1, 2, 1, 2], c=c)
    # A Weibull has a shape to tell them by
    assert np.isfinite(sp.WeibullEquivalence.fit(hours, starts, c=c).k)


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "LogLogistic"])
def test_two_best_answers_on_two_clocks(name):
    """k and 1 / k do equally well, and k = 1 worse: Theorem 4b of
    docs/proofs/equivalence_ageing.rst."""
    fitter = getattr(sp, name + "Equivalence")
    model = fitter.fit([1, 0, 1000], [1, 1000, 0], n=[20, 1, 1])
    assert model.maximum == "verified"
    assert abs(np.log(model.k)) > 1

    def highest(k):
        life = getattr(sp, name).fit([1 + k, 1000 * k, 1000], n=[20, 1, 1])
        ages = 20 * np.log(1 + k) + np.log(1000 * k) + np.log(1000)
        return ages - life.neg_ll()

    assert highest(1 / model.k) == pytest.approx(highest(model.k), abs=1e-5)
    assert highest(1 / 999) > highest(1.0) + 1.5


def test_a_tie_of_two_failures_is_at_the_theta_held():
    """One gap of 8 and four of 3 are of one age at one ``p`` for a theta of
    2, 0.7798. An item running with eight equal gaps rules a life closing on
    that age out if it has aged more by then, however little, and not if it
    has aged less."""
    theta = 2.0

    def aged(gap, many, p):
        return many * gap * (1.0 + (gap / theta) ** p / (p + 1.0))

    def apart(p):
        return aged(8.0, 1, p) - aged(3.0, 4, p)

    grid = [apart(p) for p in np.linspace(0.05, 10.0, 2001)]
    assert np.sum(np.diff(np.sign(grid)) != 0) == 1
    p = brentq(apart, 0.25, 8.0, xtol=1e-15)
    age = aged(8.0, 1, p)
    fixed = {"theta": theta}
    for more, refused in ((1e-4, 0), (1e-6, 0), (-1e-6, 1), (-1e-4, 1)):
        gap = brentq(
            lambda g: aged(g, 8, p) - age * (1.0 + more), 0.1, 8, xtol=1e-15
        )
        d = ServiceData(
            [8.0, 12.0, 8 * gap],
            [[], [3.0, 6.0, 9.0], gap * np.arange(1, 8)],
            [0, 0, 1],
        )
        said = service._one_effective_age("a fit", d, "power", fixed)
        assert (said is not None) == bool(refused)


@pytest.mark.parametrize("shape", ["exponential", "power"])
def test_the_rounding_of_an_effective_age(shape):
    """Against the same sums in 40 digits: within the allowance, and that a
    thousand times below the margin of a refusal."""
    rng = np.random.default_rng(2041)
    fixed = {} if shape == "exponential" else {"theta": 3.0}
    mpmath = pytest.importorskip("mpmath")
    for _ in range(10):
        times = np.sort(rng.uniform(0.0, 50.0, 30))
        d = ServiceData([51.3, 20.0], [times, [3.0, 11.0]], [0, 0])
        (line,) = service._lines(d, shape, fixed)
        assert 1000 * line.rounding < service._CLEAR
        for q in rng.choice(line.at, 5):
            core = line.core(float(q))
            v = d.ages(shape, core)
            with mpmath.workdps(40):
                marks = [mpmath.mpf(float(t)) for t in (0.0, *times, 51.3)]
                total = mpmath.mpf(0)
                for a, b in zip(marks, marks[1:]):
                    g, r = b - a, mpmath.mpf(float(q))
                    if shape == "power":
                        total += g + g * (g / 3) ** r / (r + 1)
                    else:
                        total += mpmath.expm1(r * g) / r if r else g
                off = abs(float(mpmath.mpf(float(v[0])) / total - 1))
            assert off <= line.rounding


@pytest.mark.parametrize("alone", [True, False])
def test_an_exponential_and_the_second_clock_alone(alone):
    """With failures alone the best with the second clock alone is a rate of
    6 in 60 starts. Hours that rise with the starts make the likelihood fall
    from there as the hours begin to count, so there is no best ``k``; no
    ``k``, however large, is then called the maximum."""
    hours = np.array([1.0, 2.0, 9.0, 30.0, 55.0, 70.0])
    starts = np.array([8.0, 9.0, 10.0, 10.0, 11.0, 12.0])
    if not alone:
        starts = starts[::-1]
    slope = np.sum(hours / (0.1 * starts)) - np.sum(hours)
    assert (slope < 0) == alone
    d = _Data(hours, starts, None, None)
    found = two_clocks.maximum_exists("a fit", sp.Exponential, d)
    assert found.exists is not alone
    for k in (1e3, 1e6, 1e9):
        rate = 6.0 / np.sum(hours + k * starts)
        assert not alone or two_clocks._exponential(d, rate, k).gap is None


def test_inspections_that_the_second_clock_alone_explains():
    """No failure seen: where ``k`` is said to run to infinity, no ``k`` on a
    wide grid does as well as the second clock alone."""
    rng, refused = np.random.default_rng(2043), 0
    for turn in range(40):
        size = int(rng.integers(6, 14))
        starts = rng.uniform(3, 15, size)
        hours = rng.uniform(1, 30, size)
        kind = np.where(10 * rng.weibull(3, size) < starts, -1, 1)
        if np.all(kind == 1):
            continue
        dist = (sp.Weibull, sp.LogNormal, sp.LogLogistic)[turn % 3]
        d = _Data(hours, starts, kind, None)
        found = two_clocks.maximum_exists("a fit", dist, d)
        if found.exists is not False or "rises all" not in found.reason:
            continue
        refused += 1
        path, _ = two_clocks.path_of(dist, d, 1.0)
        with np.errstate(all="ignore"):
            q = np.append(np.geomspace(1e-4, 1e8, 300), np.inf)
            y, gone, _ = path.ages(q)
            nodes = proof.fit_nodes(path.rows, y, None, gone)
        value = np.where(nodes.found, nodes.value, -np.inf)
        assert value[-1] >= np.max(value[:-1]) - 1e-12
    # (4 of the 40 are: the test is of something)
    assert refused


def test_a_theorem_is_named_only_for_the_data_it_covers():
    """The fit's, and the one that says there is a best answer: none where
    no failure was seen, a number was held, or (but for an Exponential with
    the exponential rate) some units entered late."""
    x, w = [8.0, 10, 7, 12], [[4.0], [2, 4, 6, 8.0], [3.5], []]
    two, ageing = sp.WeibullEquivalence, sp.WeibullServiceAgeing
    cover, late = "Theorems 11, 12 and 13", [2.0, 3, 1, 1]
    power = {"rate": "power", "fixed": {"p": 1}}
    inspected = (
        [22.4, 23, 21.5, 20.1, 29.4, 6.6, 15.5, 9.9],
        [8.8, 12.3, 12.7, 8.5, 4.2, 5.4, 10.7, 11],
    )
    seen = [1, -1, -1, -1, 1, 1, -1, 1]
    for model, fit, there_is in (
        (two.fit([10, 4], [3, 1]), cover, "Theorem 1"),
        (sp.LogNormalEquivalence.fit(*inspected, c=seen), cover, ""),
        (
            sp.ExponentialEquivalence.fit([10, 4], [1, 3], c=[0, 1]),
            "Theorem 4",
            "Theorem 2",
        ),
        (sp.GammaEquivalence.fit([10, 4], [3, 1]), cover, "Theorem 3"),
        (ageing.fit(x, w), cover, "Theorem 13"),
        (ageing.fit(x, w, **power), cover, "Theorem 9"),
        (ageing.fit(x, w, tl=late, **power), "Theorem 14", ""),
        (ageing.fit(x, w, fixed={"b": 0.1}), "Theorem 11", ""),
        (
            sp.ExponentialServiceAgeing.fit(x, w, tl=late),
            "Theorem 6",
            "Theorem 6",
        ),
    ):
        said, page = model.maximum_check(), "proofs/equivalence_ageing: "
        assert said.status == "proven" and said.theorem == page + fit
        assert said.exists_theorem == (page + there_is if there_is else "")


# -- what a claim is about: each hypothesis that is not met -------------------
class _Another(type(sp.Weibull)):  # type: ignore[misc]
    """A life with a density of its own, by the name of Weibull: with a
    constant hazard beside the Weibull's, so not one of the theorems'."""

    def Hf(self, x, alpha, beta):
        return (x / alpha) ** beta + 0.3 * x / alpha

    def hf(self, x, alpha, beta):
        return beta / alpha * (x / alpha) ** (beta - 1) + 0.3 / alpha

    def log_sf(self, x, *params):
        return -self.Hf(x, *params)

    def log_df(self, x, *params):
        return anp.log(self.hf(x, *params)) - self.Hf(x, *params)


@pytest.mark.parametrize("build", [sp.Equivalence, sp.ServiceAgeing])
def test_nothing_is_claimed_of_another_life_by_the_same_name(build):
    """Not that it is the maximum, nor that there is one or none: the data
    here are refused for a Weibull, by a theorem about a Weibull."""
    if build is sp.Equivalence:
        data, refused = ([10, 4, 7, 9, 12], [3, 1, 2.5, 8, 1]), (
            [10, 4],
            [1, 3],
        )
    else:
        data = [8.0, 10, 7, 12], [[4.0], [2, 4, 6, 8.0], [3.5], []]
        refused = [8.0, 10], [[4.0], [2, 4, 6, 8.0]]
    with pytest.raises(NoFiniteMaximumError):
        build(sp.Weibull).fit(*refused)
    another = build(_Another("Weibull"))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        model = another.fit(*data)
        assert model.maximum != "verified" and model.maximum_exists is None
        said = model.maximum_check()
        assert said.status == "not known" and "another class" in said.why
        try:
            another.fit(*refused)
        except NoFiniteMaximumError as error:
            pytest.fail(f"refused by a theorem that is not about it: {error}")
        except ValueError:
            pass
    # Another name of SurPyval's own is its own
    assert is_own(sp.Galton) and not is_own(another.dist)


def test_what_is_held_is_what_is_said():
    """With both of the power rate's numbers held, neither is said to be
    free; with one, the proof is of the fit with that one held."""
    fitter = sp.WeibullServiceAgeing
    data = [8.0, 10, 7, 12], [[4.0], [2, 4, 6, 8.0], [3.5], []]
    both = fitter.fit(*data, rate="power", fixed={"theta": 3, "p": 1})
    said = both.maximum_check()
    assert said.status == "not known" and "both held" in said.why
    # (the longest gap is of one still running: else there is none, Theorem 9)
    d = ServiceData(*data, [0, 0, 0, 1])
    for fixed, words in (
        ({}, "both free"),
        ({"theta": 3.0}, "theta held"),
        ({"theta": 3.0, "p": 1.0}, "both held"),
    ):
        found = service.maximum_exists(fitter, d, "power", fixed)
        assert found.exists is None and words in found.reason
    # The likelihood at the theta that the data like best is higher than at
    # the one that is held, and the held fit is not refused for it
    held = fitter.fit(*data, rate="power", fixed={"p": 1})
    assert held.maximum == "verified"
    assert held.neg_ll() <= both.neg_ll() + held.maximum_gap


# -- a limit that does better, and a peak short of it -------------------------
#: Two failures and a unit that still runs: with p = 3 there is a peak at a
#: theta of 10.55, and more likelihood as theta goes to 0
SHORT = ([5.5, 11.6, 6.2], [[], [], [5.0]], [0, 0, 1])


def test_a_peak_short_of_theta_at_0_is_kept():
    fitter = sp.LogLogisticServiceAgeing

    def fit(p):
        x, services, c = SHORT
        return fitter.fit(x, services, c=c, rate="power", fixed={"p": p})

    with pytest.warns(UserWarning, match="higher still as theta goes to 0"):
        model = fit(3.0)
    assert model.maximum == "local maximum" and model.maximum_exists is False
    said = model.maximum_check()
    assert said.status == "none" and said.theorem.endswith("Theorem 9")
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.maximum == "local maximum" and again.maximum_exists is False
    # Better than either side of it, and worse than thetas next to 0
    x, services, c = SHORT
    d = ServiceData(x, services, c)
    path, units = service.power_path_of(sp.LogLogistic, d, 1.0, 3.0)
    here = units.inner((d.ref / model.params[2]) ** 3)
    y, gone, c = path.ages(here * np.array([0.8, 1.0, 1.25, 1e6]))
    value = proof.fit_nodes(path.rows, y, None, gone).value + c
    assert value[1] > max(value[0], value[2]) and value[1] < value[3]
    # At a p of 1 it rises all the way
    with pytest.raises(NoFiniteMaximumError, match="rises all the way"):
        fit(1.0)


def test_a_peak_short_of_the_second_clock_alone_is_kept():
    """The search runs off along ``k``, where the likelihood is so flat that
    the checks of a peak pass: the answer is the peak at a small ``k``."""
    hours = [0.82, 1.24, 1.38, 0.87, 0.84, 0.82, 0.81, 0.96, 1.81, 1.19]
    hours += [1.26, 164.5]
    starts = [1.45, 0.7, 1.49, 0.72, 1.26, 0.86, 37.4, 0.93, 1.23, 0.95]
    starts += [1.26, 1.83]
    with pytest.warns(UserWarning, match="higher still as k goes to inf"):
        model = sp.LogLogisticEquivalence.fit(hours, starts)
    assert model.maximum == "local maximum" and model.maximum_exists is False
    k = model.params[-1]
    assert 0.005 < k < 0.05
    d = _Data(np.array(hours), np.array(starts), None, None)

    def best_at(k):
        age = np.asarray(d.h) + k * np.asarray(d.s)
        return sp.LogLogistic.fit(age).neg_ll() - np.sum(np.log(age))

    # (the density of the log age: Lemma 1)
    assert best_at(k) < min(best_at(0.5 * k), best_at(2.0 * k))
    assert best_at(1e6) < best_at(k) - 3.0


def test_the_most_beyond_a_rate():
    """The last step for ``b`` to infinity, by itself: against the function
    on a grid, and not known where it rises at first and D brings it down."""
    rng, known, rises = np.random.default_rng(2044), 0, 0
    for turn in range(400):
        R, b = float(rng.integers(1, 20)), float(rng.exponential(3.0)) + 0.01
        A, T = rng.normal(0.0, 3.0), rng.choice([0.0, 0.3, 2.0, -0.2])
        D = -float(rng.choice([0.0, 0.01, 0.5, 5.0]))
        most = service.most_beyond(R, A, T, D, b)
        x = b * np.append(1.0, np.geomspace(1.0001, 1e6, 4000))
        with np.errstate(all="ignore"):
            value = -R * np.log(A / x + T) + x * D
        if np.isfinite(most):
            known += 1
            assert np.max(value) <= most + 1e-9 * max(1.0, abs(most))
        elif A + b * T > 0 and T >= 0 and D < 0:
            rises += 1
            assert value[1] > value[0]
    assert known and rises


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "LogLogistic"])
@pytest.mark.parametrize("last", [21, 19])
def test_the_highest_of_two_peaks_is_the_one_kept(name, last):
    """The data of Theorem 4b with one of the far units a little heavier: the
    peaks are at a small ``k`` and a large one, and the higher of them is on
    the side of that unit, whichever is met first."""
    hours, starts = np.array([1.0, 0.0, 1000.0]), np.array([1.0, 1000.0, 0.0])
    d = _Data(hours, starts, None, np.array([400, 20, last]))
    dist = getattr(sp, name)
    path, _ = two_clocks.path_of(dist, d, 1.0)
    k = np.geomspace(1e-6, 1e6, 4001)
    with np.errstate(all="ignore"):
        y, gone, _ = path.ages(k)
        value = proof.fit_nodes(path.rows, y, None, gone).value
        found = proof.peak_inside(path)
    inner = value[1:-1]
    at = 1 + np.flatnonzero((inner > value[:-2]) & (inner > value[2:]))
    assert at.size == 2 and k[at[0]] < 1.0 < k[at[1]]
    assert abs(value[at[0]] - value[at[1]]) > 0.1
    best = at[np.argmax(value[at])]
    assert (k[best] > 1.0) == (found[0] > 1.0)
    assert abs(np.log(found[0] / k[best])) < 0.02


def test_a_peak_at_k_of_0_is_kept():
    """The first clock alone is a peak, and the second alone does better: the
    fit starts next to ``k = 0``, as the log of ``k`` has no value there."""
    hours = [0.77, 186.7, 0.79, 0.89, 1.28, 0.61, 1.37, 0.93, 0.76, 0.9, 1.48]
    starts = [1.32, 1.24, 0.7, 1.24, 0.72, 0.68, 0.91, 1.3, 1.47, 1.62, 42.2]
    d = _Data(np.array(hours), np.array(starts), None, None)
    path, _ = two_clocks.path_of(sp.LogLogistic, d, d.k_ref())
    assert proof.peak_inside(path)[0] == 0.0
    with pytest.warns(UserWarning, match="higher still as k goes to inf"):
        model = sp.LogLogisticEquivalence.fit(hours, starts)
    assert model.maximum == "local maximum" and model.params[-1] == 0.0
    # It is the fit to the hours alone
    alone = sp.LogLogistic.fit(hours)
    np.testing.assert_allclose(model.params[:2], alone.params, rtol=1e-4)
    np.testing.assert_allclose(model.neg_ll(), alone.neg_ll(), atol=1e-6)
