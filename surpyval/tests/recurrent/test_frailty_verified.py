"""What the fits with a frailty say is proven of their maximum, against a
separate search of the model's own likelihood from many starts. Seeds were
fixed first."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval.recurrent import (
    HPP,
    CauseSpecificFrailty,
    CoxLewis,
    CrowAMSAA,
    Duane,
    JointFrailty,
    ProportionalIntensityNHPP,
    RecurrentCoxFrailty,
    SharedFrailtyModel,
    SplineNHPP,
    _frailty_proof,
    shared_frailty,
)
from surpyval.recurrent._frailty_proof import (
    check_causes,
    check_shared,
    has_maximum,
)
from surpyval.recurrent._joint_frailty_proof import joint_has_maximum
from surpyval.recurrent.competing_risks.regression import (
    _cause_frailty_engine,
)
from surpyval.recurrent.regression._cox_frailty_proof import (
    check_recurrent_cox_frailty,
    cox_frailty_has_maximum,
)
from surpyval.utils.frailty_proof import (
    Histories,
    Verdict,
    Windows,
    at_the_end,
    proves_none,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

FAMILIES = ["gamma", "lognormal", "inverse_gaussian"]


def fleet(rng, G, theta, late=False, types=1):
    """The rows of ``G`` systems under a power law, with a covariate."""
    out = {key: [] for key in "xicezt"}
    for g in range(G):
        u = rng.gamma(1 / theta, theta) if theta else 1.0
        end, start = rng.uniform(50, 100), (rng.uniform(5, 30) if late else 0)
        z, events = rng.normal(), []
        for k in range(types):
            b = 1.4 - 0.5 * k
            lo, hi = (start / 100) ** b, (end / 100) ** b
            n = rng.poisson(5 * u * np.exp(0.4 * z) * (hi - lo))
            ages = 100 * rng.uniform(lo, hi, n) ** (1 / b)
            events += [(age, "ab"[k]) for age in ages]
        events.sort()
        rows = len(events) + 1
        out["x"] += [age for age, _ in events] + [end]
        out["e"] += [kind for _, kind in events] + [None]
        out["c"] += [0] * (rows - 1) + [1]
        out["i"] += [g] * rows
        out["z"] += [[z]] * rows
        out["t"] += [start] * rows
    out["e"] = np.array(out["e"], dtype=object)
    return {
        key: value if key == "e" else np.array(value)
        for key, value in out.items()
    }


def fitted(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def without_a_maximum(call, words):
    """The fit of data that have no maximum, at an ordinary peak, or ``None``
    where it is refused; and that either gives the reason."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            model = call()
        except NoFiniteMaximumError as refusal:
            assert words in str(refusal)
            return None
    kept = [str(w.message) for w in said if "local maximum" in str(w.message)]
    assert len(kept) == 1 and words in kept[0]
    assert model.maximum == "local maximum" and model.maximum_gap is None
    assert model.maximum_exists is False
    return model


def proven_gap(model):
    """The gap of a proven fit: its own, or on request, where the fit has more
    clusters than a proof is made for at every fit."""
    if model.maximum == "verified":
        return model.maximum_gap
    assert model.maximum == "not proven"
    assert len(model.cluster_ids) > _frailty_proof._AT_A_FIT[model.family]
    return check_shared(model).gap


def highest(model, rng, theta):
    """The highest log-likelihood from eight starts about the fit, with the
    parameters above 0 on their logs."""
    at = np.asarray(model.params, dtype=float).copy()
    if at[theta] == 0:
        at[theta] = 0.05
    positive = np.array(
        [bound[0] == 0 for bound in model._parameter_bounds()], dtype=bool
    )

    def natural(t):
        with np.errstate(all="ignore"):
            return np.where(positive, np.exp(t), t)

    def fun(t):
        with np.errstate(all="ignore"):
            out = model._neg_ll(natural(t))
        return out if np.isfinite(out) else 1e300

    base = np.where(positive, np.log(np.where(positive, at, 1.0)), at)
    best = np.inf
    for _ in range(8):
        start = base + rng.normal(size=at.size) * 0.4
        start[theta] = np.log(np.exp(rng.uniform(-5, 2)))
        res = minimize(
            fun, start, method="Nelder-Mead", options={"maxiter": 900}
        )
        best = min(best, res.fun)
    return -best


@pytest.mark.parametrize("family", FAMILIES)
def test_a_verified_fit_is_the_highest(family):
    rng = np.random.default_rng(20261228)
    said = set()
    for k, theta in enumerate((0.0, 0.3, 1.5, 0.0, 0.6)):
        G, late = int(rng.integers(5, 14)), k % 2 == 1
        d = fleet(rng, G, theta, late)
        dist = (CrowAMSAA, CoxLewis, Duane)[k % 3]
        more = {"tl": d["t"]} if late else {}
        model = fitted(
            lambda: (
                ProportionalIntensityNHPP.fit(
                    d["x"],
                    d["z"],
                    d["i"],
                    d["c"],
                    baseline=dist,
                    frailty=family,
                    **more,
                )
                if k > 2
                else dist.fit(d["x"], d["i"], d["c"], frailty=family, **more)
            )
        )
        assert 0 <= proven_gap(model) <= 1e-6
        assert highest(model, rng, 2) <= model.log_likelihood + 2e-6
        said.add(model.theta > 0)
        again = SharedFrailtyModel.from_dict(model.to_dict())
        assert again.maximum == model.maximum
        assert again.maximum_gap == model.maximum_gap
    assert said == {True, False}


def test_a_verified_fit_of_two_types_is_the_highest():
    rng = np.random.default_rng(20261229)
    for baseline, theta, late in (
        (CrowAMSAA, 0.8, False),
        (HPP, 0.0, False),
        (CrowAMSAA, 0.4, True),
        ({"a": CoxLewis, "b": HPP}, 1.5, False),
    ):
        d = fleet(rng, 10, theta, late, types=2)
        more = {"tl": d["t"]} if late else {}
        model = fitted(
            lambda: CauseSpecificFrailty.fit(
                d["x"], i=d["i"], c=d["c"], e=d["e"], baseline=baseline, **more
            )
        )
        assert model.maximum == "verified" and model.maximum_gap <= 1e-6
        best = highest(model, rng, len(model.params) - 1)
        assert best <= model.log_likelihood + 2e-6


@pytest.mark.parametrize("family", FAMILIES)
def test_systems_without_an_event_leave_a_maximum(family):
    """Many of them say that systems differ; the variance is finite."""
    x = [10.0, 25, 40, 60, 5, 60] + [60.0] * 12
    i = [1, 1, 1, 1, 2, 2, *range(3, 15)]
    c = [0, 0, 0, 1, 0, 1] + [1] * 12
    model = fitted(lambda: CrowAMSAA.fit(x, i, c, frailty=family))
    assert model.theta > 0 and 0 <= proven_gap(model) <= 1e-6


def test_a_shape_that_is_best_at_its_edge_is_refused():
    """Watched late, with every event soon after: the likelihood rises as the
    power law's shape goes to 0, which no law of the family reaches."""
    x = [10.5, 11, 12, 90, 10.2, 11, 95, 10.9, 80]
    i, c = [1, 1, 1, 1, 2, 2, 2, 3, 3], [0, 0, 0, 1, 0, 0, 1, 0, 1]
    late = {"tl": np.full(9, 10.0)}
    for family in FAMILIES:
        for dist in (CrowAMSAA, Duane):
            with pytest.raises(NoFiniteMaximumError, match="falls to 0.*Cox"):
                fitted(lambda: dist.fit(x, i, c, frailty=family, **late))
        model = fitted(lambda: CoxLewis.fit(x, i, c, frailty=family, **late))
        assert model.maximum == "verified"


@pytest.mark.parametrize("family", FAMILIES)
def test_a_shape_is_refused_only_where_a_search_goes_to_its_edge(family):
    rng = np.random.default_rng(20270103)
    law, said = _frailty_proof._LAWS[family], set()
    for _ in range(14):
        G = int(rng.integers(3, 12))
        start, end = rng.uniform(5, 30, G), rng.uniform(60, 100, G)
        b = rng.choice([-0.7, 0.4])
        n = rng.poisson(rng.gamma(1.0, 3.0, G))
        g = np.repeat(np.arange(G), n)
        if n.sum() < 3:
            continue
        lo, hi = start[g] ** b, end[g] ** b
        v = np.log((lo + rng.uniform(size=g.size) * (hi - lo)) ** (1 / b))
        windows = Windows(
            np.log(start),
            np.log(end),
            np.column_stack([np.ones(G), np.zeros(G)]),
            np.ones(G, dtype=int),
            np.arange(G),
        )
        h = Histories(np.array([n.sum(), v.sum()]), n, windows)
        whole = law(h, (1,))
        a = float(np.log(n.sum() / np.sum(np.log(end / start))))

        def fun(p):
            at = whole.h.at(np.array([p[:2]]))
            return -whole.value(at, np.array([[np.exp(p[2])]]))[0]

        found = min(
            (
                minimize(
                    fun,
                    [a, 0.3, theta],
                    method="Nelder-Mead",
                    bounds=[(-60, 60), (0, 20), (-12, 5)],
                    options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 2000},
                )
                for theta in (-4.0, -1.0, 1.0)
            ),
            key=lambda res: res.fun,
        )
        at_edge = bool(found.x[1] < 1e-5)
        with np.errstate(all="ignore"):
            none = proves_none(whole, np.array([a, 0.0]))
        # (never refused where there is one; nearly always where there is not)
        assert at_edge or not none
        said.add((at_edge, none))
    assert {(True, True), (False, False)} <= said


def test_a_spline_watched_from_0_is_proven():
    rng = np.random.default_rng(20270104)
    for family in (None, *FAMILIES):
        d = fleet(rng, 12, 0.5)
        model = fitted(
            lambda: ProportionalIntensityNHPP.fit(
                d["x"],
                d["z"],
                d["i"],
                d["c"],
                baseline=SplineNHPP(1),
                frailty=family,
            )
        )
        gap = model.maximum_gap if family is None else proven_gap(model)
        assert 0 <= gap <= 1e-6
        if family is not None:
            best = highest(model, rng, 3)
            assert best <= model.log_likelihood + 2e-6
    d = fleet(rng, 12, 0.5, late=True)
    model = fitted(
        lambda: ProportionalIntensityNHPP.fit(
            d["x"], d["z"], d["i"], d["c"], tl=d["t"], baseline=SplineNHPP(1)
        )
    )
    assert model.maximum != "verified"


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_a_cox_frailty_is_proven_on_request(family):
    """The likelihood with the jumps profiled out, over a grid of variances,
    is nowhere above a fit that is proven."""
    rng = np.random.default_rng(20261230)
    for k, theta in enumerate((0.0, 0.8, 0.3)):
        d = fleet(rng, 9, theta, types=1)
        x = np.ceil(d["x"]) + 0.5 * (d["c"] == 1) if k == 2 else d["x"]
        x = np.where(d["c"] == 1, x + 1.0, x)
        keep = np.r_[True, (x[1:] != x[:-1]) | (d["i"][1:] != d["i"][:-1])]
        rows = {key: d[key][keep] for key in "zic"}
        model = fitted(
            lambda: RecurrentCoxFrailty.fit(
                x[keep], rows["z"], i=rows["i"], c=rows["c"], family=family
            )
        )
        assert model.maximum == "not proven" and model.maximum_gap is None
        told = check_recurrent_cox_frailty(model)
        assert told.better is None and 0 <= told.gap <= 1e-6
        for other in np.geomspace(1e-3, 60.0, 12):
            at = fitted(
                lambda: RecurrentCoxFrailty.fit(
                    x[keep],
                    rows["z"],
                    i=rows["i"],
                    c=rows["c"],
                    family=family,
                    theta=other,
                )
            )
            assert at.maximum == "verified" and at.maximum_gap <= 1e-6
            assert -at._neg_ll <= -model._neg_ll + 2e-6
        again = type(at).from_dict(at.to_dict())
        assert again.maximum_gap == at.maximum_gap
        assert check_recurrent_cox_frailty(again).gap is None


def test_a_worse_cox_frailty_is_told_of_a_better():
    rng = np.random.default_rng(20261231)
    d = fleet(rng, 12, 0.8)
    model = fitted(
        lambda: RecurrentCoxFrailty.fit(d["x"], d["z"], i=d["i"], c=d["c"])
    )
    eta, beta = model._solution
    best = model.theta
    model.theta, model._solution = 1.4 * best, (eta, beta)
    told = check_recurrent_cox_frailty(model)
    assert told.gap is None
    # (the first it meets, at whatever variance: better than where it began)
    beta, theta = told.better
    at = fitted(
        lambda: RecurrentCoxFrailty.fit(
            d["x"], d["z"], i=d["i"], c=d["c"], theta=theta
        )
    )
    np.testing.assert_allclose(beta, at.beta, atol=1e-5)


def test_a_long_proof_is_left_for_a_request():
    rng = np.random.default_rng(20270101)
    for family, G in (("gamma", 210), ("lognormal", 60)):
        d = fleet(rng, G, 0.4)
        model = fitted(
            lambda: CrowAMSAA.fit(d["x"], d["i"], d["c"], frailty=family)
        )
        assert model.maximum == "not proven" and model.maximum_gap is None
        assert check_shared(model).gap <= 1e-6
    # One of no frailty is short, whatever the size
    d = fleet(rng, 210, 0.0)
    model = fitted(
        lambda: CrowAMSAA.fit(d["x"], d["i"], d["c"], frailty="lognormal")
    )
    if model.theta == 0 and model.maximum != "verified":
        assert check_shared(model).gap <= 1e-6
    d = fleet(rng, 10, 0.4, types=2)
    model = fitted(
        lambda: CauseSpecificFrailty.fit(
            d["x"], i=d["i"], c=d["c"], e=d["e"], baseline=CrowAMSAA
        )
    )
    assert model.maximum == "verified" and check_causes(model).gap <= 1e-6


def test_whether_there_is_a_maximum():
    rng = np.random.default_rng(20270102)
    d = fleet(rng, 9, 0.8, types=2)
    x, i, c = d["x"], d["i"], d["c"]
    site = {g: g // 3 for g in range(9)}
    for call in (
        lambda: CrowAMSAA.fit(x, i, c, frailty="gamma"),
        lambda: CoxLewis.fit(x, i, c, frailty="inverse_gaussian"),
        lambda: ProportionalIntensityNHPP.fit(
            x, d["z"], i, c, baseline=CrowAMSAA, frailty="lognormal"
        ),
        lambda: CrowAMSAA.fit(
            x, i, c, frailty="gamma", cluster=site, nested=True
        ),
        lambda: CauseSpecificFrailty.fit(
            x, i=i, c=c, e=d["e"], baseline={"a": HPP, "b": CrowAMSAA}
        ),
    ):
        model = fitted(call)
        model.maximum_gap = None  # (as if nothing had been proven of it)
        assert has_maximum(model)[0] is True
    cox = fitted(lambda: RecurrentCoxFrailty.fit(x, d["z"], i=i, c=c))
    assert cox_frailty_has_maximum(cox)[0] is True


def test_events_at_the_end_of_every_watch():
    """Each system watched to its one failure. The shape can run off with the
    variance: to a limit that the first of these is below everywhere with a
    gamma frailty, and the second is not."""
    i, short, enough = [1, 2, 3, 4], [10.0, 14, 30, 55], [10.0, 28, 30, 33]
    kept = without_a_maximum(
        lambda: CrowAMSAA.fit(short, i, frailty="gamma"), "rises to a limit"
    )
    assert kept.theta == 0
    none = without_a_maximum(
        lambda: CrowAMSAA.fit(
            [50, 60, 70], [1, 2, 3], [0, 0, 1], frailty="gamma"
        ),
        "rises to a limit",
    )
    assert none is None
    model = fitted(lambda: CrowAMSAA.fit(enough, i, frailty="gamma"))
    assert model.maximum == "verified"
    for family, known in (("lognormal", None), ("inverse_gaussian", True)):
        model = fitted(lambda: CrowAMSAA.fit(short, i, frailty=family))
        assert has_maximum(model)[0] is known
        assert (model.maximum == "verified") <= bool(known)


def test_ends_close_together_are_judged_as_any_others():
    """What rounding may take from the limit is taken on the safe side: the
    first of these has a point 2.0e-4 above its limit, and was refused. By how
    much a likelihood is above or below it does not change with the scale of
    the logs of the ends."""
    i = [1, 2, 3, 4]
    for spread in (1.0, 1e3, 1e5):
        ends = np.array([999.98531, 999.991873, 999.996296, 1000.0]) / 1000
        model = fitted(
            lambda: CrowAMSAA.fit(1000 * ends**spread, i, frailty="gamma")
        )
        assert model.maximum == "verified", spread
        # (below its limit by 9.0e-4 at the most)
        short = np.array([10.0, 14, 30, 55]) / 55
        kept = without_a_maximum(
            lambda: CrowAMSAA.fit(
                1000 * short ** (1 / spread), i, frailty="gamma"
            ),
            "rises to a limit",
        )
        assert kept.theta == 0


def test_a_limit_known_only_within_a_range_proves_nothing_inside_it():
    v, one = np.log([10.0, 14, 30, 55]) - np.log(55), np.ones(4)
    h = Histories(
        np.array([4.0, v.sum()]),
        one,
        Windows(
            np.full(4, -np.inf),
            v,
            np.column_stack([one, 0 * one]),
            np.ones(4, dtype=int),
            np.arange(4),
        ),
        at_end=True,
    )
    end = at_the_end(h)
    T = np.sum(v - v[0])
    limit = -4 * np.log(T / 4) - 4
    assert end.with_more().limit < limit < end.limit
    np.testing.assert_allclose(end.limit, limit, rtol=1e-11)


def test_ends_skewed_to_the_left_with_a_lognormal_frailty():
    """Next to the limit as the shape runs off, a Normal law of the logs of
    the ends, the likelihood is above it if they are skewed to the left and
    below it if to the right."""
    v = np.array([-3.0, -0.6, -0.2, 0.1, 0.4])
    for sign, known in ((1.0, True), (-1.0, None)):
        y = sign * v
        end = np.exp(y)
        model = fitted(
            lambda: CrowAMSAA.fit(end, np.arange(5), frailty="lognormal")
        )
        assert has_maximum(model)[0] is known
        family = _frailty_proof._LAWS["lognormal"](
            Histories(
                np.array([5.0, y.sum()]),
                np.ones(5),
                Windows(
                    np.full(5, -np.inf),
                    y,
                    np.column_stack([np.ones(5), np.zeros(5)]),
                    np.ones(5, dtype=int),
                    np.arange(5),
                ),
            )
        )
        limit = -5 * np.log(y.std() * np.sqrt(2 * np.pi)) - 2.5
        b = 8.0  # (the mean and the variance as those of the limit)
        theta = b**2 * y.var() - np.pi**2 / 6
        a = np.log(b) - b * y.mean() - np.euler_gamma
        at = family.h.at(np.array([[a, b]]))
        value = family.value(at, np.array([[theta]]))[0]
        predicted = -2 * 1.2020569031595942 / (6 * b**3 * y.std() ** 6)
        predicted *= np.sum((y - y.mean()) ** 3)
        np.testing.assert_allclose(value - limit, predicted, rtol=0.35)


def test_a_joint_frailty_with_every_terminal_event_seen():
    """Counts that differ more than Poisson counts about their regression on
    the log of the terminal age: enough for a maximum. Counts that do not:
    nothing is said."""
    end = np.exp([0.1, 0.4, 0.8, 1.1, 1.5, 1.9, 2.2, 2.6])
    for counts, known in (
        ([9, 1, 8, 0, 6, 1, 3, 0], True),
        # (more too, but the other way out is not ruled out)
        ([0, 0, 1, 2, 2, 9, 3, 14], None),
        ([1, 2, 2, 3, 3, 4, 5, 6], None),
    ):
        x = [
            np.r_[e * np.arange(1, n + 1) / (n + 1), e]
            for n, e in zip(counts, end)
        ]
        model = fitted(
            lambda: JointFrailty.fit(
                np.concatenate(x),
                i=np.repeat(np.arange(8), np.array(counts) + 1),
                c=np.concatenate([np.r_[np.zeros(n), 1] for n in counts]),
                terminal={k: 1 for k in range(8)},
                family="lognormal",
            )
        )
        assert joint_has_maximum(model)[0] is known, joint_has_maximum(model)


def test_an_end_of_the_nested_model_does_not_stop_it():
    """With a variance for each item alone the likelihood rises as the shape
    and the variance run off. The nested fit starts from there all the same."""
    model = fitted(
        lambda: CrowAMSAA.fit(
            [10.0, 14, 30, 55],
            [1, 2, 3, 4],
            frailty="gamma",
            cluster={1: 1, 2: 1, 3: 2, 4: 2},
            nested=True,
        )
    )
    np.testing.assert_allclose(model.log_likelihood, -15.6437242, atol=1e-6)


@pytest.mark.parametrize(
    "dist, end, c",
    [
        (CrowAMSAA, [50, 60], [0, 0]),
        (CrowAMSAA, [14.8, 27.5], [0, 0]),
        (CrowAMSAA, [12.8, 50.6], [0, 0]),
        (CrowAMSAA, [36.4, 29.5, 14.1, 27, 38, 21.6], [0, 0, 1, 0, 0, 1]),
        (CoxLewis, [29.6, 5.5, 23], [0, 1, 0]),
    ],
)
def test_a_fit_does_not_follow_a_likelihood_to_its_limit(dist, end, c):
    """Each system watched to its one event, or to none: with a gamma frailty
    the likelihood rises to a limit as the shape and the variance run off. A
    search from a large variance goes on to a shape of thousands."""
    kept = without_a_maximum(
        lambda: dist.fit(end, np.arange(len(end)), c, frailty="gamma"),
        "rises to a limit",
    )
    assert kept.theta == 0


@pytest.mark.parametrize("exists", [False, True])
@pytest.mark.parametrize("types", [1, 2])
def test_a_proof_moves_a_fit_only_where_there_is_a_maximum(
    monkeypatch, exists, types
):
    """A better point from the proof is taken where the data are proven to have
    a maximum. Where they are not, only if the fit there is proven in turn."""
    d = fleet(np.random.default_rng(20270121), 8, 1.0, types=types)
    engine = _cause_frailty_engine if types == 2 else shared_frailty
    name = "prove_causes" if types == 2 else "prove_shared"
    asked = []

    def told(*args, **kwargs):
        # (a better point the first time, and no proof after)
        asked.append(1)
        if len(asked) > 1:
            return Verdict(None, None, "not proven")
        return Verdict(None, (better, float(theta)), "", 1, exists)

    def fit():
        if types == 2:
            return fitted(
                lambda: CauseSpecificFrailty.fit(
                    d["x"], i=d["i"], c=d["c"], e=d["e"], baseline=CrowAMSAA
                )
            )
        return fitted(
            lambda: CrowAMSAA.fit(d["x"], d["i"], d["c"], frailty="gamma")
        )

    best = fit()
    better, theta = np.array(best.params, dtype=float), best.theta
    # Once it is asked, the search goes on to a point that seems far higher
    search, judged = engine.minimise, getattr(engine, "judge_search", None)

    def onward(function, start, *args, **kwargs):
        found = search(function, start, *args, **kwargs)
        if asked:
            found.x, found.fun = found.x + 0.05, found.fun - 1.0
        return found

    def as_it_is(function, found, *args):
        verdict = judged(function, found, *args)
        return verdict._replace(res=found) if asked else verdict

    monkeypatch.setattr(engine, "minimise", onward)
    monkeypatch.setattr(engine, name, told)
    if types == 2:
        monkeypatch.setattr(engine, "judge_search", as_it_is)
    model = fit()
    assert len(asked) > 1
    apart = np.max(np.abs(np.asarray(model.params) / better - 1))
    assert (apart > 1e-2) if exists else (apart < 1e-6)
    assert model.maximum != "verified"


def test_without_a_maximum_an_ordinary_peak_is_kept():
    """Every event at the end of its system's watch, two or more in some: the
    likelihood has no bound. Where it has a peak on the way there that is the
    fit, with the reason in a warning; it is refused only where it has none."""
    end = [84.4, 79.4, 63.9, 48.1, 99.1, 93.2, 68.8, 88.4, 71.6]
    counts = [2, 1, 1, 1, 2, 1, 1, 2, 1]
    x = np.repeat(end, np.array(counts) + 1)
    i = np.repeat(np.arange(9), np.array(counts) + 1)
    c = np.concatenate([[0] * n + [1] for n in counts])
    plain = fitted(lambda: CrowAMSAA.fit(x, i, c))
    for family in ("gamma", "lognormal"):
        with pytest.warns(UserWarning, match="A local maximum: .*very end"):
            model = CrowAMSAA.fit(x, i, c, frailty=family)
        assert model.maximum == "local maximum" and model.maximum_gap is None
        assert model.theta < 5 and np.all(model.params[:2] < 200)
        assert model.log_likelihood >= plain.log_likelihood - 1e-6
        assert has_maximum(model)[0] is False
    with pytest.warns(UserWarning, match="A local maximum: The nested"):
        nested = CrowAMSAA.fit(
            x,
            i,
            c,
            frailty="gamma",
            cluster={k: k // 3 for k in range(9)},
            nested=True,
        )
    assert nested.maximum == "local maximum"
    assert nested.log_likelihood >= plain.log_likelihood - 1e-6
    again = SharedFrailtyModel.from_dict(model.to_dict())
    assert again.maximum == "local maximum"


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_a_kept_peak_is_one_of_the_models_own_likelihood(family):
    """Over seeded data with every event at an end: what is kept is higher
    than all about it; what is refused rises along the variance."""
    rng, said = np.random.default_rng(20270122), []
    for _ in range(12):
        G = int(rng.integers(4, 12))
        end, counts = np.round(rng.uniform(40, 100, G), 1), rng.poisson(1.2, G)
        counts[0] = 2
        x = np.repeat(end, counts + 1)
        i = np.repeat(np.arange(G), counts + 1)
        c = np.concatenate([[0] * n + [1] for n in counts])
        try:
            model = fitted(lambda: CrowAMSAA.fit(x, i, c, frailty=family))
        except NoFiniteMaximumError as refusal:
            assert "very end" in str(refusal)
            said.append(False)
            continue
        said.append(True)
        assert model.maximum == "local maximum"
        at = np.asarray(model.params, dtype=float)
        for step in rng.normal(size=(40, 3)) * 0.02:
            near = at * np.exp(step)
            near[2] = at[2] * np.exp(step[2]) if at[2] else abs(step[2])
            assert -model._neg_ll(near) <= model.log_likelihood + 1e-9
    assert set(said) == {True, False}


# What the data need for a maximum: for each, a sample with just enough and
# one just short of it


@pytest.mark.parametrize("dist", [CrowAMSAA, Duane, CoxLewis])
def test_needs_an_event_before_the_end_of_its_watch(dist):
    """Two failures at the end of each system's watch, and nothing else: no
    maximum, though the ends differ. One of them any earlier, and there is."""
    i, c = [1, 1, 2, 2, 3], [0, 0, 0, 0, 1]
    for family in ("gamma", "lognormal"):
        with pytest.raises(NoFiniteMaximumError, match="very end.*cluster"):
            fitted(lambda: dist.fit([10, 10, 14, 14, 9], i, c, frailty=family))
        model = fitted(
            lambda: dist.fit([4, 10, 14, 14, 9], i, c, frailty=family)
        )
        assert model.maximum == "verified"
    # An inverse Gaussian frailty needs no more than the process itself
    model = fitted(
        lambda: dist.fit([10, 10, 14, 14, 9], i, c, frailty="inverse_gaussian")
    )
    assert has_maximum(model)[0] is not False


@pytest.mark.parametrize("family", [*FAMILIES, "positive_stable"])
@pytest.mark.parametrize("dist", [CrowAMSAA, CoxLewis])
def test_every_event_at_the_end_of_all_that_was_watched(dist, family):
    """No maximum with any frailty, as there is none without."""
    with pytest.raises(NoFiniteMaximumError, match="very end"):
        fitted(
            lambda: dist.fit(
                [14, 14, 14, 9], [1, 1, 2, 3], [0, 0, 0, 1], frailty=family
            )
        )
    with pytest.raises(NoFiniteMaximumError, match="very end of all"):
        fitted(
            lambda: dist.fit([14, 14, 9], [1, 2, 3], [0, 0, 1], frailty=family)
        )


@pytest.mark.parametrize("law", ["gamma", "lognormal"])
def test_events_tied_at_the_end_have_no_bound(law):
    """The likelihood itself, along the way that its refusal names."""
    v, n = np.log([10.0, 14.0, 9.0]), np.array([2.0, 2.0, 0.0])
    windows = Windows(
        np.full(3, -np.inf),
        v,
        np.column_stack([np.ones(3), np.zeros(3)]),
        np.ones(3, dtype=int),
        np.arange(3),
    )
    family = _frailty_proof._LAWS[law](
        Histories(np.array([4.0, n @ v]), n, windows)
    )
    b = 30.0 * 3.0 ** np.arange(3)  # (as far as e^(b v) goes in a float)
    theta = b if law == "gamma" else b**2
    phi = np.column_stack([-b * v.min(), b])
    value = [
        family.value(family.h.at(at[None]), np.array([[t]]))[0]
        for at, t in zip(phi, theta)
    ]
    # Two clusters of two events: 2 log b, near enough
    np.testing.assert_allclose(np.diff(value), 2 * np.log(3.0), rtol=0.05)


def one_to_a_cluster(rng, late, covariate, twins):
    """Clusters with one failure at most, each at the end of its watch."""
    G = int(rng.integers(5, 13))
    end = np.exp(rng.normal(size=G)) + 1.0
    failed = rng.uniform(size=G) < 0.6
    failed[:2] = True
    z = np.where(np.arange(G) % 2 == 0, 1.0, 0.0) * covariate
    start = rng.uniform(0.1, 0.9, G) * late
    items = np.repeat(np.arange(G), 1 + (np.arange(G) % 3 == 0) * twins)
    first = np.r_[True, np.diff(items) > 0]
    return {
        "x": end[items],
        "i": np.arange(items.size),
        "c": np.where(failed[items] & first, 0, 1),
        "tl": start[items],
        "z": z[items],
        "cluster": dict(enumerate(items.tolist())),
    }


def limit_at_the_end(d, log_age):
    """The limit of ``AtTheEnd``, by a search of its exponential law."""
    v = np.log(d["x"]) if log_age else d["x"]
    g = np.array([d["cluster"][i] for i in d["i"]])
    first = np.r_[True, np.diff(g) > 0]
    count = np.bincount(g)
    v, z, e = v[first], d["z"][first], d["c"][first] == 0
    m = e.sum()
    slopes = [0.0]
    if z.any():
        # (piecewise linear: the least is where two of the ends are level)
        apart = v[:, None] - v[None]
        slopes = np.unique(apart[(z == 0) & e][:, (z == 1) & e])
        slopes = np.r_[slopes, np.unique(apart[z == 0][:, z == 1])]
    T = min(
        np.clip(s - s[e].min(), 0, None).sum()
        for s in (v + slope * z for slope in slopes)
    )
    if T < 1e-9:
        return np.inf
    return -m * np.log(T / m) - m - np.log(count[e]).sum()


@pytest.mark.parametrize("dist", [CrowAMSAA, CoxLewis])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("twins", [False, True])
def test_one_event_to_a_cluster_at_its_end(dist, late, covariate, twins):
    """There is a best answer if and only if some point reaches the limit:
    searched for here in the likelihood written out."""
    log_age = dist is CrowAMSAA
    rng = np.random.default_rng([20270103, log_age, late, covariate, twins])
    told = []
    for _ in range(4):
        d = one_to_a_cluster(rng, late, covariate, twins)
        limit = limit_at_the_end(d, log_age)
        g = np.array([d["cluster"][i] for i in d["i"]])
        event, n = d["c"] == 0, np.bincount(
            g[d["c"] == 0], minlength=g[-1] + 1
        )
        with np.errstate(divide="ignore"):
            v, w = (np.log(a) if log_age else a for a in (d["x"], d["tl"]))

        def lower(p):
            b = np.exp(p[1]) if log_age else p[1]
            theta = np.exp(min(p[2], 50.0))
            with np.errstate(all="ignore"):
                part = np.exp(p[0] + b * v) * -np.expm1(b * (w - v)) / b
                A = np.bincount(g, np.exp(p[3] * d["z"]) * part)
                out = np.sum((p[0] + b * v + p[3] * d["z"])[event])
                out -= np.sum((n + 1 / theta) * np.log1p(theta * A))
            return -out if np.isfinite(out) else 1e10

        lowest = v[event].min()
        found = -min(
            minimize(
                lower,
                [-b * lowest, np.log(b) if log_age else b, np.log(t), 0.0],
                method="Nelder-Mead",
                options={"maxiter": 3000, "maxfev": 3000, "fatol": 1e-10},
            ).fun
            for b in (1.0, 4.0)
            for t in (0.05, 3.0)
        )

        def fit():
            data = {k: d[k] for k in ("x", "i", "c", "tl", "cluster")}
            if covariate:
                return ProportionalIntensityNHPP.fit(
                    Z=d["z"][:, None], baseline=dist, frailty="gamma", **data
                )
            return dist.fit(frailty="gamma", **data)

        try:
            model = fitted(fit)
        except NoFiniteMaximumError as refusal:
            # (no limit, 0 to its power, where a direction has none at any
            # variance; and a power law watched late has another way out)
            assert found < limit or "falls to 0" in str(refusal)
            told.append(False)
            continue
        told.append(model.maximum)
        if model.maximum == "local maximum":
            # (an ordinary peak, kept where no point reaches the limit)
            assert found < limit or late
        if model.maximum == "verified":
            assert found > limit
            # (a rate per unit of age, not of its log)
            unit = v[event].sum() if log_age else 0.0
            assert model.log_likelihood >= found - unit - 1e-5
    assert "not proven" not in told and "unverified" not in told


def test_a_cox_frailty_needs_an_event_in_each_group():
    x = [2.0, 4, 9, 3, 9, 5, 7, 9, 9, 6]
    i, Z = [1, 1, 1, 2, 2, 3, 3, 3, 4, 5], [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    for c, enough in (
        ([0, 0, 1, 0, 1, 0, 0, 1, 1, 1], False),
        ([0, 0, 1, 0, 1, 0, 0, 1, 1, 0], True),
    ):
        if not enough:
            with pytest.raises(NoFiniteMaximumError):
                RecurrentCoxFrailty.fit(x, Z, i=i, c=c)
            continue
        model = fitted(lambda: RecurrentCoxFrailty.fit(x, Z, i=i, c=c))
        assert cox_frailty_has_maximum(model)[0] is True
        assert check_recurrent_cox_frailty(model).gap <= 1e-6


def test_a_peak_away_from_no_frailty_is_found_at_the_limits_edge():
    """Two systems, each watched to its one failure. The likelihood is as high
    at an endless variance as without a frailty, and higher in between."""
    model = fitted(
        lambda: CrowAMSAA.fit([10, 14], [1, 2], frailty="inverse_gaussian")
    )
    assert model.theta > 1 and model.maximum == "verified"
