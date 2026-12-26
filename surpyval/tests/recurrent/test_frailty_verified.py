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


def test_events_at_the_end_of_every_watch_are_not_known_to_have_one():
    """Each system watched to its one failure: the shape can run off with the
    variance."""
    x, i = [10.0, 14.0, 30.0, 55.0], [1, 2, 3, 4]
    for family, known in (
        ("gamma", None),
        ("lognormal", None),
        ("inverse_gaussian", True),
    ):
        model = fitted(lambda: CrowAMSAA.fit(x, i, frailty=family))
        assert has_maximum(model)[0] is known
        assert (model.maximum == "verified") <= bool(known)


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
    "dist, end, c, height",
    [
        (CrowAMSAA, [50, 60], [0, 0], -6.0388),
        (CrowAMSAA, [14.8, 27.5], [0, 0], -6.4878),
        (CrowAMSAA, [12.8, 50.6], [0, 0], -8.5460),
        (
            CrowAMSAA,
            [36.4, 29.5, 14.1, 27, 38, 21.6],
            [0, 0, 1, 0, 0, 1],
            None,
        ),
        (CoxLewis, [29.6, 5.5, 23], [0, 1, 0], -5.2107),
    ],
)
def test_a_fit_is_not_led_along_a_likelihood_that_only_rises(
    dist, end, c, height
):
    """Each system watched to its one event, or to none. With a gamma frailty
    the likelihood rises to a limit as the shape and the variance run off. A
    fit without a frailty was the search's answer; the proof looked for a
    better one at large variances, and the search went on from there to a
    shape of thousands without a word. It is that answer, or a refusal."""
    try:
        with pytest.warns(UserWarning, match="boundary 0"):
            model = dist.fit(end, np.arange(len(end)), c, frailty="gamma")
    except NoFiniteMaximumError:
        return
    assert model.theta == 0 and model.maximum == "not proven"
    if height is not None:
        assert model.log_likelihood == pytest.approx(height, abs=1e-4)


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
