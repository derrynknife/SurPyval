"""The climb along the edge of a likelihood region (``_edge_climb``), and the
discrete-time likelihood-ratio bounds that take it before their search."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import DiscreteTimeMultiState
from surpyval.univariate import _edge_climb
from surpyval.univariate._edge_climb import Region, climb, highest, onto_edge

A = np.array([[2.0, 0.3, 0.0], [0.3, 1.0, -0.2], [0.0, -0.2, 0.5]])
TOP = np.array([1.0, -2.0, 0.5])
CRIT = 3.0


def _ellipsoid():
    """ll = -(b - TOP)' A (b - TOP) / 2: the region is an ellipsoid."""
    return Region(
        lambda b: -0.5 * float((b - TOP) @ A @ (b - TOP)),
        lambda b: (-A @ (b - TOP), A),
        TOP,
        CRIT,
    )


def _linear(a):
    flat = np.zeros((a.size, a.size))
    return lambda b: (float(a @ b), a, flat)


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_a_linear_function_has_the_ellipsoids_own_end(side):
    a = np.array([0.4, -1.0, 2.0])
    exact = a @ TOP + side * np.sqrt(CRIT * (a @ np.linalg.solve(A, a)))
    for start in (TOP + a, TOP - a, TOP + np.array([1e-3, 0.0, 5.0])):
        value, at = climb(_ellipsoid(), _linear(a), side, start)
        assert value == pytest.approx(exact, rel=1e-12)
        assert a @ at == pytest.approx(exact, rel=1e-8)


def test_the_farthest_of_two_ends_is_kept():
    """A function with a top at each end of the first axis, one of them
    higher: a climb finds the one on its side, and both starts the
    higher."""

    def g(b):
        u = b[0] - TOP[0]
        slope = np.array([2 * u + 0.1, 0.0, 0.0])
        bend = np.zeros((3, 3))
        bend[0, 0] = 2.0
        return u**2 + 0.1 * u, slope, bend

    far = np.sqrt(CRIT * np.linalg.inv(A)[0, 0])
    left, right = TOP - [0.5, 0, 0], TOP + [0.5, 0, 0]
    low = climb(_ellipsoid(), g, 1.0, left)[0]
    assert low == pytest.approx(far**2 - 0.1 * far, rel=1e-10)
    top = far**2 + 0.1 * far
    for starts in ([left, right], [right, left], [right, right]):
        assert highest(_ellipsoid(), g, 1.0, starts)[0] == pytest.approx(
            top, rel=1e-10
        )


def test_a_ray_that_stays_in_the_region_has_no_answer():
    region = Region(
        lambda b: -float(np.exp(-b[0]) + 0.5 * b[1] ** 2),
        lambda b: (
            np.array([np.exp(-b[0]), -b[1]]),
            np.diag([np.exp(-b[0]), 1.0]),
        ),
        np.array([30.0, 0.0]),
        1.0,
    )
    assert onto_edge(region, np.array([31.0, 0.0])) is None
    a = _linear(np.array([1.0, 0.0]))
    assert climb(region, a, 1.0, np.array([31.0, 0.0])) is None
    value, _ = climb(region, a, -1.0, np.array([29.0, 0.0]))
    assert value == pytest.approx(np.log(2.0), rel=1e-9)


def _data():
    x = [3, 5, 2, 6, 4, 6, 1, 6, 3, 6, 5, 2, 4, 5, 1, 3]
    e = list("abab") + ["a", None, "b", None, "a", None, "a", "b", "a", "b"]
    e += ["b", None]
    z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]
    c = [0 if v is not None else 1 for v in e]
    return np.array(x), np.array(z, float)[:, None], e, c


def _models():
    x, z, e, c = _data()
    for link in ("cloglog", "logit", "probit"):
        for baseline in ("free", "constant", "log"):
            yield (
                f"{link}, {baseline}",
                lambda link=link, baseline=baseline: (
                    sp.DiscreteTimeRegression.fit(
                        x, z, c, link=link, baseline=baseline
                    )
                ),
            )
            if link != "probit":
                yield (
                    f"causes, {link}, {baseline}",
                    lambda link=link, baseline=baseline: (
                        sp.DiscreteTimeCompetingRisks.fit(
                            x, z, e, link=link, baseline=baseline
                        )
                    ),
                )
    stays = dict(
        x=[2, 6, 3, 4, 5, 7, 6, 4, 5, 2, 7],
        Z=None,
        e=["ill", "dead", "ill", None, "dead", None, "dead"]
        + ["ill", None, "dead", None],
        state=["healthy", "ill", "healthy", "ill", "healthy", "healthy"]
        + ["healthy", "healthy", "ill", "healthy", "healthy"],
        tl=[0, 2, 0, 3, 0, 0, 0, 0, 4, 0, 0],
        i=[1, 1, 2, 2, 3, 4, 5, 6, 6, 7, 8],
    )
    for link in ("cloglog", "logit"):
        yield (
            f"states, {link}",
            lambda link=link: DiscreteTimeMultiState.fit(
                **stays, link=link, baseline="constant"
            ),
        )


def _asked(model, **options):
    """Bounds of every kind that the model has."""
    kind = type(model).__name__
    options = {"method": "lr", **options}
    out = [model.param_cb(model.parameter_names[-1], **options)]
    if kind == "DiscreteTimeRegressionModel":
        out += [model.cb([1, 3, 5], [z], on="sf", **options) for z in (0, 1)]
    elif kind == "DiscreteTimeCompetingRisksModel":
        for z in (0, 1):
            out += [
                model.cb([2, 5], [z], event="a", on="cif", **options),
                model.cb([5], [z], on="sf", **options),
                model.cb([5], [z], event="b", on="hf", **options),
                model.iif_cb([4], [z], event="a", **options),
            ]
    else:
        for name in (
            "cb",
            "length_of_stay_cb",
            "probability_of_reaching_cb",
        ):
            out.append(getattr(model, name)([3, 6], None, "ill", **options))
    return np.concatenate([np.ravel(v) for v in out])


MODELS = dict(_models())


@pytest.mark.parametrize("name", MODELS)
def test_the_climb_and_the_search_agree(name, monkeypatch):
    """The bounds, and what is warned of, are those of the search that
    holds the function at one value after another."""
    model = MODELS[name]()
    climbs, whole = [], _edge_climb.highest

    def counted(*args):
        climbs.append(whole(*args))
        return climbs[-1]

    def all_of():
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            values = _asked(model)
        return values, sorted(str(w.message) for w in said)

    monkeypatch.setattr(_edge_climb, "highest", counted)
    found, said = all_of()
    monkeypatch.setattr(_edge_climb, "highest", lambda *args: None)
    searched, warned = all_of()
    assert found == pytest.approx(searched, rel=1e-9, abs=1e-12, nan_ok=True)
    assert said == warned
    # (nearly all of them were climbed to)
    assert climbs
    assert np.mean([end is None for end in climbs]) < 0.1


@pytest.mark.parametrize("name", MODELS)
def test_one_side_is_the_two_sided_bounds_end(name):
    model = MODELS[name]()
    both = _asked(model, alpha_ci=0.1).reshape(-1, 2)
    for k, bound in enumerate(("lower", "upper")):
        one = _asked(model, alpha_ci=0.05, bound=bound)
        assert one == pytest.approx(both[:, k], rel=1e-9, abs=1e-12)


def test_an_end_holds_by_its_definition():
    """The end of a cumulative incidence: the least deviance of the
    members that have it is the critical value, by an optimiser that knows
    nothing of the climb."""
    from scipy.optimize import minimize
    from scipy.stats import chi2

    x, z, e, _ = _data()
    model = sp.DiscreteTimeCompetingRisks.fit(x, z, e, baseline="constant")
    design, top = model._design, model._bs
    ll = design.log_likelihood(top, "cloglog")

    def cif(b):
        # constant hazards at z = 1: a's share of the lives failed by 5
        eta = model._T @ b
        a, b_ = np.exp([eta[0] + eta[1], eta[2] + eta[3]])
        return -np.expm1(-5 * (a + b_)) * a / (a + b_)

    assert cif(top) == pytest.approx(float(model.cif(5, [1], "a")), rel=1e-9)
    lo, hi = model.cb(5, [1], event="a", method="lr").ravel()
    for end in (lo, hi):
        held = minimize(
            lambda b: 2 * (ll - design.log_likelihood(b, "cloglog")),
            top,
            constraints={"type": "eq", "fun": lambda b, end=end: cif(b) - end},
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 500},
        )
        assert held.fun == pytest.approx(chi2.ppf(0.95, 1), abs=1e-5)
