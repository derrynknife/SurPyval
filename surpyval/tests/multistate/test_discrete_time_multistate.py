"""The discrete-time multi-state model (``DiscreteTimeMultiState``)
against models it reduces to, a likelihood written out by hand, paths
enumerated one by one, a constrained maximisation by another optimiser and
data simulated from a known truth."""

import itertools
import pickle
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval
from surpyval import DiscreteTimeCompetingRisks, SurpyvalData
from surpyval._bootstrap import bootstrap_draws
from surpyval.multistate import (
    DiscreteTimeMultiState,
    MultiState,
    TransitionMatrix,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

STATES = ("w", "d", "f")
TM = TransitionMatrix(
    [("w", "d"), ("w", "f"), ("d", "w"), ("d", "f")], states=STATES
)
MOVES = [((0, 1), (0, 2)), ((1, 0), (1, 2))]
# alpha and beta of w -> d, w -> f, d -> w, d -> f
ALPHA = np.array([-2.2, -3.0, -1.8, -1.6])
BETA = np.array([0.5, 0.3, -0.4, 0.6])


def simulate(units, seed, last=12, late=True):
    """Units in an illness-death chain with a way back, one covariate,
    some entering late or in ``d``, some censored: the grouped
    proportional-hazards chances written out here."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(units):
        z = float(rng.integers(0, 3)) / 2.0
        entry = int(rng.integers(0, 3)) if late else 0
        g = 0 if not late or rng.random() < 0.8 else 1
        since = entry
        for k in range(entry + 1, last + 1):
            rate = np.exp(ALPHA + BETA * z)[2 * g : 2 * g + 2]
            if rng.random() < -np.expm1(-rate.sum()):
                h = MOVES[g][int(rng.random() * rate.sum() > rate[0])][1]
                rows.append((k, z, STATES[h], STATES[g], since, i))
                g, since = h, k
                if h == 2:
                    break
            elif rng.random() < 0.04:
                rows.append((k, z, None, STATES[g], since, i))
                break
        else:
            if since < last:
                rows.append((last, z, None, STATES[g], since, i))
    x, z, e, state, tl, i = zip(*rows)
    return {
        "x": np.array(x, dtype=float),
        "Z": np.array(z)[:, None],
        "e": np.array(e, dtype=object),
        "state": np.array(state, dtype=object),
        "tl": np.array(tl, dtype=float),
        "i": np.array(i),
        "transitions": TM,
    }


@pytest.fixture(scope="module")
def data():
    return simulate(150, 11)


@pytest.fixture(scope="module")
def constant(data):
    return DiscreteTimeMultiState.fit(**data, baseline="constant")


def without(d, *names):
    return {k: v for k, v in d.items() if k not in names}


# -- what it reduces to ------------------------------------------------------


def test_without_covariates_it_is_the_aalen_johansen_estimate(data):
    model = DiscreteTimeMultiState.fit(**{**data, "Z": None})
    aj = MultiState.fit(**without(data, "Z"))
    x = np.arange(0.0, 13.0)
    for s in (None, 0, 3):
        np.testing.assert_allclose(
            model.transition_probabilities(x, None, s),
            aj.transition_probabilities(x, s),
            atol=1e-14,
        )
    for state in STATES:
        np.testing.assert_allclose(
            model.occupancy(x, None, state),
            aj.occupancy(x, state),
            atol=1e-14,
        )
        # the multinomial information gives Greenwood's variance
        np.testing.assert_allclose(
            model.occupancy_se(x, None, state, from_state="w"),
            aj.occupancy_se(x, state, from_state="w", variance="greenwood"),
            atol=1e-12,
        )
    for a, b in TM.transitions:
        np.testing.assert_allclose(
            model.cumulative_hazard(x, None, a, b),
            aj.cumulative_hazard(x, a, b),
            atol=1e-14,
        )


def test_the_matrices_are_products_of_the_observed_proportions(data):
    model = DiscreteTimeMultiState.fit(**{**data, "Z": None})
    P = np.eye(3)
    for k in range(1, 13):
        M = np.eye(3)
        for a, s in enumerate(STATES[:2]):
            risk = (data["state"] == s) & (data["tl"] < k) & (data["x"] >= k)
            for b, to in enumerate(STATES):
                moved = risk & (data["x"] == k) & (data["e"] == to)
                if risk.any() and a != b:
                    M[a, b] = moved.sum() / risk.sum()
                    M[a, a] -= M[a, b]
        P = P @ M
        np.testing.assert_allclose(
            model.transition_probabilities(k, None), P, atol=1e-13
        )


@pytest.mark.parametrize("link", ["cloglog", "logit"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_one_origin_is_the_competing_risks_regression(link, baseline, clock):
    rng = np.random.default_rng(5)
    N = 80
    Z = rng.normal(size=(N, 2)).round(2)
    x = rng.integers(1, 7, N).astype(float)
    e = np.array(["a", "b", None], dtype=object)[rng.integers(0, 3, N)]
    n = rng.integers(1, 3, N)
    options = {"link": link, "baseline": baseline}
    model = DiscreteTimeMultiState.fit(
        x, Z, e, ["on"] * N, n=n, clock=clock, **options
    )
    cr = DiscreteTimeCompetingRisks.fit(x, Z, e, n=n, **options)
    np.testing.assert_allclose(model.params, cr.params, atol=1e-12)
    np.testing.assert_allclose(model.covariance(), cr.covariance(), atol=1e-12)
    assert model.log_likelihood == pytest.approx(cr.log_likelihood)
    assert model.bic() == pytest.approx(cr.bic())
    q, z = [1.0, 3.0, 5.0], [[0.4, -0.2]]
    for event in ("a", "b"):
        F = cr.cif(q, z, event)
        np.testing.assert_allclose(model.occupancy(q, z, event), F, atol=1e-13)
        np.testing.assert_allclose(
            model.probability_of_reaching(q, z, event), F, atol=1e-13
        )
        np.testing.assert_allclose(
            model.cb(3, z, event, method="lr"),
            cr.cb(3, z, event, method="lr"),
            atol=1e-8,
        )
        # the engine's Wald bound is on the logit: its standard error
        lo, hi = cr.cb(3, z, event)
        half = (np.log(hi / (1 - hi)) - np.log(lo / (1 - lo))) / 2
        F3 = cr.cif(3, z, event)
        np.testing.assert_allclose(
            model.occupancy_se(3, z, event),
            half / stats.norm.ppf(0.975) * F3 * (1 - F3),
            rtol=1e-8,
        )
    np.testing.assert_allclose(
        model.occupancy(q, z, "on"), cr.sf(q, z), atol=1e-13
    )
    for method in ("bootstrap", "bca"):
        ours, theirs = (
            m.cb(3, z, "a", method=method, n_boot=60, random_state=1)
            for m in (model, cr)
        )
        # (the engine interpolates its percentiles on the logit)
        np.testing.assert_allclose(ours, theirs, atol=5e-3)


def test_a_constant_baseline_is_one_model_on_both_clocks(data, constant):
    reset = DiscreteTimeMultiState.fit(
        **data, baseline="constant", clock="reset"
    )
    np.testing.assert_allclose(reset.params, constant.params, atol=1e-9)
    np.testing.assert_allclose(
        reset.transition_probabilities([3, 9], [1.0]),
        constant.transition_probabilities([3, 9], [1.0]),
        atol=1e-10,
    )


# -- the likelihood by hand --------------------------------------------------


def chances(theta, z, k, link, baseline):
    """The chances of the four moves on count ``k``, from the definition;
    ``theta`` each move's alpha (gamma) and beta in turn."""
    theta = np.asarray(theta).reshape(4, -1)
    eta = theta[:, 0] + theta[:, -1] * z
    if baseline == "log":
        eta = eta + theta[:, 1] * np.log(k)
    r = np.exp(eta).reshape(2, 2)
    total = r.sum(axis=1, keepdims=True)
    if link == "logit":
        return r / (1.0 + total)
    return r / total * -np.expm1(-total)


def by_hand(theta, d, link, baseline, clock):
    """The log-likelihood: every count of every stay."""
    out = 0.0
    for x, z, e, s, tl in zip(d["x"], d["Z"][:, 0], d["e"], d["state"],
                              d["tl"]):  # fmt: skip
        g = STATES.index(s)
        for k in range(int(tl) + 1, int(x) + 1):
            on = k if clock == "forward" else k - tl
            h = chances(theta, z, on, link, baseline)[g]
            if k < x or e is None:
                out += np.log1p(-h.sum())
            else:
                into = [b for _, b in MOVES[g]].index(STATES.index(e))
                out += np.log(h[into])
    return out


ORDER = [
    f"{a} -> {b}: "
    for a, b in (("w", "d"), ("w", "f"), ("d", "w"), ("d", "f"))
]


def in_order(model, baseline):
    own = ["alpha"] + ["gamma"] * (baseline == "log") + ["z0"]
    where = [
        model.parameter_names.index(move + name)
        for move in ORDER
        for name in own
    ]
    return where


@pytest.mark.parametrize(
    "link, baseline, clock",
    [
        ("cloglog", "constant", "forward"),
        ("logit", "log", "forward"),
        ("cloglog", "log", "reset"),
    ],
)
def test_the_fit_maximises_the_likelihood_written_out(link, baseline, clock):
    d = simulate(60, 3)
    model = DiscreteTimeMultiState.fit(
        **d, link=link, baseline=baseline, clock=clock
    )
    theta = model.params[in_order(model, baseline)]

    def ll(t):
        return by_hand(t, d, link, baseline, clock)

    assert model.log_likelihood == pytest.approx(ll(theta), abs=1e-9)
    h = 1e-4
    eye = np.eye(theta.size)
    score = [(ll(theta + h * u) - ll(theta - h * u)) / (2 * h) for u in eye]
    np.testing.assert_allclose(score, 0.0, atol=1e-5)
    # (the matrices from the same definition)
    x, z = 5, 0.5
    P = np.zeros((3, 3))
    for a in range(3):
        # the chance of each (state, counts in it)
        now = {(a, 0): 1.0}
        for k in range(1, x + 1):
            then = {}
            for (g, spent), p in now.items():
                if g == 2:
                    then[2, 0] = then.get((2, 0), 0.0) + p
                    continue
                on = k if clock == "forward" else spent + 1
                own = chances(theta, z, on, link, baseline)[g]
                for (_, b), c in zip(MOVES[g], own):
                    then[b, 0] = then.get((b, 0), 0.0) + p * c
                key = (g, spent + 1)
                then[key] = then.get(key, 0.0) + p * (1 - own.sum())
            now = then
        for (g, _), p in now.items():
            P[a, g] += p
    np.testing.assert_allclose(
        model.transition_probabilities(x, [z], s=0), P, atol=1e-13
    )


# -- the products, by every path ---------------------------------------------


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_the_predictions_are_sums_over_every_path(data, clock, baseline):
    model = DiscreteTimeMultiState.fit(**data, baseline=baseline, clock=clock)
    z, s, N = [1.0], 0, 5
    h = {
        (a, b, k): float(model.hazard(k, z, STATES[a], STATES[b]))
        for a, b in ((0, 1), (0, 2), (1, 0), (1, 2))
        for k in range(1, N + 1)
    }
    totals = np.zeros((3, 3))
    for path in itertools.product(range(3), repeat=N):
        p, at, spent = 1.0, 0, 0
        for k, b in enumerate(path, start=1):
            on = k if clock == "forward" else spent + 1
            if at == 2:
                p *= float(b == 2)
            elif b == at:
                p *= 1.0 - sum(h[at, c, on] for c in range(3) if c != at)
            else:
                p *= h[at, b, on]
            spent = spent + 1 if b == at else 0
            at = b
        seen = (0,) + path
        for b in range(3):
            totals[b, 0] += p * (path[-1] == b)
            totals[b, 1] += p * sum(v == b for v in seen[:-1])
            totals[b, 2] += p * (b in seen)
    with warnings.catch_warnings():
        # (a free baseline's predictions that rely on an empty count)
        warnings.simplefilter("ignore")
        for b, state in enumerate(STATES):
            query = (N, z, state, s, "w")
            got = [
                model.occupancy(*query),
                model.length_of_stay(*query),
                model.probability_of_reaching(*query),
            ]
            np.testing.assert_allclose(got, totals[b], atol=1e-13)


def test_the_answers_agree_with_each_other(constant):
    x = np.array([[0, 1, 2], [5, 12, 30]])
    z = [0.5]
    P = constant.transition_probabilities(x, z)
    assert P.shape == (2, 3, 3, 3)
    np.testing.assert_allclose(P.sum(axis=-1), 1.0, atol=1e-14)
    assert P.min() >= 0
    each = [constant.occupancy(x, z, s, from_state="w") for s in STATES]
    np.testing.assert_allclose(np.sum(each, axis=0), 1.0, atol=1e-14)
    stay = [constant.length_of_stay(x, z, s, 0, "w") for s in STATES]
    np.testing.assert_allclose(np.sum(stay, axis=0), x, atol=1e-12)
    np.testing.assert_allclose(P[..., 0, 1], each[1], atol=1e-14)
    # Chapman-Kolmogorov, and the chance of a move on one count
    np.testing.assert_allclose(
        constant.transition_probabilities(9, z, s=0),
        constant.transition_probabilities(4, z, s=0)
        @ constant.transition_probabilities(9, z, s=4),
        atol=1e-14,
    )
    assert constant.occupancy(7, z, "d", 6, "w") == pytest.approx(
        constant.hazard(7, z, "w", "d")
    )
    # between counts the value below holds; missing in, missing out
    assert constant.occupancy(5.7, z, "d") == constant.occupancy(5, z, "d")
    assert np.isnan(constant.occupancy(np.nan, z, "d"))
    assert np.isnan(constant.occupancy(1, z, "d", s=2))
    assert np.isnan(constant.occupancy(1, [np.nan], "d"))


def test_ever_reaching_is_the_limit(constant):
    z = [[0.0], [1.0]]
    for state in STATES:
        query = (z, state, None, "w")
        far = constant.probability_of_reaching([400, 400], *query)
        ever = constant.probability_of_reaching([np.inf, np.inf], *query)
        np.testing.assert_allclose(ever, far, atol=1e-12)
        np.testing.assert_allclose(
            constant.probability_of_reaching_cb(
                [np.inf, np.inf], *query, method="lr"
            ),
            constant.probability_of_reaching_cb(
                [400, 400], *query, method="lr"
            ),
            atol=1e-7,
        )
    # from w: ever d is the split of the first move
    r = np.exp(constant.betas @ [1.0])
    a = [
        constant.params[constant.parameter_names.index(f"w -> {b}: alpha")]
        for b in ("d", "f")
    ]
    r = np.exp(a) * r[:2]
    assert constant.probability_of_reaching(
        np.inf, [1.0], "d", from_state="w"
    ) == pytest.approx(r[0] / r.sum())


# -- the bounds --------------------------------------------------------------


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_the_derivatives_agree_with_differences(data, clock, baseline):
    model = DiscreteTimeMultiState.fit(
        **data, baseline=baseline, clock=clock, link="logit"
    )
    kinds = [("P", 6.0), ("los", 6.0), ("reach", 6.0)]
    if baseline == "constant":
        kinds.append(("reach", np.inf))
    step = 1e-5
    for kind, x in kinds:
        ask, _ = model._asked(kind, [x], [[0.5]], "d", None, "w")

        def f(b):
            return model._functional(ask, 0, model._at_params(b), True)

        value, G, H = f(model._bs)
        assert value == pytest.approx(
            model._values(model._fits.fits, ask)[0], abs=1e-14
        )
        for j, u in enumerate(np.eye(model._size)):
            up, down = f(model._bs + step * u), f(model._bs - step * u)
            assert G[j] == pytest.approx(
                (up[0] - down[0]) / (2 * step), abs=1e-8
            )
            np.testing.assert_allclose(
                H[j], (up[1] - down[1]) / (2 * step), atol=1e-7
            )


def test_the_likelihood_ratio_bounds_are_the_constrained_extremes():
    """The bounds against the lowest and highest values of the probability
    over the region of the likelihood written out, by another optimiser
    from several starts."""
    d = simulate(40, 21)
    model = DiscreteTimeMultiState.fit(**d, baseline="constant")
    where = in_order(model, "constant")
    theta = model.params[where]
    top = by_hand(theta, d, "cloglog", "constant", "forward")
    crit = stats.chi2.ppf(0.95, 1) / 2
    # (the counts by covariate and state, so that the likelihood is fast)
    cells = {}
    for x, z, e, s, tl in zip(d["x"], d["Z"][:, 0], d["e"], d["state"],
                              d["tl"]):  # fmt: skip
        g = STATES.index(s)
        c = cells.setdefault((z, g), np.zeros(3))
        c[2] += x - tl - (e is not None)
        if e is not None:
            c[[b for _, b in MOVES[g]].index(STATES.index(e))] += 1

    def ll(t):
        out = 0.0
        for (z, g), c in cells.items():
            h = chances(t, z, 1, "cloglog", "constant")[g]
            out += c[:2] @ np.log(h) + c[2] * np.log1p(-h.sum())
        return out

    assert ll(theta) == pytest.approx(top)

    def value(t, kind):
        h = chances(t, 0.5, 1, "cloglog", "constant")
        M = np.eye(3)
        for g in range(2):
            for (_, b), c in zip(MOVES[g], h[g]):
                M[g, b], M[g, g] = c, M[g, g] - c
        P = [np.linalg.matrix_power(M, k)[0, 1] for k in range(9)]
        return P[8] if kind == "P" else sum(P[:8])

    chol = np.linalg.cholesky(model.covariance()[np.ix_(where, where)])
    rng = np.random.default_rng(2)
    starts = [np.zeros(8)] + list(rng.normal(size=(6, 8)))
    for kind, got in (
        ("P", model.cb(8, [0.5], "d", 0, "w", method="lr")),
        (
            "los",
            model.length_of_stay_cb(8, [0.5], "d", 0, "w", method="lr"),
        ),
    ):
        for side, bound in zip((1.0, -1.0), got):
            best = np.inf
            for u in starts:
                found = minimize(
                    lambda v: side * value(theta + chol @ v, kind),
                    u,
                    method="SLSQP",
                    constraints={
                        "type": "ineq",
                        "fun": lambda v: ll(theta + chol @ v) - top + crit,
                    },
                    options={"ftol": 1e-13, "maxiter": 500},
                )
                if ll(theta + chol @ found.x) >= top - crit - 1e-6:
                    best = min(best, found.fun)
            assert bound == pytest.approx(side * best, abs=1e-5)


def test_the_standard_errors_agree_with_the_bootstrap():
    d = simulate(400, 31)
    for options in (
        {"baseline": "constant"},
        {"baseline": "log", "clock": "reset"},
    ):
        model = DiscreteTimeMultiState.fit(**d, **options)
        z = [0.5]
        asks = [
            (model._asked(kind, [8.0], z, state, None, "w")[0], se)
            for kind, state, se in (
                ("P", "d", model.occupancy_se),
                ("P", "f", model.occupancy_se),
                ("los", "w", model.length_of_stay_se),
                ("reach", "d", model.probability_of_reaching_se),
            )
        ]
        fits = bootstrap_draws(
            model._resampling(),
            lambda f: [model._values(f.fits, a)[0] for a, _ in asks],
            400,
            7,
        )
        assert fits.failed == 0
        delta = [se(8.0, z, STATES[a.state], None, "w") for a, se in asks]
        # (400 refits give a standard deviation to about 3.5 per cent)
        np.testing.assert_allclose(
            np.std(fits.values, axis=0, ddof=1), delta, rtol=0.15
        )


def test_the_bootstrap_draws_units_with_all_their_stays(data):
    """Every row of a unit is drawn as many times as the unit."""
    model = DiscreteTimeMultiState.fit(**data, baseline="constant")
    for rs in (model._resampling(), model.models["w"]._resampling()):
        counts = rs.draw(np.random.default_rng(0)).counts
        for u in np.unique(data["i"]):
            assert np.unique(counts[data["i"] == u]).size == 1
    # and the parameters' bounds are of those refits
    name = "w -> d: z0"
    lo, hi = model.param_cb(
        name, method="bootstrap", n_boot=200, random_state=3
    )
    assert lo < model.params[model.parameter_names.index(name)] < hi


@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap", "bca"])
def test_every_bound_holds_its_estimate(constant, method):
    options = {"method": method}
    if method in ("bootstrap", "bca"):
        options.update(n_boot=60, random_state=4)
    z = [[0.0], [1.0]]
    for value, bound in (
        (constant.occupancy, constant.cb),
        (constant.length_of_stay, constant.length_of_stay_cb),
        (
            constant.probability_of_reaching,
            constant.probability_of_reaching_cb,
        ),
    ):
        est = value([4, 9], z, "d")
        both = bound([4, 9], z, "d", **options)
        assert both.shape == (2, 2)
        assert np.all((both[:, 0] < est) & (est < both[:, 1]))
        lower = bound([4, 9], z, "d", alpha_ci=0.025, bound="lower",
                      **options)  # fmt: skip
        np.testing.assert_allclose(lower, both[:, 0], rtol=1e-8)
        assert bound(4, z[0], "d", **options).shape == (2,)


# -- recovery ----------------------------------------------------------------


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_it_recovers_the_model_that_made_the_data(clock):
    """Paths drawn by ``random`` from a fit with a log baseline, refitted:
    the coefficients' joint distance from the truth, in their own
    covariance, against its chi-squared limit (0.999)."""
    truth = DiscreteTimeMultiState.fit(
        **simulate(200, 41), baseline="log", clock=clock
    )
    paths = truth.random(
        700, [[0.0], [0.5], [1.0]], 12, from_state="w", random_state=17
    )
    again = DiscreteTimeMultiState.fit(
        **paths, transitions=TM, baseline="log", clock=clock
    )
    gap = again.params - truth.params
    far = gap @ np.linalg.solve(again.covariance(), gap)
    assert far < stats.chi2.ppf(0.999, gap.size)
    # the share of the units in each state at the end, by the paths
    P = truth.occupancy(12, [0.5], "f", 0, "w")
    failed = np.sum((paths["e"] == "f") & (paths["Z"][:, 0] == 0.5))
    assert abs(failed / 700 - P) < 4 * np.sqrt(P * (1 - P) / 700)


def test_it_recovers_the_simulation_written_out_here():
    model = DiscreteTimeMultiState.fit(
        **simulate(1500, 51), baseline="constant"
    )
    where = in_order(model, "constant")
    gap = model.params[where] - np.column_stack([ALPHA, BETA]).ravel()
    cov = model.covariance()[np.ix_(where, where)]
    assert gap @ np.linalg.solve(cov, gap) < stats.chi2.ppf(0.999, 8)


# -- the edges ---------------------------------------------------------------


def test_a_stay_split_into_rows_is_one_stay(data):
    """Rows cut in two at a count in between give the same fit, with
    ``carry_on`` on the reset clock."""
    cut = data["x"] - data["tl"] > 2
    first = {k: np.asarray(v).copy() for k, v in without(
        data, "transitions").items()}  # fmt: skip
    then = {k: v[cut] for k, v in first.items()}
    then["tl"] = then["tl"] + 1
    first["x"][cut] = first["tl"][cut] + 1
    first["e"][cut] = None
    split = {k: np.concatenate([first[k], then[k]]) for k in first}
    carry = np.r_[np.zeros(cut.size, bool), np.ones(cut.sum(), bool)]
    for clock in ("forward", "reset"):
        options = {"baseline": "log", "clock": clock, "transitions": TM}
        whole = DiscreteTimeMultiState.fit(
            **without(data, "transitions"), **options
        )
        parts = DiscreteTimeMultiState.fit(**split, **options, carry_on=carry)
        np.testing.assert_allclose(parts.params, whole.params, atol=1e-8)
        back = surpyval.from_dict(parts.to_dict())
        assert back.occupancy(5, [1.0], "d") == parts.occupancy(5, [1.0], "d")


def test_counts_stand_for_units(data):
    n = 1 + data["i"] % 3
    counted = DiscreteTimeMultiState.fit(**data, n=n, baseline="log")
    each = np.repeat(np.arange(n.size), n)
    copy = np.concatenate([np.arange(k) for k in n])
    rows = {k: v[each] for k, v in without(data, "transitions").items()}
    rows["i"] = rows["i"] * 10 + copy
    long = DiscreteTimeMultiState.fit(**rows, transitions=TM, baseline="log")
    np.testing.assert_allclose(counted.params, long.params, atol=1e-9)
    np.testing.assert_allclose(
        counted.cb(6, [0.5], "d"), long.cb(6, [0.5], "d"), atol=1e-9
    )


def test_a_coefficient_aliased_for_one_state_only(data):
    """A covariate that never varies among the units in ``d``."""
    Z = np.column_stack(
        [data["Z"][:, 0], np.where(data["state"] == "d", 1.0, data["i"] % 2)]
    )
    with pytest.warns(UserWarning, match="for d -> w, d -> f") as caught:
        model = DiscreteTimeMultiState.fit(
            **{**data, "Z": Z}, baseline="constant"
        )
    assert len(caught) == 1
    assert model.aliased.tolist() == [1]
    np.testing.assert_array_equal(
        np.isnan(model.betas), [[0, 0], [0, 0], [0, 1], [0, 1]]
    )
    cov = model.covariance()
    lost = np.isnan(model.params)
    assert (
        np.isnan(cov[lost]).all()
        and np.isfinite(cov[np.ix_(~lost, ~lost)]).all()
    )
    lo, hi = model.cb(8, [0.5, 1.0], "f", method="lr")
    assert lo < model.occupancy(8, [0.5, 1.0], "f") < hi
    back = surpyval.from_dict(model.to_dict())
    np.testing.assert_array_equal(back.params, model.params)


def test_a_separated_move_is_refused_by_name(data):
    """Only units with z at its highest, 1, ever fail from ``d``: that
    move's coefficient runs off, the others' do not."""
    out = (data["state"] == "d") & (data["e"] == "f") & (data["Z"][:, 0] < 1)
    e = np.where(out, None, data["e"])
    with pytest.raises(
        NoFiniteMaximumError,
        match=r"out of state 'd'.*'z0' of cause 'f' run.*\.MultiState gives",
    ):
        DiscreteTimeMultiState.fit(**{**data, "e": e}, baseline="constant")


def test_a_transition_or_a_state_never_left_is_refused(data):
    more = list(TM.transitions) + [("f", "w")]
    with pytest.raises(ValueError, match=r"\('f', 'w'\).*leave them out"):
        DiscreteTimeMultiState.fit(**{**data, "transitions": more})
    # Left out, a state units were seen in and never left keeps them.
    e = np.where(data["state"] == "d", None, data["e"])
    keep = ~((data["state"] == "w") & (data["tl"] > 2))
    d = {k: v[keep] for k, v in without(data, "transitions", "e").items()}
    model = DiscreteTimeMultiState.fit(
        **without(d, "i"), e=e[keep], baseline="constant"
    )
    assert list(model.models) == ["w"]
    P = model.transition_probabilities(9, [0.5])
    at = model.states.index("d")
    np.testing.assert_array_equal(P[at], np.eye(3)[at])


def test_a_resample_without_a_move_or_a_state():
    """One unit alone is ever in ``d``: a resample without it knows
    nothing of ``d`` and has the move into it at its limit, 0."""
    d = {
        "x": [2, 5, 3, 4, 6, 6, 5, 6],
        "e": ["d", "f", "f", "f", None, None, "f", None],
        "state": ["w", "d", "w", "w", "w", "w", "w", "w"],
        "tl": [0, 2, 0, 0, 0, 0, 0, 0],
        "i": [0, 0, 1, 2, 3, 4, 5, 6],
    }
    model = DiscreteTimeMultiState.fit(**d, Z=None, baseline="constant")
    with pytest.warns(UserWarning, match="no finite maximum"):
        lo, hi = model.cb(
            5, None, "d", method="bootstrap", n_boot=100, random_state=1
        )
    assert lo == 0.0 and np.isfinite(hi)
    # (from d itself, a third of the resamples say nothing)
    rs = model._resampling()
    ask = model._asked("P", [5.0], None, "f", None, "d")[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = bootstrap_draws(
            rs, lambda f: model._values(f.fits, ask), 100, 1
        )
    gone = np.mean(np.isnan(fits.values))
    assert abs(gone - (6 / 7) ** 7) < 4 * np.sqrt(0.34 * 0.66 / 100)


def test_a_free_baseline_says_where_it_knows_nothing():
    """No unit is at risk of leaving ``d`` on count 4, and one can be
    there: the value is the Aalen-Johansen one, with a warning, and has
    no bounds."""
    d = {
        "x": [2, 3, 5, 6, 6, 5],
        "e": ["d", None, "f", None, "d", "f"],
        "state": ["w", "d", "w", "w", "w", "d"],
        "tl": [0, 2, 0, 0, 0, 4],
    }
    model = DiscreteTimeMultiState.fit(**d, Z=None)
    aj = MultiState.fit(**d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.occupancy(3, None, "d", 0, "w")
        model.cb(3, None, "d", 0, "w")
    with pytest.warns(UserWarning, match="no unit was at risk") as caught:
        value = model.occupancy(5, None, "f", 0, "w")
    assert len(caught) == 1
    assert value == pytest.approx(aj.occupancy(5, "f", 0, "w"))
    for method in ("wald", "lr"):
        with pytest.warns(UserWarning, match="their bounds are nan"):
            ends = model.cb([3, 5], None, "f", 0, "w", method=method)
        assert np.isnan(ends[1]).all() and not np.isnan(ends[0]).any()


# -- what is refused ---------------------------------------------------------


def test_a_panel_is_refused_naming_the_model_for_it(data):
    with pytest.raises(ValueError, match="PanelMultiState"):
        DiscreteTimeMultiState.fit(
            x=[[1, 3], [2, 2]], Z=None, e=["d", "d"], state=["w", "w"]
        )
    # a unit in w after count 3, and next seen in d
    unseen = {
        "x": [3, 8, 2],
        "Z": None,
        "e": [None, "f", "d"],
        "state": ["w", "d", "w"],
        "i": [1, 1, 2],
    }
    for tl in ([0, 5, 0], [0, 3, 0]):
        with pytest.raises(ValueError, match="no row for.*PanelMultiState"):
            DiscreteTimeMultiState.fit(**unseen, tl=tl)


def test_a_gap_is_taken_on_the_forward_clock_alone():
    d = {
        "x": [3, 8, 2, 4],
        "Z": None,
        "e": [None, "f", "d", "f"],
        "state": ["w", "w", "w", "d"],
        "tl": [0, 5, 0, 2],
        "i": [1, 1, 2, 2],
    }
    model = DiscreteTimeMultiState.fit(**d, baseline="constant")
    assert model._design.trials == 3 + 3 + 2 + 2
    with pytest.raises(ValueError, match="not watched from count 3 to 5"):
        DiscreteTimeMultiState.fit(**d, baseline="constant", clock="reset")


@pytest.mark.parametrize(
    "change, said",
    [
        ({"x": [1.5, 3.0]}, "x must be whole counts"),
        ({"tl": [0.5, 0.0]}, "tl must be whole counts"),
        ({"tl": [-1.0, 0.0]}, "tl must be whole counts"),
        ({"x": [0, 3]}, "count 1 or later"),
        ({"link": "probit"}, "no joint model"),
        ({"baseline": "spline"}, "baseline must be one of"),
        ({"clock": "back"}, "clock"),
        ({"Z": [[np.nan], [1.0]]}, "missing or infinite"),
        ({"w": [1.0, 2.0]}, "weights"),
    ],
)
def test_input_it_does_not_take(change, said):
    d = {"x": [2, 3], "Z": None, "e": ["d", None], "state": ["w", "w"]}
    with pytest.raises(ValueError, match=said):
        DiscreteTimeMultiState.fit(**{**d, **change})


def test_queries_it_does_not_take(data, constant):
    free = DiscreteTimeMultiState.fit(**{**data, "Z": None})
    log = DiscreteTimeMultiState.fit(**data, baseline="log", clock="reset")
    z = [0.5]
    for call, said in (
        (lambda: constant.occupancy(np.inf, z, "d"), "probability_of_reach"),
        (lambda: free.probability_of_reaching(np.inf, None, "d"), "count 12"),
        (lambda: log.probability_of_reaching(np.inf, z, "d"), "log baseline"),
        (lambda: log.occupancy(5, z, "d", s=2), "from_state"),
        (lambda: constant.occupancy(5, z, "d", s=1.5), "whole number"),
        (lambda: constant.occupancy(5, z, "gone"), "Unknown state"),
        (lambda: constant.occupancy(5, None, "d"), "Z is needed"),
        (lambda: constant.hazard(5, z, "f", "d"), "'f'"),
        (lambda: constant.param_cb("w: z0"), "name must be one of"),
        (lambda: constant.cb(5, z, "d", method="score"), "method"),
        (lambda: constant.random(3, z, 1.5), "whole number"),
        (lambda: constant.transition_probabilities(3, [z, z]), "one row"),
        (lambda: DiscreteTimeMultiState.fit_bayes(), "no fit_bayes"),
    ):
        with pytest.raises(ValueError, match=said):
            call()


# -- the ways in and out -----------------------------------------------------


def test_the_entry_points_agree(data, constant):
    import pandas as pd

    df = pd.DataFrame({k: v for k, v in data.items() if k in
                       ("x", "e", "state", "tl", "i")})  # fmt: skip
    df["hot"] = data["Z"][:, 0]
    options = {"transitions": TM, "baseline": "constant"}
    framed = DiscreteTimeMultiState.fit_from_df(
        df, "x", "hot", "e", "state", "tl", "i", **options
    )
    np.testing.assert_array_equal(framed.params, constant.params)
    assert framed.covariate_names == ["hot"]
    assert "w -> d: hot" in framed.parameter_names
    held = SurpyvalData(
        data["x"], e=data["e"], s=data["state"], tl=data["tl"], i=data["i"],
        Z=data["Z"],
    )  # fmt: skip
    np.testing.assert_array_equal(
        DiscreteTimeMultiState.fit(held, **options).params, constant.params
    )


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_it_is_saved_and_loaded(data, clock, baseline):
    model = DiscreteTimeMultiState.fit(**data, baseline=baseline, clock=clock)
    for back in (
        surpyval.from_json(model.to_json()),
        pickle.loads(pickle.dumps(model)),
    ):
        assert repr(back) == repr(model)
        np.testing.assert_array_equal(back.params, model.params)
        for method in ("wald", "lr", "bootstrap"):
            options = {"method": method}
            if method == "bootstrap":
                options.update(n_boot=10, random_state=2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                np.testing.assert_array_equal(
                    back.cb(3, [0.5], "d", from_state="w", **options),
                    model.cb(3, [0.5], "d", from_state="w", **options),
                )


# -- what the fit reached ----------------------------------------------------


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_the_fit_is_proven_where_each_state_is(data, baseline, clock):
    model = DiscreteTimeMultiState.fit(**data, baseline=baseline, clock=clock)
    parts = list(model.models.values())
    assert model.maximum == "verified"
    assert all(part.maximum == "verified" for part in parts)
    assert 0 <= model.maximum_gap < 1e-12
    assert model.maximum_gap == pytest.approx(
        sum(part.maximum_gap for part in parts)
    )
    assert surpyval.from_dict(model.to_dict()).maximum == "verified"
    # one part short of it is the model short of it
    parts[0].maximum = "not proven"
    parts[0].maximum_gap = None
    again = DiscreteTimeMultiState(
        model._data,
        model.Z,
        model.covariate_names,
        model.link,
        baseline,
        clock,
        model._subs,
    )
    assert (again.maximum, again.maximum_gap) == ("not proven", None)


def test_a_transition_never_made_has_no_maximum(data):
    e = np.where(data["e"] == "f", None, data["e"])
    with pytest.raises(NoFiniteMaximumError, match="have no events"):
        DiscreteTimeMultiState.fit(**{**data, "e": e})
