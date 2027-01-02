"""The likelihood-ratio and bootstrap bounds of the Markov panel models
(``PanelMultiState`` and ``PanelMultiStateRegression``): ``param_cb``,
``cb`` and ``sojourn_cb``.

Each method is checked against its definition:

- the likelihood-ratio bound is the set of values whose profile deviance
  is within the chi-squared critical value with one degree of freedom
  (Cox & Hinkley 1974 §9.3):

  - two states, a constant intensity and equal gaps ``g``: the
    likelihood is binomial in ``p = exp(-lambda g)`` (the chance of
    staying over a gap), so each end is a root of the binomial deviance,
    and the intensity, the occupation ``p ** (t / g)`` and the mean stay
    ``1 / lambda`` follow from it;
  - R ``msm``'s own profile: its maximised log-likelihood with an
    intensity (or a coefficient) held at each end of the bound
    (``fixedpars``) is the critical value below the maximum
    (``data/r_multistate_panel_profile.json``, written by
    ``scripts/reference/reference_r_multistate_panel_profile.R``);
  - three states with a covariate: an independent SLSQP maximisation of
    the likelihood written out by hand (each gap's factor an element of
    ``expm(Q(z) dt)``), with the occupation probability or the mean stay
    held at each end, gives the critical value;

- the bootstrap is the percentile interval (Efron & Tibshirani 1993 ch.
  13) of the model refitted to the subjects drawn as
  ``surpyval._bootstrap`` draws them, each with every visit it has: in
  closed form for two states, by hand otherwise;
- every refusal says why and what to use instead.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

from surpyval._bootstrap import percentile_interval
from surpyval.multistate import (
    PanelMultiState,
    PanelMultiStateRegression,
    TransitionMatrix,
)
from surpyval.tests.multistate._refits import assert_made_of, refits
from surpyval.tests.reference._data import fixture, values
from surpyval.utils.rng import as_generator

CRIT = chi2.ppf(0.95, 1)
G = 1.0
TWO = [("alive", "dead")]


def _quiet(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit()


def _draws(k, n_boot, seed):
    """The subjects drawn as ``surpyval._bootstrap`` draws them."""
    rng = as_generator(seed)
    return [rng.integers(0, k, size=k) for _ in range(n_boot)]


def _rows_of(d, drawn):
    """The visits of the subjects ``drawn`` (codes in order of first
    appearance), each draw a subject of its own."""
    codes = pd.factorize(pd.Series(d["i"]))[0]
    rows = [np.flatnonzero(codes == u) for u in drawn]
    out = {k: np.concatenate([v[r] for r in rows]) for k, v in d.items()}
    out["i"] = np.concatenate([np.full(r.size, j) for j, r in enumerate(rows)])
    return out


# -- two states: the binomial closed form ------------------------------------
@pytest.fixture(scope="module")
def two():
    """Units alive at 0, visited every ``G`` until seen dead or the last
    visit; ``d`` deaths in ``N`` gaps that start alive."""
    rng = np.random.default_rng(21)
    x, s, i, deaths, gaps = [], [], [], [], []
    for u in range(40):
        t = rng.exponential(4.0)
        for k in range(7):
            x.append(k * G)
            s.append("dead" if k * G >= t else "alive")
            i.append(u)
            if k * G >= t:
                break
        deaths.append(int(k * G >= t))
        gaps.append(k)
    data = dict(x=np.array(x), s=np.array(s, dtype=object), i=np.array(i))
    model = PanelMultiState.fit(**data, transitions=TWO)
    return model, np.array(deaths), np.array(gaps), data


def _binomial_ends(d, n, crit=CRIT):
    """The chances of staying ``p`` whose binomial deviance is ``crit``:
    lower, upper."""
    p_hat = 1 - d / n

    def ll(p):
        return (n - d) * np.log(p) + d * np.log1p(-p)

    def dev(p):
        return 2 * (ll(p_hat) - ll(p)) - crit

    return brentq(dev, 1e-12, p_hat, xtol=1e-15), brentq(
        dev, p_hat, 1 - 1e-12, xtol=1e-15
    )


def test_two_states_lr_bounds_are_the_binomial_deviance_roots(two):
    model, deaths, gaps, _ = two
    d, n = deaths.sum(), gaps.sum()
    p_lo, p_hi = _binomial_ends(d, n)
    rate = np.array([-np.log(p_hi), -np.log(p_lo)]) / G
    np.testing.assert_allclose(model.params[0], -np.log(1 - d / n) / G, 1e-7)
    name = "alive -> dead: intensity"
    np.testing.assert_allclose(
        model.param_cb(name, method="lr"), rate, rtol=1e-6
    )
    np.testing.assert_allclose(
        model.sojourn_cb("alive", method="lr"), 1 / rate[::-1], rtol=1e-6
    )
    t = np.array([0.5, 3.0])
    expected = np.column_stack([p_lo ** (t / G), p_hi ** (t / G)])
    np.testing.assert_allclose(
        model.cb(t, "alive", s=0.0, from_state="alive", method="lr"),
        expected,
        rtol=1e-6,
    )
    # one side at 2 alpha is that end of the two-sided bound
    one = model.param_cb(name, bound="lower", method="lr")
    np.testing.assert_allclose(
        one, -np.log(_binomial_ends(d, n, chi2.ppf(0.9, 1))[1]) / G, 1e-6
    )


def test_two_states_bootstrap_is_the_closed_form_refits(two):
    model, deaths, gaps, _ = two
    rate = np.array(
        [
            -np.log(1 - deaths[k].sum() / gaps[k].sum()) / G
            for k in _draws(deaths.size, 40, 8)
        ]
    )
    kw = dict(method="bootstrap", n_boot=40, random_state=8)
    name = "alive -> dead: intensity"
    np.testing.assert_allclose(
        model.param_cb(name, **kw), percentile_interval(rate, 0.05), 1e-6
    )
    np.testing.assert_allclose(
        model.sojourn_cb("alive", **kw),
        percentile_interval(1 / rate, 0.05),
        1e-6,
    )
    t = np.array([0.5, 3.0])
    occ = np.exp(-rate[:, None] * t)
    np.testing.assert_allclose(
        model.cb(t, "alive", s=0.0, from_state="alive", **kw),
        percentile_interval(occ, 0.05),
        1e-6,
    )
    lower = model.param_cb(name, bound="lower", alpha_ci=0.1, **kw)
    np.testing.assert_allclose(
        lower, percentile_interval(rate, 0.1, "lower"), 1e-6
    )


def test_two_states_bca_is_the_textbook_interval_of_the_closed_forms(two):
    # Each refit's rate is the closed form -log(1 - d* / N*) / G, and the
    # jackknife's (each subject left out) -log(1 - d_(j) / N_(j)) / G:
    # Efron's BCa interval of them, by the textbook formula
    # (_helpers.textbook_bca), is method="bca"'s, on the intensity, the
    # mean stay and the occupation probability.
    from surpyval.tests._helpers import textbook_bca

    model, deaths, gaps, _ = two
    rate = np.array(
        [
            -np.log(1 - deaths[k].sum() / gaps[k].sum()) / G
            for k in _draws(deaths.size, 200, 8)
        ]
    )
    d, n = deaths.sum(), gaps.sum()
    jack = -np.log(1 - (d - deaths) / (n - gaps)) / G
    est = -np.log(1 - d / n) / G
    kw = dict(method="bca", n_boot=200, random_state=8)
    name = "alive -> dead: intensity"
    np.testing.assert_allclose(
        model.param_cb(name, **kw), textbook_bca(rate, est, jack), 1e-6
    )
    np.testing.assert_allclose(
        model.sojourn_cb("alive", **kw),
        textbook_bca(1 / rate, 1 / est, 1 / jack),
        1e-6,
    )
    np.testing.assert_allclose(
        model.cb([3.0], "alive", s=0.0, from_state="alive", **kw)[0],
        textbook_bca(np.exp(-3 * rate), np.exp(-3 * est), np.exp(-3 * jack)),
        1e-6,
    )
    for side in ("lower", "upper"):
        np.testing.assert_allclose(
            model.param_cb(name, bound=side, alpha_ci=0.1, **kw),
            textbook_bca(rate, est, jack, 0.1, side),
            1e-6,
        )
    # (here the refits are near symmetric about the estimate, 0.505 of
    # them below it, and the acceleration -0.020: BCa is close to the
    # percentile interval, within a tenth of its width)
    pct = model.param_cb(name, method="bootstrap", n_boot=200, random_state=8)
    bca = model.param_cb(name, **kw)
    assert np.all(np.abs(bca - pct) < 0.1 * (pct[1] - pct[0]))


def test_where_the_probability_is_certain_the_bound_is_it(two):
    model = two[0]
    for method in ("lr", "bootstrap"):
        band = model.cb(
            0.0, "alive", s=0.0, from_state="alive", method=method,
            n_boot=5, random_state=1,
        )  # fmt: skip
        np.testing.assert_array_equal(band, [1.0, 1.0])


# -- R msm's profile --------------------------------------------------------
MSM = "r_multistate_panel_profile"
TRANSITIONS = [(1, 2), (1, 4), (2, 1), (2, 3), (2, 4), (3, 2), (3, 4)]
TM = TransitionMatrix(TRANSITIONS, states=[1, 2, 3, 4])


@pytest.fixture(scope="module")
def msm_data():
    d = fixture("multistate_panel")
    return (
        dict(
            x=d["time"],
            s=d["state"].astype(int),
            i=d["id"].astype(int),
            obstype=np.where(d["obstype"] == 3, "exact_entry", "panel"),
            transitions=TM,
            censored={99: [1, 2, 3]},
        ),
        d["male"],
    )


def test_intensity_lr_bounds_are_msms_profile(msm_data):
    data, _ = msm_data
    ref = values(MSM, "panel")
    model = PanelMultiState.fit(**data)
    np.testing.assert_allclose(model.log_likelihood, ref["loglik"], 1e-9)
    for k in (0, 2, 6):
        band = model.param_cb(model.parameter_names[k], method="lr")
        np.testing.assert_allclose(
            band, [ref["q_lower"][k], ref["q_upper"][k]], rtol=2e-5
        )


def test_coefficient_lr_bounds_are_msms_profile(msm_data):
    data, male = msm_data
    ref = values(MSM, "covariates")
    model = PanelMultiStateRegression.fit(Z=male, **data)
    np.testing.assert_allclose(model.log_likelihood, ref["loglik"], 1e-9)
    names = model.transitions.transition_names()
    for j, move in enumerate(np.asarray(ref["moves"], dtype=int)):
        name = f"{names[move - 1]}: z0"
        band = model.param_cb(name, method="lr")
        np.testing.assert_allclose(
            band, [ref["male_lower"][j], ref["male_upper"][j]], rtol=2e-5
        )


# -- three states with a covariate: SLSQP on the likelihood by hand ---------
ID = TransitionMatrix(
    [("healthy", "ill"), ("healthy", "dead"), ("ill", "dead")]
)
FRM = np.array([0, 0, 1])
TO = np.array([1, 2, 2])


def _simulate(n, seed, q=(0.25, 0.08, 0.3), beta=0.5, visits=6):
    """A Markov illness-death model with a binary covariate on every
    intensity, each unit healthy at 0 and visited at 0, 1, ...; deaths
    seen at visits."""
    rng = np.random.default_rng(seed)
    names = ID.states
    x, s, i, Z = [], [], [], []
    for u in range(n):
        z = float(rng.integers(0, 2))
        rate = np.array(q) * np.exp(beta * z)
        state, t, path = 0, 0.0, [(0.0, 0)]
        while state != 2:
            out = np.flatnonzero(FRM == state)
            total = rate[out].sum()
            t += rng.exponential(1 / total)
            state = int(TO[out[rng.choice(out.size, p=rate[out] / total)]])
            path.append((t, state))
        for k in range(visits + 1):
            now = [st for tt, st in path if tt <= k][-1]
            x.append(float(k))
            s.append(names[now])
            i.append(u)
            Z.append(z)
            if now == 2:
                break
    return dict(
        x=np.array(x), s=np.array(s, dtype=object), i=np.array(i),
        Z=np.array(Z),
    )  # fmt: skip


@pytest.fixture(scope="module")
def three():
    d = _simulate(80, 31)
    model = _quiet(lambda: PanelMultiStateRegression.fit(**d, transitions=ID))
    return model, d


def _Q(theta, z):
    q = np.exp(theta[:3] + theta[3:] * z)
    Q = np.zeros((3, 3))
    Q[FRM, TO] = q
    Q[np.arange(3), np.arange(3)] = -Q.sum(axis=1)
    return Q


def _nll(theta, d):
    """The likelihood of the visits, written out: each gap's factor is
    the element of ``expm(Q(z) dt)`` from the state seen to the next."""
    index = {st: k for k, st in enumerate(ID.states)}
    out = 0.0
    for k in range(1, d["x"].size):
        if d["i"][k] != d["i"][k - 1]:
            continue
        P = expm(_Q(theta, d["Z"][k - 1]) * (d["x"][k] - d["x"][k - 1]))
        out -= np.log(P[index[d["s"][k - 1]], index[d["s"][k]]])
    return out


def _theta(model):
    """The model's parameters as ``(log q at Z = 0, coefficients)``."""
    p = model.params
    return np.r_[np.log(p[:3]), p[3:6]]


def _held_deviance(d, theta_hat, g, value):
    """The deviance of the likelihood maximised with ``g(theta)`` held at
    ``value``, by SLSQP from the estimate."""
    nll_hat = _nll(theta_hat, d)
    res = minimize(
        _nll, theta_hat, args=(d,), method="SLSQP",
        constraints=[{"type": "eq", "fun": lambda th: g(th) - value}],
        options={"ftol": 1e-12, "maxiter": 500},
    )  # fmt: skip
    assert res.success, res.message
    return 2 * (res.fun - nll_hat)


def test_hand_likelihood_is_the_models(three):
    model, d = three
    np.testing.assert_allclose(
        _nll(_theta(model), d), model.neg_ll(), rtol=1e-8
    )


def test_occupancy_lr_bound_is_where_the_deviance_is_crit(three):
    model, d = three
    t, z = 3.0, 1.0
    band = model.cb(t, [z], "ill", s=0.0, from_state="healthy", method="lr")

    def g(th):
        return expm(_Q(th, z) * t)[0, 1]

    for end in np.ravel(band):
        dev = _held_deviance(d, _theta(model), g, end)
        assert dev == pytest.approx(CRIT, abs=2e-3)


def test_sojourn_lr_bound_is_where_the_deviance_is_crit(three):
    model, d = three
    band = model.sojourn_cb("healthy", [0.0], method="lr")

    def g(th):
        return 1 / (np.exp(th[0]) + np.exp(th[1]))

    for end in band:
        dev = _held_deviance(d, _theta(model), g, end)
        assert dev == pytest.approx(CRIT, abs=2e-3)


def test_regression_bca_is_the_textbook_interval_of_subject_refits():
    # Efron's BCa interval (_helpers.textbook_bca), from the regression
    # refitted to the drawn subjects' visits and to the subjects with each
    # left out, is method="bca"'s, on a coefficient. On 30 subjects,
    # not ``three``'s 80: the reference is the same, at a fraction of the
    # refits (#1907).
    from surpyval.tests._helpers import textbook_bca

    d = _simulate(30, 31)

    def fitted(rows):
        return _quiet(
            lambda: PanelMultiStateRegression.fit(**rows, transitions=ID)
        )

    model = fitted(d)
    name = model.parameter_names[3]
    with refits(PanelMultiStateRegression) as made:
        band = model.param_cb(name, method="bca", n_boot=20, random_state=4)
    left_out = [np.setdiff1d(np.arange(30), [j]) for j in range(30)]
    assert_made_of(
        made, lambda k: _rows_of(d, k), _draws(30, 20, 4) + left_out, fitted
    )
    coefs = [m.params[3] for _, m in made]
    draws, jack = coefs[:20], coefs[20:]
    np.testing.assert_allclose(
        band, textbook_bca(draws, model.params[3], jack), rtol=1e-6
    )


def test_regression_bootstrap_is_the_percentile_of_subject_refits(three):
    model, d = three
    draws, coef = [], []
    for drawn in _draws(80, 10, 4):
        m = _quiet(
            lambda: PanelMultiStateRegression.fit(
                **_rows_of(d, drawn), transitions=ID
            )
        )
        draws.append(m.occupancy([3.0], [1.0], "ill", 0.0, "healthy"))
        coef.append(m.params[3])
    kw = dict(method="bootstrap", n_boot=10, random_state=4)
    band = model.cb([3.0], [1.0], "ill", s=0.0, from_state="healthy", **kw)
    np.testing.assert_allclose(
        band, percentile_interval(np.array(draws), 0.05), rtol=1e-6
    )
    name = model.parameter_names[3]
    np.testing.assert_allclose(
        model.param_cb(name, **kw),
        percentile_interval(np.array(coef), 0.05),
        rtol=1e-6,
    )


# -- refusals ---------------------------------------------------------------
def test_refusals(two):
    model = two[0]
    with pytest.raises(ValueError, match="absorbing"):
        model.sojourn_cb("dead", method="lr")
    with pytest.raises(ValueError, match="absorbing"):
        model.sojourn_cb("dead", method="bootstrap")
    with pytest.raises(ValueError, match="absorbing"):
        model.sojourn_cb("dead", method="bca")
    with pytest.raises(ValueError, match="method.*'parametric_bootstrap'"):
        model.cb(1.0, "alive", method="parametric_bootstrap")
    with pytest.raises(ValueError, match="no exact bound"):
        model.param_cb("alive -> dead: intensity", method="exact")
    with pytest.raises(ValueError, match="'n_boot'"):
        model.cb(1.0, "alive", method="bootstrap", n_boot=1)


def test_pci_refuses_the_mean_stay_by_every_method(two):
    _, _, _, data = two
    model = _quiet(
        lambda: PanelMultiState.fit(**data, transitions=TWO, pci=[2.0])
    )
    for method in ("wald", "lr", "bootstrap"):
        with pytest.raises(ValueError, match="pci"):
            model.sojourn_cb("alive", method=method)


def test_a_restored_model_bounds_as_the_fit(two):
    """A model restored with ``from_dict`` keeps its visits, so it has
    both bounds, equal to the fit's."""
    model = two[0]
    back = PanelMultiState.from_dict(model.to_dict())
    name = "alive -> dead: intensity"
    for method in ("lr", "bootstrap"):
        np.testing.assert_allclose(
            back.param_cb(name, method=method, n_boot=20, random_state=2),
            model.param_cb(name, method=method, n_boot=20, random_state=2),
            rtol=1e-8,
        )


# -- misclassification: the probabilities are parameters too ---------------
@pytest.fixture(scope="module")
def misread():
    from surpyval.tests.multistate._misclassified import simulate

    states = ("healthy", "ill", "dead")
    Q = np.array([[-0.35, 0.3, 0.05], [0.2, -0.45, 0.25], [0, 0, 0]])
    E = np.array([[0.9, 0.1, 0.0], [0.15, 0.85, 0.0], [0.0, 0.0, 1.0]])
    x, s, i, _ = simulate(
        np.random.default_rng(91), 150, Q, E, np.array([0.7, 0.3, 0.0]),
        states, exact="dead",
    )  # fmt: skip
    d = dict(x=x, s=s, i=i)
    kw = dict(
        transitions=[
            ("healthy", "ill"), ("healthy", "dead"),
            ("ill", "healthy"), ("ill", "dead"),
        ],
        exact_entry="dead",
        misclassification=[("healthy", "ill"), ("ill", "healthy")],
    )  # fmt: skip
    return _quiet(lambda: PanelMultiState.fit(**d, **kw)), d, kw


def test_misclassification_lr_bound_is_where_the_deviance_is_crit(misread):
    """The likelihood maximised by SLSQP over the search vector with the
    probability held at each end of its bound is the critical value
    below the maximum."""
    from surpyval.multistate._panel_bounds import at_theta

    model = misread[0]
    k = len(model.params) - 2  # (healthy recorded as ill)
    band = model.param_cb(model.parameter_names[k], method="lr")
    lik = model._likelihood()
    nll_hat = lik.fun(model._theta)
    for end in band:
        res = minimize(
            lik.fun, model._theta, jac=lik.jac, method="SLSQP",
            constraints=[{
                "type": "eq",
                "fun": lambda th: at_theta(model, th).params[k] - end,
            }],
            options={"ftol": 1e-12, "maxiter": 500},
        )  # fmt: skip
        assert res.success, res.message
        assert 2 * (res.fun - nll_hat) == pytest.approx(CRIT, abs=2e-3)
    assert 0 < band[0] < model.params[k] < band[1] < 1


def test_misclassification_bootstrap_is_the_percentile_of_refits(misread):
    model, d, kw = misread
    k = len(model.params) - 2
    draws = []
    for drawn in _draws(150, 6, 3):
        m = _quiet(lambda: PanelMultiState.fit(**_rows_of(d, drawn), **kw))
        draws.append(m.params[k])
    band = model.param_cb(
        model.parameter_names[k], method="bootstrap", n_boot=6,
        random_state=3,
    )  # fmt: skip
    np.testing.assert_allclose(
        band, percentile_interval(np.array(draws), 0.05), rtol=1e-6
    )


def test_an_initial_probability_no_drawn_unit_can_start_in_is_at_zero():
    """With the initial probabilities estimated, a resample with no unit
    whose first reading can be 'severe' has that probability at its
    limit, 0 (the refit leaves it out of its parameters): the refit is
    kept and read so, not left out."""
    from surpyval.multistate import _panel_bounds
    from surpyval.tests.multistate._misclassified import simulate

    states = ("healthy", "ill", "severe")
    Q = np.array([[-0.3, 0.3, 0.0], [0.2, -0.5, 0.3], [0.0, 0.0, 0.0]])
    E = np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 1.0]])
    x, s, i, _ = simulate(
        np.random.default_rng(92), 40, Q, E, np.array([0.6, 0.3, 0.1]),
        states,
    )  # fmt: skip
    kw = dict(
        transitions=[
            ("healthy", "ill"),
            ("ill", "healthy"),
            ("ill", "severe"),
        ],
        misclassification=[("healthy", "ill"), ("ill", "healthy")],
        initial_probabilities="estimate",
    )
    model = _quiet(lambda: PanelMultiState.fit(x=x, s=s, i=i, **kw))
    name = "severe: initial probability"
    assert name in model.parameter_names
    first = model._data.first_rows()
    severe = model._data.obs[first, 2] & ~model._data.obs[first, 0]
    assert 0 < severe.sum() < first.size
    drawn = np.flatnonzero(~severe)
    refit = _panel_bounds.refit(model, drawn)
    assert name not in refit.parameter_names
    assert _panel_bounds.param_of(model, refit, name) == 0.0
    by_hand = _quiet(
        lambda: PanelMultiState.fit(
            **_rows_of(dict(x=x, s=s, i=i), drawn), **kw
        )
    )
    np.testing.assert_allclose(refit.params, by_hand.params, rtol=1e-8)


def test_two_states_one_sided_lr_bounds_on_cb_and_sojourn(two):
    """Each one-sided bound at alpha is that end of the binomial
    deviance's root at chi2(1 - 2 alpha): the occupation's upper end
    from the largest chance of staying, the mean stay's lower end from
    the largest rate."""
    model, deaths, gaps, _ = two
    p_lo, p_hi = _binomial_ends(deaths.sum(), gaps.sum(), chi2.ppf(0.9, 1))
    t = 3.0
    upper = model.cb(
        t, "alive", s=0.0, from_state="alive", bound="upper", method="lr"
    )
    np.testing.assert_allclose(upper, p_hi ** (t / G), rtol=1e-6)
    lower = model.sojourn_cb("alive", bound="lower", method="lr")
    np.testing.assert_allclose(lower, G / -np.log(p_lo), rtol=1e-6)


def test_bootstrap_from_the_first_states_seen(two):
    """Without ``from_state`` each refit is read from the model's shares
    of the first states seen (every unit alive here), so the bound is the
    one from 'alive'."""
    model = two[0]
    kw = dict(s=0.0, method="bootstrap", n_boot=20, random_state=5)
    np.testing.assert_allclose(
        model.cb([2.0], "alive", **kw),
        model.cb([2.0], "alive", from_state="alive", **kw),
    )


# -- a covariate level no drawn unit has ------------------------------------
def _rare(code):
    """Three states, 40 units, a covariate that is ``code[1]`` for two
    units and ``code[0]`` for the rest."""
    d = _simulate(40, 33)
    d["Z"] = np.where(np.isin(d["i"], [0, 1]), code[1], code[0]).astype(float)
    return d


def test_an_all_zero_column_keeps_the_refit_for_the_rest():
    """A resample with neither unit at the rare level has that column all
    0: its coefficients are absent from that refit's likelihood. The
    refit is kept for every other parameter; its coefficients, and the
    occupation at Z = 1, are from the refits that estimate them; one
    warning counts them, naming method='lr'."""
    d = _rare((0.0, 1.0))
    fit = PanelMultiStateRegression.fit
    model = _quiet(lambda: fit(**d, transitions=ID))
    coef = model.parameter_names[3]
    n_boot, seed = 12, 6
    q, b, occ1, occ0, absent = [], [], [], [], 0
    for drawn in _draws(40, n_boot, seed):
        m = _quiet(lambda: fit(**_rows_of(d, drawn), transitions=ID))
        q.append(m.params[0])
        has = coef in m.parameter_names
        absent += not has
        b.append(m.params[m.parameter_names.index(coef)] if has else np.nan)
        occ0.append(m.occupancy([3.0], [0.0], "ill", 0.0, "healthy")[0])
        occ1.append(
            m.occupancy([3.0], [1.0], "ill", 0.0, "healthy")[0]
            if has
            else np.nan
        )
    assert 0 < absent < n_boot
    kw = dict(method="bootstrap", n_boot=n_boot, random_state=seed)
    with pytest.warns(UserWarning, match=f"'z0' in {absent}.*method='lr'"):
        band = model.param_cb(coef, **kw)
    pi = percentile_interval
    np.testing.assert_allclose(
        band, pi(np.array(b), 0.05, nan_skip=True), rtol=1e-6
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(
            model.param_cb(model.parameter_names[0], **kw),
            pi(np.array(q), 0.05),
            rtol=1e-6,
        )
        for z, draws in ((0.0, occ0), (1.0, occ1)):
            np.testing.assert_allclose(
                model.cb([3.0], [z], "ill", s=0.0, from_state="healthy", **kw),
                pi(np.array(draws)[:, None], 0.05, nan_skip=True),
                rtol=1e-6,
            )


def test_a_constant_nonzero_column_leaves_the_refit_out():
    """Coded 1 and 2, the same resamples have the column constant at 1:
    aliased with the baseline intensities, so the refit is not the
    model's and is left out, counted as having no estimate."""
    from surpyval.multistate import _panel_bounds
    from surpyval.utils.no_maximum import NoFiniteMaximumError

    d = _rare((1.0, 2.0))
    model = _quiet(lambda: PanelMultiStateRegression.fit(**d, transitions=ID))
    first = model._data.first_rows()
    common = np.flatnonzero(model._data.Z[first, 0] == 1.0)
    with pytest.raises(NoFiniteMaximumError, match="constant but not 0"):
        _quiet(lambda: _panel_bounds.refit(model, common))
    n_boot, seed = 12, 6
    left_out = sum(
        not np.isin([0, 1], drawn).any() for drawn in _draws(40, n_boot, seed)
    )
    assert left_out > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.cb(
            [3.0], [1.0], "ill", s=0.0, from_state="healthy",
            method="bootstrap", n_boot=n_boot, random_state=seed,
        )  # fmt: skip
    found = model._boot_refits[(n_boot, seed)]
    assert found.no_estimate == left_out
    assert len(found.fits) == n_boot - left_out


# -- periods (pci) and a shared covariate: the same code path, pinned -------
#: Not a visit time, so gaps cross it.
CUT = 2.5


def _q_pci(theta, z, late):
    """``(log q at Z = 0 in the first period, the shared coefficient, the
    later period's log ratios)``: the intensities of a gap's period."""
    return np.exp(theta[:3] + theta[3] * z + theta[4:] * late)


def _Q_of(q):
    Q = np.zeros((3, 3))
    Q[FRM, TO] = q
    Q[np.arange(3), np.arange(3)] = -Q.sum(axis=1)
    return Q


def _nll_pci(theta, d):
    """The likelihood of the visits written out with the intensities
    changing at ``CUT``: a gap across it is the product of the two
    periods' transition matrices (as msm's ``pci``)."""
    index = {st: k for k, st in enumerate(ID.states)}
    out = 0.0
    for k in range(1, d["x"].size):
        if d["i"][k] != d["i"][k - 1]:
            continue
        t0, t1, z = d["x"][k - 1], d["x"][k], d["Z"][k - 1]
        P = np.eye(3)
        if t0 < CUT:
            P = P @ expm(_Q_of(_q_pci(theta, z, 0)) * (min(t1, CUT) - t0))
        if t1 > CUT:
            P = P @ expm(_Q_of(_q_pci(theta, z, 1)) * (t1 - max(t0, CUT)))
        with np.errstate(divide="ignore"):
            out -= np.log(P[index[d["s"][k - 1]], index[d["s"][k]]])
    return out


@pytest.fixture(scope="module")
def pci_shared():
    d = _simulate(80, 41)
    # (the covariate changes at the visit at 4, so a gap's covariates are
    # its first visit's; some gaps cross CUT)
    d["Z"] = d["Z"] + 0.5 * (d["x"] >= 4)
    assert np.any((d["x"][:-1] < CUT) & (d["x"][1:] > CUT))
    kw = dict(transitions=ID, shared=0, pci=[CUT])
    model = _quiet(lambda: PanelMultiStateRegression.fit(**d, **kw))
    return model, d, kw


def _theta_pci(model):
    p = model.params
    return np.r_[np.log(p[:3]), p[3:]]


def test_pci_shared_hand_likelihood_is_the_models(pci_shared):
    model, d, _ = pci_shared
    assert model.maximum == "not proven"
    assert model.parameter_names[3] == "z0"
    assert model.parameter_names[4].endswith("period [2.5, inf)")
    np.testing.assert_allclose(
        _nll_pci(_theta_pci(model), d), model.neg_ll(), rtol=1e-8
    )


@pytest.mark.parametrize("k", [3, 4])
def test_pci_shared_lr_bound_is_where_the_deviance_is_crit(pci_shared, k):
    """The shared coefficient (k = 3) and a later period's log ratio
    (k = 4): SLSQP on the hand-written likelihood with the parameter held
    at each end of its bound gives the critical value."""
    model, d, _ = pci_shared
    band = model.param_cb(model.parameter_names[k], method="lr")
    th = _theta_pci(model)
    nll_hat = _nll_pci(th, d)
    free = [j for j in range(th.size) if j != k]
    for end in band:

        def nll(v):
            full = th.copy()
            full[free] = v
            full[k] = end
            return _nll_pci(full, d)

        res = minimize(
            nll, th[free], method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        )  # fmt: skip
        assert res.success, res.message
        assert 2 * (res.fun - nll_hat) == pytest.approx(CRIT, abs=2e-3)


def test_pci_shared_bootstrap_is_the_percentile_of_refits(pci_shared):
    model, d, kw = pci_shared
    coef, period, occ = [], [], []
    for drawn in _draws(80, 8, 9):
        m = _quiet(
            lambda: PanelMultiStateRegression.fit(**_rows_of(d, drawn), **kw)
        )
        coef.append(m.params[3])
        period.append(m.params[4])
        occ.append(m.occupancy([4.0], [1.0], "ill", 0.0, "healthy")[0])
    boot = dict(method="bootstrap", n_boot=8, random_state=9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, draws in ((3, coef), (4, period)):
            np.testing.assert_allclose(
                model.param_cb(model.parameter_names[k], **boot),
                percentile_interval(np.array(draws), 0.05),
                rtol=1e-6,
            )
        np.testing.assert_allclose(
            model.cb([4.0], [1.0], "ill", s=0.0, from_state="healthy", **boot),
            percentile_interval(np.array(occ)[:, None], 0.05),
            rtol=1e-6,
        )
