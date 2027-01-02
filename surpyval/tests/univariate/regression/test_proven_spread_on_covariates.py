"""Distributional fits with covariates on the spread as well as on the life:
whether there is a best answer, and whether the fit is it, against searches of
a likelihood written here from scipy's laws."""

import itertools
import re
import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize, minimize_scalar

import surpyval as sp
from surpyval._bootstrap import bootstrap_draws
from surpyval.univariate.regression._bootstrap import resampling
from surpyval.univariate.regression.distributional import (
    _normal_spread,
    _spread_lines,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, estimates_only

# (the law of the life or of its logarithm)
LAWS = {
    "Normal": (stats.norm, False),
    "Logistic": (stats.logistic, False),
    "Gumbel": (stats.gumbel_l, False),
    "GumbelLEV": (stats.gumbel_r, False),
    "LogNormal": (stats.norm, True),
    "LogLogistic": (stats.logistic, True),
    "Weibull": (stats.gumbel_l, True),
}
LIFE = {"Weibull": "alpha", "LogLogistic": "alpha", "Gamma": "beta"}
OTHER = {"Weibull": "beta", "LogLogistic": "beta", "Gamma": "alpha"}


def _fit(name, y, Z, c=None, on=None, **kwargs):
    log = LAWS[name][1] if name in LAWS else True
    on = ([0], [0]) if on is None else on
    return sp.Distributional(getattr(sp, name)).fit(
        np.exp(y) if log else y,
        Z,
        c=c,
        covariates={
            LIFE.get(name, "mu"): on[0],
            OTHER.get(name, "sigma"): on[1],
        },
        **kwargs,
    )


def _log_lik(name, y, c, middle, log_spread):
    law, log = LAWS[name]
    z = (y - middle) * np.exp(-log_spread)
    with np.errstate(all="ignore"):
        exact = law.logpdf(z) - log_spread - (y if log else 0.0)
        other = np.where(c == 1, law.logsf(z), law.logcdf(z))
    return float(np.sum(np.where(c == 0, exact, other)))


def _highest(name, y, z, c, starts, seed):
    """The highest log-likelihood that a search from ``starts`` places finds,
    with one covariate on both parameters."""
    rng = np.random.default_rng([5, seed])

    def nll(v):
        value = -_log_lik(name, y, c, v[0] + v[1] * z, v[2] + v[3] * z)
        return value if np.isfinite(value) else 1e10

    found = []
    for _ in range(starts):
        start = [y.mean() + rng.normal(), *rng.normal(size=3) * [1, 1, 2]]
        found.append(minimize(nll, start, method="BFGS").fun)
    return -min(found)


# -- the ceilings -------------------------------------------------------------


@pytest.mark.parametrize("name", LAWS)
def test_the_tangents_of_each_law(name):
    law, _ = LAWS[name]
    parts = _spread_lines.FAMILIES[f"{name}_"][0]
    grid = np.linspace(-9, 9, 200_001)
    for part, value in zip(parts, (law.logpdf, law.logsf, law.logcdf)):
        ell, psi, low, high = part
        at = np.linspace(-5, 5, 21)
        level, slope, _ = ell(at)
        np.testing.assert_allclose(level, value(at), rtol=1e-9)
        assert np.all((slope >= low) & (slope <= high))
        for s, height in zip(slope, psi(slope)):
            with np.errstate(all="ignore"):
                most = np.nanmax(value(grid) - s * grid)
            assert most <= height + 1e-9
            assert height <= most + 1e-6


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("columns", [1, 2])
def test_the_ceiling_is_above_the_likelihood_over_the_whole_box(name, columns):
    rng = np.random.default_rng([11, len(name), columns])
    n = 14
    Z = rng.normal(size=(n, columns))
    y = 1 + 0.5 * Z[:, 0] + rng.normal(size=n)
    c = rng.choice([0, 0, 0, 1, -1], n)
    c[:6] = 0
    X = np.column_stack([np.ones(n), Z[:, :1]])
    parts = _spread_lines.FAMILIES[f"{name}_"][0]
    f = _spread_lines.Lines(parts, y, c, np.ones(n), X, Z)
    inside = 0
    for half in (0.001, 0.03, 0.3):
        for _ in range(4):
            g = rng.normal(size=columns)
            h = np.full(columns, half)
            top = float(f.over(g[None, :], h[None, :])[0][0])
            for _ in range(5):
                at = (g + h * rng.uniform(-1, 1, columns)) / f.size
                b = _spread_lines.parameters(f, at)
                best = _log_lik(
                    name, y, c, X @ [b[0], b[2]], -np.log(b[1]) - Z @ at
                ) + (y[c == 0].sum() if LAWS[name][1] else 0.0)
                best += f.R * np.log(f.unit)
                assert best <= top + 1e-9
                inside += best > top - 40 * half - 1e-6
    assert inside >= 30


def test_the_normal_ceiling_is_above_the_likelihood_over_the_whole_box():
    rng = np.random.default_rng(12)
    Z = rng.normal(size=(15, 2))
    y = Z[:, 0] + rng.normal(size=15)
    X = np.column_stack([np.ones(15), Z])
    f = _normal_spread.Spread(y, np.ones(15), X, Z)
    for half in (0.001, 0.02, 0.1):
        for _ in range(6):
            g, h = rng.normal(size=2), np.full(2, half)
            top = float(f.over(g[None, :], h[None, :])[0]) + f.constant
            for _ in range(5):
                at = (g + h * rng.uniform(-1, 1, 2)) / f.size
                b = _normal_spread.parameters(f, at)
                level = _log_lik(
                    "Normal",
                    y,
                    np.zeros(15),
                    X @ [b[0], b[2], b[3]],
                    np.log(b[1]) + Z @ at,
                )
                assert top + 1e-9 >= level > top - 100 * half - 1e-6


# -- fits ---------------------------------------------------------------------


def _small(seed):
    rng = np.random.default_rng([77, seed])
    n = int(rng.integers(6, 13))
    if rng.random() < 0.5:
        z = rng.normal(size=n).round(1)
    else:
        z = rng.integers(0, 4, n).astype(float)
    y = (3 + z / 3 + 0.5 * rng.standard_t(2, size=n)).round(2)
    c = np.zeros(n, int)
    if rng.random() < 0.5:
        c = rng.choice([0, 0, 0, 0, 1, -1], n)
    return y, z, c


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", LAWS)
def test_no_search_finds_more_than_a_proven_fit(name):
    proven = 0
    for seed in range(25):
        y, z, c = _small(seed)
        try:
            model = _fit(name, y, z[:, None], c)
        except NoFiniteMaximumError:
            continue
        if model.maximum == "verified":
            proven += 1
            best = _highest(name, y, z, c, 6, seed)
            assert best <= -model._neg_ll + 2e-6, seed
            assert model.maximum_gap <= 1e-6
    assert proven >= 8


@pytest.mark.parametrize("name", ["Normal", "Weibull", "Logistic"])
def test_a_fit_at_the_lower_of_two_peaks_says_so(name, monkeypatch):
    y, z, c = _small(59)
    model = _fit(name, y, z[:, None], c)
    assert model.maximum == "local maximum" and model.maximum_exists is True
    found = model.maximum_check()
    assert found.status == "beaten" and found.by > 0.1
    # (not all there is: the highest is a peak of more than 2 above)
    assert _highest(name, y, z, c, 12, 0) > -model._neg_ll + 2
    # The estimates are those of the search, whatever the proof says
    monkeypatch.setattr(_spread_lines, "form_of", lambda *args: None)
    before = _fit(name, y, z[:, None], c)
    assert before.maximum == "not proven"
    np.testing.assert_array_equal(model.params, before.params)


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "GumbelLEV"])
def test_more_units_and_covariates_on_request(name):
    rng = np.random.default_rng([13, len(name)])
    n = 300
    Z = rng.normal(size=(n, 3))
    y = 2 + Z @ [0.5, 0.2, 0.0]
    y = y + 0.4 * np.exp(0.3 * Z[:, 0]) * rng.logistic(size=n)
    end = rng.normal(3, 0.6, n)
    c = (y > end).astype(int)
    y = np.minimum(y, end)
    model = _fit(name, y, Z, c, on=([0, 1, 2], [0, 1]))
    assert model.maximum == "not proven"
    found = _spread_lines.check_model(model)
    assert found.exists is True and found.gap <= 1e-6


def test_what_has_no_ceiling_yet_says_so():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(40, 1))
    y = rng.normal(size=40)
    model = sp.Distributional(sp.Weibull).fit(
        np.exp(y),
        Z,
        tl=0.5 * np.exp(y),
        covariates={"alpha": [0], "beta": [0]},
    )
    found = _spread_lines.check_model(model)
    assert found.exists is None and "windows" in found.reason


# -- one regression to a group ------------------------------------------------


def _groups(rng, G, each, slope=False):
    g = np.repeat(np.arange(G), each)
    named = (g[:, None] == np.arange(1, G)).astype(float)
    u = rng.normal(size=g.size)
    Z = np.column_stack([named, u, named * u[:, None]]) if slope else named
    y = 2 + 0.2 * g + (0.2 * (g + 1) * u if slope else 0.0)
    y = y + (0.2 + 0.2 * g) * rng.normal(size=g.size)
    return y, Z, g, u


@pytest.mark.parametrize("name", [*LAWS, "Gamma"])
def test_groups_are_fits_of_their_own(name):
    rng = np.random.default_rng([21, len(name)])
    y, Z, g, _ = _groups(rng, 3, 25)
    c = np.zeros(75, int) if name == "Gamma" else (rng.random(75) < 0.2) * 1
    model = _fit(name, y, Z, c, on=([0, 1], [0, 1]))
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    log = name == "Gamma" or LAWS[name][1]
    x = np.exp(y) if log else y
    alone = [getattr(sp, name).fit(x[g == s], c=c[g == s]) for s in range(3)]
    assert all(one.maximum == "verified" for one in alone)
    np.testing.assert_allclose(
        model._neg_ll, sum(one.neg_ll() for one in alone), atol=1e-5
    )


@pytest.mark.parametrize("name", ["Weibull", "Normal"])
def test_a_slope_to_each_group(name):
    rng = np.random.default_rng(22)
    y, Z, g, u = _groups(rng, 2, 30, slope=True)
    c = (rng.random(60) < 0.2).astype(int)
    model = _fit(name, y, Z, c, on=([0, 1, 2], [0]))
    assert model.maximum == "verified"
    total = 0.0
    for s in range(2):
        some = g == s

        def nll(v):
            value = _log_lik(
                name, y[some], c[some], v[0] + v[1] * u[some], v[2]
            )
            return -value if np.isfinite(value) else 1e10

        total += minimize(
            nll,
            [2.0, 0.2, -1.0],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 4000},
        ).fun
    np.testing.assert_allclose(model._neg_ll, total, atol=1e-6)


@pytest.mark.parametrize("name", [*LAWS, "Gamma"])
def test_a_group_of_one_age_is_refused(name):
    y = np.log([1.0, 2.0, 3.0, 5.0, 5.0, 5.0])
    Z = np.array([[0.0], [0], [0], [1], [1], [1]])
    with pytest.raises(NoFiniteMaximumError, match="column 0 = 1") as info:
        _fit(name, y, Z)
    assert "of its own" in str(info.value)
    # With one unit of the group elsewhere there is a best answer
    y[5] = np.log(4.0)
    assert _fit(name, y, Z).maximum == "verified"


def test_one_mean_and_a_spread_to_each_group_can_have_two_peaks():
    # The Behrens-Fisher problem: the groups share the mean, so it is not one
    # fit to each, and the log-likelihood has two peaks
    y = np.array([0.0, 0.1, 0.2, 0.3, 4.0, 4.1, 4.2, 4.4])
    Z = np.repeat([[0.0], [1.0]], 4, axis=0)

    def best(mean):
        spread = [np.sqrt(np.mean((p - mean) ** 2)) for p in (y[:4], y[4:])]
        s = np.repeat(np.log(spread), 4)
        return _log_lik("Normal", y, np.zeros(8), mean, s)

    grid = np.linspace(-1, 6, 1401)
    level = np.array([best(m) for m in grid])
    rise = np.diff(level)
    peaks = 1 + np.flatnonzero((rise[:-1] > 0) & (rise[1:] <= 0))
    assert len(peaks) == 2
    model = _fit("Normal", y, Z, on=([], [0]))
    assert model.maximum == "verified"
    near = grid[peaks[np.argmax(level[peaks])]]
    top = minimize_scalar(
        lambda m: -best(m),
        bounds=(near - 0.01, near + 0.01),
        method="bounded",
        options={"xatol": 1e-10},
    )
    np.testing.assert_allclose(model._neg_ll, top.fun, atol=1e-6)


def test_every_way_out_is_seen():
    # Failures on a line at the low end of the covariate: the spread can fall
    # to 0 there, and nothing is claimed
    z = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 4.0])
    y = np.array([1.0, 1.0, 2.0, 3.3, 1.0, 5.0, 2.0])
    ones = np.ones(7)
    f = _normal_spread.Spread(y, ones, np.c_[ones, z], z[:, None])
    assert f.away() is None
    for way in itertools.product((0.05, -0.05), repeat=2):
        moved = y.copy()
        moved[[0, 1, 2]] += [way[0], -way[0], way[1]]
        f = _normal_spread.Spread(moved, ones, np.c_[ones, z], z[:, None])
        assert f.away() is not None


def test_existence_is_told_before_a_fit():
    def told(name, y, Z, on=([0], [0]), c=None):
        # (what a fit is made with, of data that have a best answer)
        rng = np.random.default_rng(6)
        other = rng.normal(size=(20, Z.shape[1]))
        bound = _fit(name, rng.normal(size=20), other, on=on).model
        x = np.exp(y) if LAWS[name][1] else y
        data = sp.SurpyvalData(x, c, Z=Z)
        return _spread_lines.existence(bound, data, {})

    rng = np.random.default_rng(7)
    z = rng.normal(size=(12, 1))
    y = rng.normal(size=12)
    for name in LAWS:
        assert told(name, y, z).exists is True
    # Two groups, one of a single age
    groups = np.repeat([[0.0], [1.0]], 6, axis=0)
    assert told("Weibull", y, groups).exists is True
    y[6:] = 1.0
    found = told("Weibull", y, groups)
    assert found.exists is False and "of its own" in found.reason
    # Failures on a line at one end: not known here
    z = np.array([[0.0], [0.0], [1.0], [2.0], [3.0], [3.0], [4.0]])
    y = np.array([1.0, 1.0, 2.0, 3.3, 1.0, 5.0, 2.0])
    assert told("Normal", y, z).exists is None


@pytest.mark.parametrize("size", [0.01, 1000.0])
def test_the_size_of_the_weights_decides_nothing(size, monkeypatch):
    rng = np.random.default_rng(8)
    Z = rng.normal(size=(50, 1))
    y = 0.3 * Z[:, 0] + rng.normal(size=50)
    w = rng.uniform(0.5, 2.0, 50)
    made = _fit("Weibull", y, Z, w=size * w)
    # (the gap is in the units of the log-likelihood reported)
    limit = 1e-6 * size * w.mean()
    assert made.maximum == "verified" and made.maximum_gap <= limit * 1.001
    monkeypatch.setattr(_spread_lines, "form_of", lambda *args: None)
    model = _fit("Weibull", y, Z, w=size * w)
    assert model.maximum == "not proven"
    monkeypatch.undo()
    found = _spread_lines.check_model(model)
    np.testing.assert_allclose(found.gap, limit)
    # A fit that is short of it is not proven
    model._neg_ll += 0.01 * size
    assert _spread_lines.check_model(model).gap is None


@pytest.mark.parametrize("x", [[4, 7, 5, 6], [4, 7, 5, 5]])
def test_nothing_is_said_of_a_penalised_fit(x):
    # (the proofs are of the likelihood without the penalty: the first has a
    # best answer that is not the penalised one, and the second has none)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullDistributional.fit(
            x, Z=[[0], [0], [1], [1]], penalizer=0.5
        )
    assert model.maximum != "verified"
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"


@pytest.mark.filterwarnings("ignore")
def test_nothing_is_said_of_a_law_that_only_has_the_name():
    # Half of it is a fixed law: the other half can close on one failure, and
    # the likelihood then rises without limit
    base = type(sp.LogNormal)

    def sf(self, x, *p):
        return 0.5 * (sp.LogNormal.sf(x, *p) + anp.exp(-x / 9.0))

    def df(self, x, *p):
        return 0.5 * (sp.LogNormal.df(x, *p) + anp.exp(-x / 9.0) / 9.0)

    own = {
        "sf": sf,
        "df": df,
        "log_sf": lambda s, x, *p: anp.log(s.sf(x, *p)),
        "log_df": lambda s, x, *p: anp.log(s.df(x, *p)),
    }
    law = type(base.__name__, (base,), own)("LogNormal")
    x = np.array([2.0, 5, 6, 8, 3, 4, 9, 14])
    Z = np.tile([-1.0, 1.0], 4)[:, None]
    model = sp.Distributional(law).fit(x, Z=Z)
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"


def test_a_higher_peak_with_no_spread_is_told_and_not_taken():
    # At the higher one the shape goes from 0.006 to over 10,000
    x = _SPIKED[0]
    with pytest.warns(UserWarning, match="spread all but vanishes"):
        model = sp.WeibullDistributional.fit(*_SPIKED[:2], c=_SPIKED[2])
    assert model.maximum == "local maximum"
    assert model.maximum_exists is True
    shape = model.params[1] * np.exp(model.params[3] * _SPIKED[1][:, 0])
    assert np.all((shape > 0.5) & (shape < 5)) and shape.size == x.size
    # A bootstrap's refits are at the same peak
    with estimates_only():
        again = sp.WeibullDistributional.fit(*_SPIKED[:2], c=_SPIKED[2])
    np.testing.assert_allclose(again.params, model.params, rtol=1e-9)
    found = model.maximum_check()
    assert found.status == "beaten" and found.by > 0.1
    higher = -model.model.neg_ll(model.data, *found.params)
    assert higher + model.neg_ll() == pytest.approx(found.by, abs=1e-6)


def test_a_bootstrap_is_not_rough_for_a_higher_peak_with_no_spread():
    # Some refits are at the usual peak with a higher one that has next to no
    # spread at some failures. They are the usual answers, and not counted
    # among the refits at a peak that is not the highest point
    rng = np.random.default_rng([2026, 1230, 5])
    n = int(rng.integers(6, 16))
    z = np.round(rng.normal(size=(n, 1)), 2)
    noise = np.exp(-0.5 + 0.6 * z[:, 0]) * rng.normal(size=n)
    x = np.round(np.log(np.round(np.exp(2 + 0.5 * z[:, 0] + noise), 3)), 4)
    c = (rng.random(n) < 0.2).astype(int)
    c[0] = 0
    model = sp.NormalDistributional.fit(x, Z=z, c=c)
    fits = bootstrap_draws(resampling(model), None, 20, 1)
    assert "local maximum" in [fit.maximum for fit in fits.fits]
    assert fits.local == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits.warn()


@pytest.mark.filterwarnings("ignore")
def test_the_climb_to_a_spread_next_to_nothing_ends(monkeypatch):
    # (the spread is 1e13 times as large at some failures as at others, and
    # what rounding does there is more than a search's tolerance)
    x, Z, c = _spiked(2, 27)
    model = sp.NormalDistributional.fit(x, Z, c=c)
    looks, level = [], _spread_lines.Form.level
    monkeypatch.setattr(
        _spread_lines.Form,
        "level",
        lambda form, at: looks.append(1) or level(form, at),
    )
    found = model.maximum_check()
    assert found.status == "beaten" and found.by > 10
    assert len(looks) < 5 * _spread_lines._CLIMB


def _spiked(part=1, seed=68):
    rng = np.random.default_rng([77, part, seed])
    n = int(rng.integers(6, 14))
    x = np.round(5 * rng.weibull(1.2, n) + 0.05, 2)
    Z = rng.normal(size=(n, 1)).round(1)
    c = (rng.random(n) < 0.25).astype(int)
    c[0] = 0
    if seed % 4 == 0:
        c = np.where(rng.random(n) < 0.2, -1, c)
        c[0] = 0
    return x, Z, c


_SPIKED = _spiked()


@pytest.mark.parametrize("center", [True, False])
def test_the_start_of_a_higher_ordinary_peak_is_told(center):
    rng = np.random.default_rng([78, 12, 12])
    n = int(rng.integers(20, 41))
    Z = rng.normal(size=(n, 1))
    noise = np.exp(0.2 * Z[:, 0]) * rng.normal(size=n)
    x = np.exp(1 + 0.4 * Z[:, 0] + 0.5 * noise) + 0.01
    c = (rng.random(n) < 0.2).astype(int)
    c[:3] = 0
    x, Z = x.round(1) + 0.1, Z.round(1) + 2.0
    with pytest.warns(UserWarning, match="another peak") as said:
        model = sp.WeibullDistributional.fit(x, Z, c=c, center=center)
    assert model.maximum == "local maximum"
    text = re.search(r"init=\[(.*?)\]", str(said[0].message))
    init = [float(v) for v in text[1].split(",")]
    rise = float(
        re.search(r"higher by about ([\d.]+)", str(said[0].message))[1]
    )
    found = model.maximum_check()
    assert found.status == "beaten" and "best there are" in found.why
    # The fit from there is that peak, and the best there is
    again = sp.WeibullDistributional.fit(x, Z, c=c, center=center, init=init)
    assert again.maximum == "verified"
    np.testing.assert_allclose(again.params, found.params, rtol=1e-4)
    gain = model.neg_ll() - again.neg_ll()
    assert gain == pytest.approx(rise, rel=0.01)
    assert gain == pytest.approx(found.by, abs=1e-5)


def test_a_class_of_the_users_own_is_not_refused_by_our_theorems():
    # A group whose failures are all at one age has no best answer with ours
    ours = type(sp.WeibullDistributional)
    own = type("Own", (ours,), {"__module__": "mine"})(sp.Weibull)
    x, Z = [4, 7, 5, 5], np.array([[0.0], [0], [1], [1]])
    with pytest.raises(NoFiniteMaximumError):
        sp.WeibullDistributional.fit(x, Z=Z)
    # The search runs, and warns
    with pytest.warns(UserWarning):
        model = own.fit(x, Z=Z)
    assert model.maximum not in ("verified", "not proven")
