"""Regressions with a baseline on the whole line, of rows seen in a window: the
baseline fitted on its own can lie far below the data, where the search begins,
and ended there, most often of proportional odds."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton as skeleton
from surpyval.utils.no_maximum import estimates_only

FAMILIES = ["Normal", "Gumbel", "GumbelLEV", "Logistic"]


def sample(seed, rows, family, kind=0, resample=None):
    """Lives of 1 to 20 that depend on two covariates, most of them seen
    from an age on, or the ``resample``-th resample of them."""
    rng = np.random.default_rng([12, 25, seed, rows, family, kind])
    found = []
    while len(found) < rows:
        z, v = rng.random() < 0.5, rng.normal()
        life = 10 * rng.weibull(1.5) * np.exp(-0.5 * z - 0.3 * v)
        entry = rng.uniform(0, 12) * (rng.random() < 0.8)
        end = rng.uniform(3, 20)
        if min(life, end) > entry:
            found.append([min(life, end), end < life, entry, z, v])
    x, c, tl, *Z = np.array(found, dtype=float).T
    n = np.ones(rows, dtype=int)
    for _ in range(0 if resample is None else resample + 1):
        n = np.bincount(rng.integers(0, rows, rows), minlength=rows)
    keep = n > 0
    given = {"c": c[keep], "tl": tl[keep], "n": n[keep]}
    return x[keep], np.column_stack(Z)[keep], given


def quietly(fitter, x, Z, **given):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(x, Z, **given)


def neg_ll(dist, x, Z, c, tl, params):
    """From the definition of the model and the baseline's functions."""
    phi = np.exp(Z @ params[2:])

    def log_sf(t):
        F, S = dist.ff(t, *params[:2]), dist.sf(t, *params[:2])
        return np.log(phi * S / (F + phi * S))

    F, S = dist.ff(x, *params[:2]), dist.sf(x, *params[:2])
    log_f = np.log(phi * dist.df(x, *params[:2]) / (F + phi * S) ** 2)
    return -np.sum(np.where(c == 0, log_f, log_sf(x)) - log_sf(tl))


@pytest.mark.parametrize(
    "seed, rows, family, kind, before",
    [
        # (each was said to have no finite maximum)
        (2, 30, "Gumbel", 0, 69.4192),
        (27, 30, "Gumbel", 0, 53.5231),
        (8, 30, "GumbelLEV", 0, 58.9462),
        (24, 30, "Logistic", 0, 52.3155),
    ],
)
def test_the_peak_among_the_data_is_found(seed, rows, family, kind, before):
    dist = getattr(sp, family)
    x, Z, given = sample(seed, rows, 40 + FAMILIES.index(family), kind)
    model = quietly(sp.PO(dist), x, Z, **given)
    assert model.maximum in ("not proven", "local maximum")
    assert model.neg_ll() < before - 1e-3
    ours = neg_ll(dist, x, Z, given["c"], given["tl"], model.params)
    assert model.neg_ll() == pytest.approx(ours, rel=1e-9)


@pytest.mark.parametrize(
    "resample, best", [(2, 49.8135), (5, 48.0595), (8, 54.5122)]
)
def test_a_refit_of_an_aft_does_not_stay_below_the_data(resample, best):
    # (it was up to 5.6 in log-likelihood short, "no finite maximum")
    x, Z, given = sample(2, 40, 8, 2, resample)
    with estimates_only():
        model = quietly(sp.AFT(sp.GumbelLEV), x, Z, **given)
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(best, abs=1e-3)


def test_a_higher_peak_from_the_other_start_is_said():
    # The first peak is far below the data, a Normal of mean -200, and the
    # estimates stay there: which to take is the user's choice.
    x, Z, given = sample(45, 100, 40)
    with pytest.warns(UserWarning, match="A local maximum") as caught:
        model = sp.PO(sp.Normal).fit(x, Z, **given)
    assert model.maximum == "local maximum"
    assert model.params[0] < -100
    said = str(caught[0].message)
    init = said.split("init=[")[1].split("]")[0].split(",")
    other = quietly(
        sp.PO(sp.Normal), x, Z, init=[float(v) for v in init], **given
    )
    assert other.neg_ll() < model.neg_ll() - 0.5
    assert 0 < other.params[0] < 10


def test_a_start_is_no_reason_for_a_lower_peak():
    # As a bootstrap's refits start, from the user's fit
    x, Z, given = sample(2, 30, 41)
    best = quietly(sp.PO(sp.Gumbel), x, Z, **given)
    below = [-76000.0, 11000.0, 0.0, 0.0]
    with estimates_only():
        model = quietly(sp.PO(sp.Gumbel), x, Z, init=below, **given)
    assert model.neg_ll() == pytest.approx(best.neg_ll(), abs=1e-6)


@pytest.mark.parametrize("family", FAMILIES)
def test_none_is_worse_than_from_the_first_start(family, monkeypatch):
    fitter = sp.PO(getattr(sp, family))
    samples = [sample(seed, 40, 50) for seed in range(6)]
    fits = [quietly(fitter, x, Z, **given) for x, Z, given in samples]
    monkeypatch.setattr(skeleton, "can_begin_below", lambda *_: False)
    for model, (x, Z, given) in zip(fits, samples):
        alone = quietly(fitter, x, Z, **given)
        assert model.neg_ll() <= alone.neg_ll() + 1e-9


@pytest.mark.parametrize(
    "fitter, windows",
    [
        (sp.PO(sp.Normal), False),
        (sp.PO(sp.Weibull), True),
        (sp.PH(sp.Normal), True),
        (sp.AFT(sp.Normal), True),
    ],
)
def test_the_others_are_searched_once(fitter, windows, monkeypatch):
    x, Z, given = sample(1, 40, 60)
    if not windows:
        given.pop("tl")
    monkeypatch.setattr(
        skeleton, "without_windows", lambda *_: pytest.fail("another start")
    )
    assert quietly(fitter, x, Z, **given).maximum != "no finite maximum"
