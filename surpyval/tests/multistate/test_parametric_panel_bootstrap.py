"""The bootstrap bounds of the parametric panel multi-state models
(``ParametricPanelMultiState`` and its regression): the percentile
interval (Efron & Tibshirani 1993 ch. 13) over refits to the subjects
resampled with all their visits (Davison & Hinkley 1997 §3.8), each
refitted with every transition.

Each test checks the definition:

- two states, a constant hazard and equal gaps ``g``: each refit has the
  closed form ``exp(-lambda g) = 1 - d / N`` (``d`` deaths seen in ``N``
  gaps that start alive), so the bootstrap is the percentile interval of
  ``(1 - d* / N*) ** (t / g)`` over the same draws;
- illness-death (and its regression): the bootstrap is the percentile
  interval of models fitted by hand to the drawn subjects' visits;
- a transition with no move seen between two visits of any drawn subject
  is refitted, not left out (it can be made unseen between visits), and
  its refits are kept;
- a model restored with ``from_dict`` refuses, saying why.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from surpyval import Exponential, ExponentialPH
from surpyval._bootstrap import percentile_interval
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    TransitionMatrix,
)
from surpyval.multistate.parametric_panel import observed_moves
from surpyval.utils.rng import as_generator

TWO = TransitionMatrix([("alive", "dead")])
ID = TransitionMatrix(
    [("healthy", "ill"), ("healthy", "dead"), ("ill", "dead")]
)


def _quiet(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit()


def _draws(k, n_boot, seed):
    """The subjects drawn as ``surpyval._bootstrap`` draws them: ``k`` of
    ``k`` with replacement, in the order drawn."""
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


# -- two states: the closed form --------------------------------------------
G = 1.0


def _two_state(n=30, rate=0.25, visits=6, seed=1):
    """Units alive at 0, visited every ``G`` until seen dead or the last
    visit."""
    rng = np.random.default_rng(seed)
    x, s, i, deaths, gaps = [], [], [], [], []
    for u in range(n):
        t = rng.exponential(1 / rate)
        d = 0
        for k in range(visits + 1):
            dead = k * G >= t
            x.append(k * G)
            s.append("dead" if dead else "alive")
            i.append(u)
            if dead:
                d = 1
                break
        deaths.append(d)
        gaps.append(k)
    data = dict(x=np.array(x), s=np.array(s, dtype=object), i=np.array(i))
    return data, np.array(deaths), np.array(gaps)


def test_two_states_bootstrap_is_the_closed_form_refits():
    data, deaths, gaps = _two_state()
    model = _quiet(
        lambda: ParametricPanelMultiState.fit(
            **data, transitions=TWO, dist=Exponential
        )
    )
    # (the fit itself is the closed form)
    p_hat = 1 - deaths.sum() / gaps.sum()
    np.testing.assert_allclose(
        model.models[("alive", "dead")].params[0], -np.log(p_hat) / G,
        rtol=1e-6,
    )  # fmt: skip
    t = np.array([1.5, 4.0])
    draws = np.array(
        [
            (1 - deaths[d].sum() / gaps[d].sum()) ** (t / G)
            for d in _draws(deaths.size, 40, 3)
        ]
    )
    band = model.cb(
        t, "alive", s=0.0, from_state="alive", method="bootstrap",
        n_boot=40, random_state=3,
    )  # fmt: skip
    np.testing.assert_allclose(band, percentile_interval(draws, 0.05), 1e-5)
    # the length of stay is the integral of the same closed form
    rate = np.array(
        [
            -np.log(1 - deaths[d].sum() / gaps[d].sum()) / G
            for d in _draws(deaths.size, 40, 3)
        ]
    )
    los = (1 - np.exp(-rate[:, None] * t)) / rate[:, None]
    band = model.length_of_stay_cb(
        t, "alive", s=0.0, from_state="alive", method="bootstrap",
        n_boot=40, random_state=3,
    )  # fmt: skip
    np.testing.assert_allclose(band, percentile_interval(los, 0.05), 1e-5)


# -- illness-death: refits by hand --------------------------------------------
def _illness_death(n, seed, q=(0.3, 0.1, 0.3), visits=5):
    """Constant hazards, every unit healthy at 0 and visited at 0, 1, ...
    (deaths timed exactly)."""
    rng = np.random.default_rng(seed)
    x, s, i, Z = [], [], [], []
    for u in range(n):
        z = float(rng.integers(0, 2))
        scale = np.exp(0.4 * z)
        t1 = rng.exponential(1 / (q[0] * scale))
        t2 = rng.exponential(1 / (q[1] * scale))
        t3 = t1 + rng.exponential(1 / (q[2] * scale))
        death = min(t2, t3) if t1 < t2 else t2
        for k in range(visits + 1):
            if k >= death:
                x.append(death)
                s.append("dead")
                i.append(u)
                Z.append(z)
                break
            x.append(float(k))
            s.append("ill" if t1 <= k and t1 < t2 else "healthy")
            i.append(u)
            Z.append(z)
    s = np.array(s, dtype=object)
    return dict(
        x=np.array(x), s=s, i=np.array(i),
        obstype=np.where(s == "dead", "exact_entry", "panel"),
    ), np.array(Z)  # fmt: skip


def test_illness_death_bootstrap_is_the_percentile_of_subject_refits():
    d, _ = _illness_death(60, 11)
    fit = ParametricPanelMultiState.fit
    model = _quiet(lambda: fit(**d, transitions=ID, dist=Exponential))
    t = np.array([2.0, 4.0])
    draws = []
    for drawn in _draws(60, 15, 5):
        m = _quiet(
            lambda: fit(**_rows_of(d, drawn), transitions=ID, dist=Exponential)
        )
        draws.append(m.occupancy(t, "ill", 0.0, "healthy"))
    band = model.cb(
        t, "ill", s=0.0, from_state="healthy", method="bootstrap",
        n_boot=15, random_state=5,
    )  # fmt: skip
    np.testing.assert_allclose(
        band, percentile_interval(np.array(draws), 0.05), rtol=1e-6
    )
    # the refits are kept on the model for an integer seed
    assert (15, 5) in model._boot_refits


def test_regression_bootstrap_is_the_percentile_of_subject_refits():
    d, z = _illness_death(60, 12)
    d["Z"] = z
    fit = ParametricPanelMultiStateRegression.fit

    def fitted(rows):
        return _quiet(
            lambda: fit(**rows, transitions=ID, model=ExponentialPH)
        )

    model = fitted(d)
    t = np.array([3.0])
    draws = [
        fitted(_rows_of(d, drawn)).occupancy(t, [1.0], "ill", 0.0, "healthy")
        for drawn in _draws(60, 12, 6)
    ]
    band = model.cb(
        t, [1.0], "ill", s=0.0, from_state="healthy", method="bootstrap",
        n_boot=12, random_state=6,
    )  # fmt: skip
    np.testing.assert_allclose(
        band, percentile_interval(np.array(draws), 0.05), rtol=1e-6
    )


def test_a_transition_with_no_move_seen_is_refitted_not_left_out():
    """One unit is seen ill: a resample without it shows no move into
    ill or out of it between two visits, but a unit could have passed
    through ill unseen, so the refit has every transition, and is kept
    (counted where it does not reach a verified maximum)."""
    d, _ = _illness_death(25, 13, q=(0.04, 0.08, 0.5))
    fit = ParametricPanelMultiState.fit
    model = _quiet(lambda: fit(**d, transitions=ID, dist=Exponential))
    n_boot, seed = 12, 2
    shown = []
    draws = []
    for drawn in _draws(25, n_boot, seed):
        rows = _rows_of(d, drawn)
        m = _quiet(lambda: fit(**rows, transitions=ID, dist=Exponential))
        shown.append(observed_moves(m._panel))
        assert m.transitions.transitions == ID.transitions
        draws.append(m.occupancy([3.0], "dead", 0.0, "healthy"))
    assert any(np.any(c == 0) for c in shown)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        band = model.cb(
            [3.0], "dead", s=0.0, from_state="healthy",
            method="bootstrap", n_boot=n_boot, random_state=seed,
        )  # fmt: skip
    found = model._boot_refits[(n_boot, seed)]
    assert found.no_estimate == 0 and found.failed == 0
    assert len(found.fits) == n_boot
    np.testing.assert_allclose(
        band, percentile_interval(np.array(draws), 0.05), rtol=1e-6
    )


# -- refusals ---------------------------------------------------------------
def test_a_restored_model_refuses_the_bootstrap():
    data, _, _ = _two_state()
    model = _quiet(
        lambda: ParametricPanelMultiState.fit(
            **data, transitions=TWO, dist=Exponential
        )
    )
    back = ParametricPanelMultiState.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="method='bootstrap'.*from_dict"):
        back.cb(2.0, "alive", method="bootstrap")
    with pytest.raises(ValueError, match="method='bootstrap'.*from_dict"):
        back.length_of_stay_cb(2.0, "alive", method="bootstrap")
