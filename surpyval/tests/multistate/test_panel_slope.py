"""The slope of the panel likelihood from one pass back over the visits
(``panel._Likelihood.with_slope``), against the one that the fits take: every
derivative of every gap, carried forward (``_Likelihood.__call__``, itself held
to differences and to msm's in ``test_panel.py``)."""

import numpy as np
import pytest

from surpyval.multistate import (
    PanelMultiState,
    PanelMultiStateRegression,
    _panel_bounds,
    panel,
)
from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.warnings import ignoring_warnings

BACK = [("ok", "worn"), ("worn", "ok"), ("ok", "failed"), ("worn", "failed")]


def _visits(n=60, seed=8, start="ok"):
    """Visits half a unit to two apart, some states not known (``"?"``), a
    failure seen at its time."""
    rng = np.random.default_rng(seed)
    x, s, i, Z, timed = [], [], [], [], []
    for unit in range(n):
        z = [float(rng.integers(0, 2)), rng.normal()]
        rates = np.array([0.5, 0.4, 0.05, 0.3]) * np.exp(0.4 * z[0])
        state = "worn" if start is None and rng.random() < 0.4 else "ok"
        t, seen = 0.0, 0.0
        for look in np.cumsum(rng.uniform(0.5, 2.0, 6)):
            x.append(seen), s.append(state), i.append(unit)
            Z.append(z), timed.append("panel")
            while state != "failed":
                out = [k for k, move in enumerate(BACK) if move[0] == state]
                stay = rng.exponential(1.0 / rates[out].sum())
                if t + stay > look:
                    break
                t += stay
                k = rng.choice(out, p=rates[out] / rates[out].sum())
                state = BACK[k][1]
            if state == "failed":
                x.append(t), s.append(state), i.append(unit)
                Z.append(z), timed.append("exact_entry")
                break
            t = seen = look
    s = np.array(s, dtype=object)
    s[rng.random(len(s)) < 0.05] = "?"
    # (a failure is known, and so is where a unit begins)
    first = np.r_[True, np.diff(i) != 0]
    s[np.array(timed) == "exact_entry"] = "failed"
    s[first & (s == "?")] = "ok"
    return dict(
        x=np.array(x),
        s=s,
        i=np.array(i),
        obstype=np.array(timed),
        transitions=BACK,
        censored={"?": ["ok", "worn"]},
    ), np.array(Z)


MISREAD = {("ok", "worn"): None, ("worn", "ok"): None}


def _model(kind):
    d, Z = _visits(start=None if "read" in kind else "ok")
    with fit_anyway(), ignoring_warnings():
        if kind == "plain":
            return PanelMultiState.fit(**d)
        if kind == "periods":
            return PanelMultiState.fit(**d, pci=[1.5, 3.0])
        if kind == "covariates":
            return PanelMultiStateRegression.fit(Z=Z, shared=[1], **d)
        if kind == "misread":
            return PanelMultiState.fit(**d, misclassification=MISREAD)
        return PanelMultiStateRegression.fit(
            Z=Z[:, :1],
            misclassification=MISREAD,
            misclassification_covariates=[0],
            initial_covariates=[0],
            initial_probabilities="estimate",
            **d,
        )


KINDS = ["plain", "periods", "covariates", "misread", "misread, covariates"]


@pytest.mark.parametrize("kind", KINDS)
def test_the_slope_is_the_one_of_the_fit(kind):
    """Near the fit and far from it: the same to rounding."""
    model = _model(kind)
    lik = model._likelihood()
    assert np.any(lik.kind == panel._ENTRY)
    assert (lik.hidden is not None) == ("misread" in kind)
    rng = np.random.default_rng(1)
    for spread in (0.0, 0.1, 0.1, 1.5, 1.5, 1.5):
        theta = model._theta + spread * rng.normal(size=model._theta.size)
        f, g = lik(theta)
        lik._cache.clear()
        assert lik._back(theta) is not None
        value, slope = lik.with_slope(theta)
        np.testing.assert_allclose(value, f, rtol=1e-11)
        # (at the maximum each is what is left of terms that cancel, of the
        # size of the log-likelihood)
        np.testing.assert_allclose(slope, g, rtol=1e-9, atol=1e-12 * abs(f))


def test_a_move_seen_at_its_time():
    """``"exact"``: no other move in the gap before it, and a stay at the
    last visit."""
    d = dict(
        x=[0.0, 1.2, 3.0, 0.0, 2.0, 0.0, 0.7, 1.9],
        s=["ok", "worn", "failed", "ok", "ok", "ok", "worn", "worn"],
        i=[1, 1, 1, 2, 2, 3, 3, 3],
        obstype=["exact"] * 8,
        transitions=[("ok", "worn"), ("ok", "failed"), ("worn", "failed")],
    )
    with fit_anyway(), ignoring_warnings():
        model = PanelMultiState.fit(**d)
    lik = model._likelihood()
    assert np.all(lik.kind == panel._EXACT)
    theta = np.array([-0.3, -1.2, 0.4])
    f, g = lik(theta)
    value, slope = lik._back(theta)
    np.testing.assert_allclose(value, f, rtol=1e-13)
    np.testing.assert_allclose(slope, g, rtol=1e-12)


def test_where_the_rates_are_too_large_the_fits_way_is_taken():
    """At a fast exchange a slope is a small difference of large numbers; and
    a chance of 0 has none."""
    lik = _model("plain")._likelihood()
    for theta in ([25.0, 25.0, -3.0, -1.0], [40.0, -40.0, -900.0, -900.0]):
        theta = np.array(theta)
        assert lik._back(theta) is None
        f, g = lik(theta)
        value, slope = lik.with_slope(theta)
        assert value == f
        np.testing.assert_array_equal(slope, g)


@pytest.mark.parametrize("kind", ["plain", "covariates"])
def test_the_bounds_are_those_of_the_other_slope(kind, monkeypatch):
    model = _model(kind)
    k = 1
    name = model.parameter_names[k]
    used = []
    real = panel._Likelihood._back
    monkeypatch.setattr(
        panel._Likelihood,
        "_back",
        lambda self, theta: used.append(1) or real(self, theta),
    )
    with ignoring_warnings():
        got = np.array(model.param_cb(name, method="lr"))
        assert used
        monkeypatch.setattr(
            panel._Likelihood, "with_slope", panel._Likelihood.__call__
        )
        want = np.array(_model(kind).param_cb(name, method="lr"))
    away = np.abs(want - model.params[k])
    assert np.all(np.isfinite(want)) and np.all(
        np.abs(got - want) < 1e-6 * away
    )


def test_a_fit_takes_its_own_way(monkeypatch):
    """A fit's path, and so what it reports of a likelihood without a
    maximum, does not depend on the rounding of another slope."""

    def not_here(self, theta):
        raise AssertionError("the bounds' slope in a fit")

    monkeypatch.setattr(panel._Likelihood, "with_slope", not_here)
    model = _model("plain")
    assert model.maximum in ("verified", "not proven")
    assert _panel_bounds._Closed(model).start.size == 4
