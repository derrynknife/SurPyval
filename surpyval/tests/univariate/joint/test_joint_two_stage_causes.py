"""The two-stage fit of a joint model with failure modes, ``fit(..., e=,
how="two-stage")``.

Given each item's predicted path the likelihood of failures at known ages is
a product of one factor a mode, so stage two fits each mode by itself, the
other modes' failures as items still running. The checks: one mode is the fit
without modes exactly; it is where the joint fit starts; modes of equal
hazards have the pooled fit's shape and effect and half its hazard; the
estimates and their covariance are those of a likelihood of every mode
together written here, on paths predicted here and a dense grid of ages; and
what does not factor is refused.
"""

import functools
import json

import numpy as np
import pytest

import surpyval
from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
from surpyval.tests.univariate.joint._fleet import CENTRE, simulate_causes
from surpyval.univariate.joint import joint_ph
from surpyval.univariate.joint._markers import _STAGE_TWO_GTOL

ITEM = dict(markers={0: 3.0, 60: 3.4, 120: 3.9, 180: 4.3}, given=200)


@functools.cache
def _items():
    return simulate_causes(200, seed=21)[0]


def _arrays(items, entry=False):
    """The items as the arrays of ``fit``; with ``entry``, every third one
    under observation from half the age it left."""
    out = dict(x=[], c=[], e=[], markers=[], tl=[])
    for k, item in enumerate(items):
        running = item.right_censored is not None
        age = item.right_censored if running else item.observed
        out["x"].append(age)
        out["c"].append(int(running))
        out["e"].append(None if running else item.event_type)
        start = age / 2 if entry and k % 3 == 0 else 0.0
        out["tl"].append(start)
        out["markers"].append(
            {t: y for t, y in item.markers.items() if t >= start}
        )
    if not entry:
        del out["tl"]
    out["x"], out["c"] = np.array(out["x"], float), np.array(out["c"])
    return out


@functools.cache
def _quick():
    return WeibullJointPH.fit(
        **_arrays(_items()), how="two-stage", marker_reference=CENTRE
    )


def test_one_mode_is_the_fit_without_modes_exactly():
    data = _arrays(_items())
    e = [None if c else "wear" for c in data["c"]]
    none = dict(data, e=None)
    one = WeibullJointPH.fit(**dict(data, e=e), how="two-stage")
    plain = WeibullJointPH.fit(**none, how="two-stage")
    assert one.causes is None
    np.testing.assert_array_equal(one.params, plain.params)
    np.testing.assert_array_equal(one.covariance(), plain.covariance())


def test_it_is_where_the_joint_fit_starts(monkeypatch):
    class Started(Exception):
        pass

    seen = {}

    def caught(model, arrays, theta):
        seen["theta"] = theta
        raise Started

    monkeypatch.setattr(joint_ph, "_maximise", caught)
    with pytest.raises(Started):
        WeibullJointPH.fit(**_arrays(_items()), marker_reference=CENTRE)
    got = _quick()._theta()
    for name in ("mu", "L", "sigma", "log_alpha", "beta", "zeta"):
        np.testing.assert_allclose(
            np.asarray(got[name], float),
            np.asarray(seen["theta"][name], float),
            rtol=1e-9,
            atol=1e-12,
            err_msg=name,
        )


def test_modes_of_equal_hazards_have_half_the_pooled_one():
    # Every item twice, a failure once by each mode: each mode then has half
    # the failures over the same ages
    data = _arrays(_items())
    twice = {k: [*data[k], *data[k]] for k in ("x", "c", "markers")}
    e = [
        None if c else mode
        for mode in ("left", "right")
        for c in np.asarray(data["c"])
    ]
    pooled = WeibullJointPH.fit(**twice, how="two-stage")
    split = WeibullJointPH.fit(**twice, e=e, how="two-stage")
    p = dict(zip(pooled.parameter_names, pooled.params))
    s = dict(zip(split.parameter_names, split.params))
    se = dict(zip(split.parameter_names, split.standard_errors()))
    for mode in ("left", "right"):
        for name, want in (
            ("beta", p["beta"]),
            ("marker_effect", p["marker_effect"]),
            ("alpha", p["alpha"] * 2 ** (1 / p["beta"])),
        ):
            # each search ends within a thousandth of a standard error
            off = s[f"{mode}: {name}"] - want
            assert abs(off) < 2 * _STAGE_TWO_GTOL * se[f"{mode}: {name}"]
    ages = [250.0, 400.0]
    np.testing.assert_allclose(
        split.predict(**ITEM).sf(ages),
        pooled.predict(**ITEM).sf(ages),
        rtol=1e-4,
    )


def _plug_in(data, model):
    """The log-likelihood of every mode together, written from the model's
    definition: each item's line predicted from its readings (the normal
    posterior mean, by the marker part ``model`` reports), and the hazards
    summed over a dense grid of ages. A function of ``log alpha``, ``log
    beta`` and the effect of each mode in turn."""
    p = dict(zip(model.parameter_names, model.params))
    mean = np.array([p["a"], p["b"]])
    cross = p["corr_a_b"] * p["sd_a"] * p["sd_b"]
    D = np.array([[p["sd_a"] ** 2, cross], [cross, p["sd_b"] ** 2]])
    lines = []
    for readings in data["markers"]:
        t = np.array(list(readings), dtype=float)
        y = np.array(list(readings.values()), dtype=float)
        X = np.column_stack([np.ones_like(t), t])
        V = X @ D @ X.T + p["sd_noise"] ** 2 * np.eye(t.size)
        lines.append(mean + D @ X.T @ np.linalg.solve(V, y - X @ mean))
    a, b = np.array(lines).T
    end = np.asarray(data["x"], dtype=float)
    entry = np.asarray(data.get("tl", np.zeros(end.size)), dtype=float)
    # the middles of 4,000 steps over each item's ages under observation
    step = (end - entry) / 4000
    ages = entry[:, None] + step[:, None] * (np.arange(4000) + 0.5)
    marker = a[:, None] + b[:, None] * ages - CENTRE
    at_end = a + b * end - CENTRE
    which = np.array([model.causes.index(m) if m else -1 for m in data["e"]])

    def value(v):
        total = 0.0
        for k in range(len(model.causes)):
            alpha, beta, effect = (
                np.exp(v[3 * k]),
                np.exp(v[3 * k + 1]),
                v[3 * k + 2],
            )
            rate = beta / alpha * (ages / alpha) ** (beta - 1)
            rate = rate * np.exp(effect * marker)
            total -= np.sum(rate.sum(axis=1) * step)
            mine = which == k
            total += np.sum(
                np.log(beta / alpha)
                + (beta - 1) * np.log(end[mine] / alpha)
                + effect * at_end[mine]
            )
        return total

    return value


@pytest.mark.parametrize("entry", [False, True])
def test_the_estimates_and_covariance_are_a_dense_grids(entry):
    data = _arrays(_items(), entry)
    model = WeibullJointPH.fit(
        **data, how="two-stage", marker_reference=CENTRE
    )
    assert model.maximum == "not applicable"
    value = _plug_in(data, model)
    names = model.parameter_names
    first = names.index(f"{model.causes[0]}: alpha")
    found = model.params[first:].reshape(2, 3).copy()
    found[:, :2] = np.log(found[:, :2])
    v = found.ravel()
    h = np.tile([1e-3, 1e-3, 1e-3], 2)
    steps = np.diag(h)
    slope = np.array(
        [(value(v + s) - value(v - s)) / (2 * s.max()) for s in steps]
    )
    H = np.array(
        [
            [
                (
                    value(v + s + r)
                    - value(v + s - r)
                    - value(v - s + r)
                    + value(v - s - r)
                )
                / (4 * s.max() * r.max())
                for r in steps
            ]
            for s in steps
        ]
    )
    cov = np.linalg.inv(-H)
    # at its maximum to a hundredth of a standard error
    assert np.all(np.abs(cov @ slope) < 0.01 * np.sqrt(np.diag(cov)))
    # and with its standard errors, on the reported scales
    size = np.array([[np.exp(a), np.exp(b), 1.0] for a, b, _ in found])
    np.testing.assert_allclose(
        model.standard_errors()[first:],
        np.sqrt(np.diag(cov)) * size.ravel(),
        rtol=2e-3,
    )
    between = model.covariance()[first : first + 3, first + 3 :]
    np.testing.assert_allclose(between, 0.0, atol=1e-12)
    assert np.all(np.isnan(model.standard_errors()[:first]))


def test_it_predicts_bounds_says_and_saves():
    quick = _quick()
    assert quick.how == "two-stage"
    assert "standard errors understated" in repr(quick)
    p = quick.predict(**ITEM)
    ages = np.array([230.0, 300.0, 400.0])
    each = [np.asarray(p.cif(ages, cause)) for cause in quick.causes]
    np.testing.assert_allclose(sum(each), p.ff(ages), rtol=1e-6)
    low, high = np.asarray(p.cb(300.0)).ravel()
    assert low < float(p.sf(300.0)) < high
    again = surpyval.from_dict(json.loads(json.dumps(quick.to_dict())))
    np.testing.assert_array_equal(again.params, quick.params)
    np.testing.assert_allclose(again.predict(**ITEM).sf(ages), p.sf(ages))
    with pytest.raises(ValueError, match="two-stage"):
        quick.aic()


def test_what_ties_the_modes_together_is_refused():
    inspected = SurpyvalData.from_items(
        simulate_causes(150, seed=22, inspect=90.0)[0]
    )
    with pytest.raises(ValueError, match="in an interval.*how='MLE'"):
        WeibullJointPH.fit(inspected, how="two-stage")
    data = _arrays(_items())
    failed = np.flatnonzero(data["c"] == 0)
    unknown = list(data["e"])
    unknown[failed[0]] = unknown[failed[3]] = None
    with pytest.raises(ValueError, match="2 item.*unknown mode"):
        WeibullJointPH.fit(**dict(data, e=unknown), how="two-stage")
    with pytest.raises(ValueError, match=r"shared=\).*how='MLE'"):
        WeibullJointPH.fit(**data, how="two-stage", shared=["beta"])
    gone = {
        k: [v for v, c in zip(data[k], data["c"]) if c == 0]
        for k in ("x", "c", "e", "markers")
    }
    with pytest.raises(ValueError, match="right truncated"):
        WeibullJointPH.fit(**gone, tr=800.0, how="two-stage")


def test_covariates_enter_each_mode():
    rng = np.random.default_rng(23)
    data = _arrays(_items())
    Z = rng.normal(size=(len(data["x"]), 1))
    quick = WeibullJointPH.fit(**data, Z=Z, how="two-stage")
    se = dict(zip(quick.parameter_names, quick.standard_errors()))
    for mode in quick.causes:
        assert np.isfinite(se[f"{mode}: coef_0"])
    assert isinstance(_items()[0], ItemLifetime)
