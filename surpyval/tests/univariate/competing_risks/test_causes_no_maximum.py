"""Competing-risks regressions fitted over every cause together, on data
with no maximum because of one cause: refused before the search, by a proof
(``competing_risks/regression/_no_maximum.py``).

The proof is compared with likelihoods written out here, row by row. Seeds
and sizes were fixed before the first run. (The chances by which the units
of the shared frailty's test are drawn were changed once: at first nearly
all of its data were refused, or, of groups that survived, none.)
"""

import functools
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammaln

from surpyval import (
    CompetingRisksFrailty,
    Exponential,
    ExponentialPH,
    ParametricCompetingRisksRegression,
    Weibull,
    WeibullPH,
)
from surpyval.tests._helpers import quietly
from surpyval.univariate.competing_risks.regression import (
    shared_frailty,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

JOINT = ParametricCompetingRisksRegression.fit
SHARED = CompetingRisksFrailty.fit
#: How cause "a"'s log hazard is moved in the units with z = 0 and 1. (The
#: baseline takes in a constant, so each can be moved on its own.)
WAYS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]


def _lives(rng, entered=(0.0, 0.0), failing=0.2):
    """Units of two groups, seen in every way: ``(x_left, x_right, c, e, tl,
    z)``. In the second group failures from "a" are rare (``failing``), and
    are often found at the first inspection. ``entered``: the chances of
    having entered late in the two groups."""
    rows = []
    for i in range(int(rng.integers(7, 11))):
        z = i % 2
        tl = float(rng.integers(1, 4)) if rng.random() < entered[z] else 0.0
        a, b = np.sort(rng.choice(np.arange(8, 28), 2, replace=False)) / 2.0
        cause = "a" if rng.random() < (failing if z else 0.6) else "b"
        how = rng.choice([0, 1, -1, 2, 3], p=[0.4, 0.2, 0.2, 0.1, 0.1])
        if z and cause == "a" and rng.random() < 0.7:
            how = -1
        if how == 0:
            rows.append((a, a, 0, cause, tl, z))
        elif how == 1:
            rows.append((a, a, 1, None, tl, z))
        elif how == -1:
            rows.append((b, b, -1, cause, tl, z))
        elif how == 2:
            rows.append((a, b, 2, cause, tl, z))
        else:
            rows.append((b, b, -1, None, tl, z))
    # (each cause fails at two ages at the least)
    rows += [(2.5, 2.5, 0, "a", 0.0, 0), (6.5, 6.5, 0, "a", 0.0, 0)]
    rows = [
        tuple(float(v) if k in (0, 1, 4) else v for k, v in enumerate(r))
        for r in rows
    ]
    return rows + [(3.0, 3.0, 0, "b", 0.0, 0), (9.0, 9.0, 0, "b", 0.0, 1)]


def _columns(rows):
    left, right, c, e, tl, z = zip(*rows)
    causes = np.empty(len(rows), dtype=object)
    causes[:] = e
    return {
        "x": np.column_stack([left, right]).astype(float),
        "Z": np.array(z, dtype=float),
        "e": causes,
        "c": np.array(c),
        "tl": np.array(tl),
    }


@functools.lru_cache(maxsize=None)
def _row_log_like(row, own, other, moved):
    """A row's log-likelihood under independent Weibull causes, ``(scale,
    shape)`` of "a" (its log hazard moved by ``moved``) and of "b"."""
    left, right, c, cause, tl, _ = row
    laws = {"a": (*own, math.exp(moved)), "b": (*other, 1.0)}

    def H(k, t):
        scale, shape, up = laws[k]
        return up * (t / scale) ** shape

    def S(t):
        return math.exp(-H("a", t) - H("b", t))

    def f(t):
        return laws[cause][1] / t * H(cause, t) * S(t)

    if c == 0:
        p = f(left)
    elif c == 1:
        p = S(left)
    else:
        start = tl if c == -1 else left
        if cause is None:
            p = S(start) - S(right)
        else:
            p = quad(f, start, right, epsabs=0, epsrel=1e-10)[0]
    return math.log(p / S(tl))


def _joint_log_like(rows, law, moved):
    return [
        _row_log_like(row, law["a"], law["b"], moved[row[-1]]) for row in rows
    ]


def _always_rises(log_like):
    """Whether some way of moving cause "a" lowers no part of the
    log-likelihood (a row's, a group's) and raises one, at each of its steps
    and from each of three laws: one under which nearly every unit fails
    from "a" late, and one under which it does early."""
    laws = [
        {"a": (60.0, 1.3), "b": (12.0, 0.8)},
        {"a": (8.0, 2.5), "b": (9.0, 1.6)},
        {"a": (2.0, 1.2), "b": (6.0, 2.2)},
    ]
    for way in WAYS:
        steps = [
            np.diff(
                [
                    log_like(law, tuple(s * w for w in way))
                    for s in (0, 0.4, 1, 2)
                ],
                axis=0,
            )
            for law in laws
        ]
        if np.min(steps) > -1e-9 and all(
            np.all(np.max(step, axis=1) > 1e-6) for step in steps
        ):
            return True
    return False


class _Searched(Exception):
    """The search was reached: the data were not refused."""


@pytest.fixture
def refused(monkeypatch):
    """Whether a fit is refused for the sake of cause "a"'s covariates,
    without its search."""

    def reached(*args, **kwargs):
        raise _Searched

    monkeypatch.setattr(WeibullPH, "fit", reached)
    monkeypatch.setattr(shared_frailty, "_maximise", reached)

    def asked(fit, **data):
        try:
            quietly(fit, **data)
        except _Searched:
            return False
        except NoFiniteMaximumError as error:
            said = str(error)
        assert said.startswith("In the fit of cause ")
        assert "'coef_0' grows without bound" in said
        assert "Merge the group" in said and "penalizer" not in said
        return "cause 'a'" in said

    return asked


@pytest.mark.parametrize("late", [False, True], ids=["from 0", "late entry"])
def test_the_joint_fit_refuses_what_the_likelihood_says(late, refused):
    rng = np.random.default_rng([71, late])
    met = {True: 0, False: 0}
    for _ in range(30):
        rows = _lives(rng, (0.7, 0.7) if late else (0.0, 0.0))
        rises = _always_rises(
            lambda law, moved, rows=rows: _joint_log_like(rows, law, moved)
        )
        assert refused(JOINT, **_columns(rows)) == rises, rows
        met[rises] += 1
    assert min(met.values()) >= 5


def _shared_log_like(rows, groups, selects, theta, baselines, moved):
    """Each group's log-likelihood with a gamma frailty shared by its units
    on both causes."""
    k = 1 / theta
    out = []
    for g in np.unique(groups):
        total = D = H = A = 0.0
        for i in np.flatnonzero(groups == g):
            x, _, c, cause, tl, z = rows[i]
            up = {"a": math.exp(moved[z]), "b": 1.0}
            for name, (scale, shape) in baselines.items():
                H += up[name] * (x / scale) ** shape
                A += up[name] * (tl / scale) ** shape
            if c == 0:
                scale, shape = baselines[cause]
                total += math.log(up[cause] * shape / x * (x / scale) ** shape)
                D += 1
        if selects == "units":
            H, A = H - A, 0.0
        total += gammaln(k + D) - gammaln(k) + k * math.log(k)
        total -= (k + D) * math.log(k + H)
        # (divided by the group's chance of being kept)
        total -= k * math.log(k) - k * math.log(k + A)
        out.append(total)
    return out


@pytest.mark.parametrize("selects", [None, "units", "groups"])
def test_the_shared_frailty_refuses_what_the_likelihood_says(selects, refused):
    rng = np.random.default_rng([72, len(selects or "")])
    entered = {None: (0.0, 0.0), "units": (0.7, 0.7), "groups": (0.7, 0.1)}
    entered = entered[selects]
    met = {True: 0, False: 0}
    for _ in range(40):
        rows = [
            row if row[2] in (0, 1) else (row[0], row[0], 1, None, *row[4:])
            for row in _lives(rng, entered, 0.6)
        ]
        groups = rng.integers(0, 4, len(rows))
        groups[:2] = 0, 1
        data = _columns(rows)
        data["x"] = data["x"][:, 0]
        if selects is None:
            del data["tl"]
        else:
            data["entry_selects"] = selects
        rises = all(
            _always_rises(
                lambda law, moved, theta=theta, rows=rows: _shared_log_like(
                    rows, groups, selects, theta, law, moved
                )
            )
            for theta in (0.2, 1.5)
        )
        said = refused(SHARED, groups=groups, **data)
        if selects == "groups":
            # (a unit that entered late is held still, though the likelihood
            # may rise at the laws tried here)
            assert rises or not said, rows
        else:
            assert said == rises, rows
        met[said] += 1
    assert min(met.values()) >= 5


# -- failures at one age ----------------------------------------------------


def _one_age(at=6.0):
    """Every failure from "a" at one age, and no unit known to have been
    running after it."""
    return {
        "x": np.array([at, at, at, 2.0, 3.5, 5.0, 4.0, 1.5]),
        "Z": np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
        "e": np.array(["a", "a", "a", "b", "b", "b", None, "b"], object),
    }


GROUPS = [0, 0, 1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("how", ["joint", "shared frailty"])
def test_a_cause_that_fails_at_one_age_is_refused_by_name(how):
    data = _one_age()
    if how == "joint":
        # one failure from "b" found in a window, which starts before that
        # age (it can reach past it)
        x = np.column_stack([data["x"], data["x"]])
        x[4, 1] = 9.0
        c = [0, 0, 0, 0, 2, 0, 1, 0]
        fit = functools.partial(JOINT, **{**data, "x": x, "c": c})
        spared = {"model": {"a": ExponentialPH, "b": WeibullPH}}
    else:
        fit = functools.partial(SHARED, **data, groups=GROUPS)
        spared = {"distribution": {"a": Exponential, "b": Weibull}}
    with pytest.raises(NoFiniteMaximumError) as err:
        quietly(fit)
    said = str(err.value)
    assert said.startswith("In the fit of cause 'a': No finite maximum: every")
    assert "at the age 6, and no unit is known to have been running" in said
    # ... and what it says to do is something these fits take
    assert "baseline with no shape of its own" in said and "fixed" not in said
    assert np.isfinite(quietly(fit, **spared).neg_ll())


def test_windows_about_one_age_are_not_failures_at_it():
    """The middles of the windows are where the search starts, not the
    data: windows of "a" that share their middle were refused as "every
    failure is at the age 6"."""
    x = [[0, 12]] * 4 + [[4, 8]] * 2 + [[0, 1]] * 4 + [[1, 3]] * 4
    x += [[3, 5]] * 3 + [[4, 8]] * 3 + [[2, 2], [5, 5]]
    e = np.array(["a"] * 6 + ["b"] * 14 + [None] * 2, dtype=object)
    c = [2] * 20 + [1] * 2
    Z = np.tile([0.0, 1.0], 11)
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = JOINT(np.array(x, float), Z, e, c=c)
    assert model.maximum == "no finite maximum"
    assert not any("every failure is at" in str(w.message) for w in said)


def test_a_cause_whose_baseline_alone_has_no_maximum_can_be_fitted():
    """Alone, the failures from "a" say that the flatter the Weibull the
    better: every unit entered late, and they came soon after. With the
    covariate, and the frailty, there is a maximum."""
    rng = np.random.default_rng(73)
    n = 60
    groups = np.repeat(np.arange(12), 5)
    Z = np.tile([0.0, 1.0], n // 2)
    tl = np.where(Z == 1, 1.0, 10.0)
    up = rng.gamma(2.0, 0.5, 12)[groups]
    x = tl * (1 + rng.exponential(size=n) / (3 * up)) ** (1 / 1.5)
    e = np.where(rng.random(n) < 0.7, "a", "b").astype(object)
    e[rng.random(n) < 0.2] = None
    model = quietly(
        SHARED, x, Z, e, groups=groups, tl=tl, entry_selects="units"
    )
    assert model.maximum == "not proven"
    assert np.all(np.isfinite(model.params))


def test_a_resample_that_separates_is_counted_not_refused():
    """In a bootstrap the refits run as they did: one whose likelihood has
    no maximum is kept at its limit, and the bound says how many."""
    data = _one_age()
    data["x"] = np.array([6.0, 2.5, 4.5, 2.0, 3.5, 5.0, 7.0, 1.5])
    x, Z, e = (np.tile(data[k], 3) for k in ("x", "Z", "e"))
    x = x + np.repeat([0.0, 0.3, 0.7], 8)
    groups = np.repeat(np.arange(8), 3)
    model = quietly(SHARED, x, Z, e, groups=groups)
    with pytest.warns(UserWarning, match="bootstrap refits") as said:
        model.param_cb(
            "a: coef_0", method="bootstrap", n_boot=30, random_state=3
        )
    text = " ".join(str(w.message) for w in said)
    assert "NoFiniteMaximumError" not in text
