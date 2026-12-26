"""Coverage of the parametric regressions' default bounds, function by
function.

Twelve models over the four families and accelerated life, each simulated
from itself, n = 200:

- ``WeibullPH``, ``ExponentialPH``, ``GammaPH``;
- ``WeibullAFT``, ``LogNormalAFT``, ``GammaAFT``;
- ``WeibullPO``, ``LogNormalPO``;
- ``WeibullAH``, ``ExponentialAH``;
- the accelerated-life Weibull with the ``Power`` and the
  ``InverseExponential`` (Arrhenius) life models.

The baselines are Weibull(10, 1.5), Exponential(0.1), Gamma(2, 0.2) and
LogNormal(2, 0.5); the covariates a 0/1 and a normal one with
coefficients 0.7 and -0.5 (for additive hazards, a 0/1 and the size of a
normal one with 0.05 and 0.03), asked about at Z = (1, 0.5). The
accelerated tests have a third or so of their units at each of three
stresses, shape 1.5: 1, 2 and 3 with life ``20 V^-1.2`` (asked about at
2), and 350, 375 and 400 with life ``exp(3000 / V) / 180`` (asked about at
375). Everything is censored uniformly on (0, 25).

The 95% Wald bounds checked, one line each: ``param_cb`` of every
parameter; ``cb`` on the survival, the hazard and the density at 6 (at 3
for the two exponential models: 6 is close to one over their rate, where
the density hardly changes with the rate and the Wald bound is too narrow,
which ``test_the_density_beside_its_highest_point`` is about);
``quantile_cb`` at 0.1 and 0.5; ``mean_cb``; ``rmst_cb`` to 15; and
``cs_cb``, survival for 3 more after 3. (``ff`` and ``Hf`` are the
survival's bound transformed, which the conformance suite checks.) The
true values come from each model's cumulative hazard in closed form
(``_functions.Truth``), not from the package.

1000 replicates a model, replicate ``r`` of model ``k`` from the seed
``[160102, k, r]``. The rule is ``check_coverage``'s: within three Monte
Carlo standard errors plus 0.01 of 0.95 (0.95 +- 0.031), a nan bound a
miss. The designs, seeds, replicates, points and the rule were fixed
before any run.
"""

import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.tests._helpers import random_right_censoring
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    Truth,
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/life_models.py",
    "surpyval/univariate/parametric/distributions/",
    "surpyval/univariate/regression/",
)

BETA = (0.7, -0.5)
ADDED = (0.05, 0.03)
ASKED = (1.0, 0.5)


# Each baseline's cumulative hazard and its inverse.
def _weibull(t):
    return (t / 10.0) ** 1.5


def _weibull_inv(h):
    return 10.0 * h ** (1 / 1.5)


def _exponential(t):
    return 0.1 * t


def _exponential_inv(h):
    return h / 0.1


def _gamma(t):
    return -stats.gamma.logsf(t, 2.0, scale=5.0)


def _gamma_inv(h):
    return stats.gamma.isf(np.exp(-h), 2.0, scale=5.0)


def _lognormal(t):
    with np.errstate(divide="ignore"):
        return -stats.norm.logsf((np.log(t) - 2.0) / 0.5)


def _lognormal_inv(h):
    return np.exp(2.0 + 0.5 * stats.norm.isf(np.exp(-h)))


BASELINES = {
    "Weibull": (_weibull, _weibull_inv, (10.0, 1.5)),
    "Exponential": (_exponential, _exponential_inv, (0.1,)),
    "Gamma": (_gamma, _gamma_inv, (2.0, 0.2)),
    "LogNormal": (_lognormal, _lognormal_inv, (2.0, 0.5)),
}
# {life model: (stresses, asked at, (a, n or b), 1 / life)}
LIVES = {
    "Power": (
        (1.0, 2.0, 3.0),
        2.0,
        (20.0, -1.2),
        lambda v: v**1.2 / 20.0,
    ),
    "InverseExponential": (
        (350.0, 375.0, 400.0),
        375.0,
        (-3000.0, 180.0),
        lambda v: 180.0 * np.exp(-3000.0 / v),
    ),
}
#: {registry case: (family, baseline or life model)}
MODELS = {
    "WeibullPH": ("PH", "Weibull"),
    "ExponentialPH": ("PH", "Exponential"),
    "GammaPH": ("PH", "Gamma"),
    "WeibullAFT": ("AFT", "Weibull"),
    "LogNormalAFT": ("AFT", "LogNormal"),
    "GammaAFT": ("AFT", "Gamma"),
    "WeibullPO": ("PO", "Weibull"),
    "LogNormalPO": ("PO", "LogNormal"),
    "WeibullAH": ("AH", "Weibull"),
    "ExponentialAH": ("AH", "Exponential"),
    "WeibullAL[Power]": ("AL", "Power"),
    "WeibullAL[InverseExponential]": ("AL", "InverseExponential"),
}
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_every_function[{name}]",
            name,
            (
                "param_cb",
                "cb:sf",
                "cb:hf",
                "cb:df",
                "quantile_cb:qf",
                "mean_cb",
                "rmst_cb",
                "cs_cb",
            ),
            "wald",
        )
        for name in (
            "WeibullPH",
            "ExponentialPH",
            "GammaPH",
            "WeibullAFT",
            "LogNormalAFT",
            "GammaAFT",
            "WeibullPO",
            "LogNormalPO",
            "WeibullAH",
            "ExponentialAH",
            "WeibullAL[Power]",
            "WeibullAL[InverseExponential]",
        )
    ),
    covers(
        "test_the_density_beside_its_highest_point",
        "ExponentialPH",
        "cb:df",
        "lr",
        "near one over the rate, where the Wald bound is too narrow",
    ),
)

pytestmark = pytest.mark.calibration

N = 200
REPS = smoke_reps(1000)
SEED = 160102
TAU, GIVEN, MORE = 15.0, 3.0, 3.0
PS = (0.1, 0.5)
UPPER = 2000.0  # (survival is below 1e-9 there for every model)


def _time(name):
    """When the survival, hazard and density are asked about."""
    return 3.0 if MODELS[name][1] == "Exponential" else 6.0


def _hazard(family, base, z):
    """``H(t | z)`` of a model: its definition."""
    if family == "AL":
        rate = LIVES[base][3](z)
        return lambda t: (rate * t) ** 1.5
    H = BASELINES[base][0]
    if family == "AH":
        return lambda t: H(t) + float(np.dot(z, ADDED)) * t
    phi = float(np.exp(np.dot(z, BETA)))
    if family == "PH":
        return lambda t: phi * H(t)
    if family == "AFT":
        return lambda t: H(phi * t)
    # Proportional odds: S / F = phi S0 / F0, so S = phi S0 / (phi S0 + F0)
    # and H = log(S0 + F0 / phi) + H0
    return lambda t: np.log(np.exp(-H(t)) - np.expm1(-H(t)) / phi) + H(t)


def _lives(rng, family, base):
    """``(times, covariates)`` drawn from a model."""
    e = rng.exponential(size=N)
    if family == "AL":
        stresses, _, _, rate = LIVES[base]
        v = np.array(stresses)[np.arange(N) % 3]
        return e ** (1 / 1.5) / rate(v), v[:, None]
    Z = np.column_stack([rng.binomial(1, 0.5, N), rng.normal(0, 1, N)])
    H, inverse, _ = BASELINES[base]
    if family == "AH":
        # H0(t) + (added) t = e, by bisection
        Z = np.abs(Z)
        added = Z @ np.array(ADDED)
        lo, hi = np.zeros(N), np.full(N, 1000.0)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            below = H(mid) + added * mid < e
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi), Z
    phi = np.exp(Z @ np.array(BETA))
    if family == "PH":
        return inverse(e / phi), Z
    if family == "AFT":
        return inverse(e) / phi, Z
    # S = u = exp(-e); S0 = u / (phi (1 - u) + u)
    u = np.exp(-e)
    return inverse(-np.log(u / (phi * (1 - u) + u))), Z


def _fitter(name):
    family, base = MODELS[name]
    if family == "AL":
        return sp.AcceleratedLife(sp.Weibull, getattr(sp.life_models, base))
    return getattr(sp, name)


def _design(name):
    """The covariates asked about, and the truth of every parameter."""
    family, base = MODELS[name]
    if family == "AL":
        _, asked, params, _ = LIVES[base]
        # (alpha is held at 1: the life model is the scale)
        return asked, {"beta": 1.5, **dict(zip(_life_names(base), params))}
    coefs = ADDED if family == "AH" else BETA
    names = getattr(sp, base).parameter_names
    truth = dict(zip(names, BASELINES[base][2]))
    return ASKED, {**truth, "coef_0": coefs[0], "coef_1": coefs[1]}


def _life_names(base):
    return ("a", "n") if base == "Power" else ("a", "b")


def _one(job):
    name, r = job
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    rng = np.random.default_rng([SEED, list(MODELS).index(name), r])
    t, Z = _lives(rng, *MODELS[name])
    x, c = random_right_censoring(t, rng, 25.0)
    model = _fitter(name).fit(x, Z, c=c)
    asked, params = _design(name)
    z = np.atleast_2d(asked)
    bounds = [model.param_cb(p) for p in params]
    bounds += [model.cb(_time(name), z, on=on) for on in ("sf", "hf", "df")]
    bounds += [model.quantile_cb(p, z) for p in PS]
    bounds += [model.mean_cb(z), model.rmst_cb(TAU, z)]
    bounds += [model.cs_cb(MORE, GIVEN, z)]
    return [np.ravel(b) for b in bounds]


@pytest.mark.parametrize("name", list(MODELS))
def test_every_function(name):
    asked, params = _design(name)
    life = Truth(_hazard(*MODELS[name], asked), UPPER)
    truth = {f"param_cb {k}": v for k, v in params.items()}
    t = _time(name)
    truth |= {f"{on}({t:g})": getattr(life, on)(t) for on in ("sf", "hf")}
    truth[f"df({t:g})"] = life.df(t)
    truth |= {f"quantile {p}": life.qf(p) for p in PS}
    truth["mean"] = life.mean()
    truth[f"rmst({TAU:g})"] = life.rmst(TAU)
    truth[f"cs({MORE:g} | {GIVEN:g})"] = life.cs(MORE, GIVEN)
    out = replicates(_one, [(name, r) for r in range(REPS)])
    labels = [f"{name} {what}" for what in truth]
    check_lines(with_truth(out, list(truth.values())), labels, 0.95)


FLAT_REPS = smoke_reps(300)
FLAT_SEED = 160105
#: Times, in units of one over the true rate.
BESIDE = (0.8, 1.2)


def _beside(job):
    method, r = job
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    rng = np.random.default_rng([FLAT_SEED, r])
    t, Z = _lives(rng, *MODELS["ExponentialPH"])
    x, c = random_right_censoring(t, rng, 25.0)
    model = sp.ExponentialPH.fit(x, Z, c=c)
    rate = _hazard(*MODELS["ExponentialPH"], ASKED)(1.0)
    return [
        np.ravel(model.cb(u / rate, [ASKED], on="df", method=method))
        for u in BESIDE
    ]


def test_the_density_beside_its_highest_point():
    """``ExponentialPH``'s density on each side of one over the true rate
    at Z = (1, 0.5), the time at which the density is highest in the rate
    and its derivative 0: at 0.8 and 1.2 of it, the same design, 300
    replicates, seed ``[160105, r]``. The likelihood-ratio bound is held
    to the rule. The Wald bound, whose width is that derivative's, is
    printed beside it and not checked: on 1,000 other samples it covered
    0.842 and 0.863 there. Fixed before any run.

    A first version asked at one over the rate itself (300 replicates,
    seed ``[160104, r]``) and was withdrawn: the true density is then the
    highest it can be, so the upper end of a right interval equals it and
    rounding decides which is larger. The likelihood-ratio bound "covered"
    0.037 there, and the Wald bound 1.000."""
    rate = _hazard(*MODELS["ExponentialPH"], ASKED)(1.0)
    truth = [rate * np.exp(-u) for u in BESIDE]
    lr, wald = (
        with_truth(
            replicates(_beside, [(method, r) for r in range(FLAT_REPS)]),
            truth,
        )
        for method in ("lr", "wald")
    )
    for k, u in enumerate(BESIDE):
        lower, upper = wald[:, k, 1], wald[:, k, 2]
        held = np.mean((lower <= truth[k]) & (truth[k] <= upper))
        print(f"ExponentialPH Wald df at {u} / rate (not checked): {held:.4f}")
    check_lines(
        lr, [f"ExponentialPH lr df at {u} / rate" for u in BESIDE], 0.95
    )
