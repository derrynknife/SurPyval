"""Simulation-based calibration of the Bayesian fits made from a model's
own likelihood region: the panel multi-state models' and the software
reliability models', by the validation kit's template
(``surpyval/tests/bayes/kit.py``).

In words: the true parameters are drawn from the priors, data are
simulated from them, and the fit's posterior should then put the truth
below its ``p`` point in a share ``p`` of repetitions. The exact engines
are held to the kit's rules (50% and 90% coverage within three standard
errors, uniformity by Kolmogorov-Smirnov at 0.001, no fit refused). The
Laplace engine is held to the band every Laplace study of the package
uses, 0.90 +- 0.05 and 0.50 +- 0.09, with no uniformity test, and may
refuse 5% of fits (it refuses where its checks fail; what it refuses is
left out, so more would leave the study saying little). Each scenario, its
seed and its rule were fixed before the first run (25 Dec 2026), 300
repetitions each:

- ``jelinski-moranda``: ``N`` uniform on the whole numbers 10 to 60,
  ``phi`` log-normal about 0.012 (sigma 0.4), tested to 100: about 70% of
  the faults found. The sum over ``N`` (exact). ``N`` is a whole number,
  so the truth and the posterior are both spread evenly over plus or
  minus a half, which makes its posterior probability uniform. Seed
  1785100.
- ``littlewood-verrall``: 25 gaps; ``alpha`` log-normal about 3 (sigma
  0.5), ``beta0`` about 10 and ``beta1`` about 2 (sigma 0.4). The grid
  (exact). Seed 1785400.
- ``panel-exponential``: 40 units going from ok to worn to failed, seen
  at 0, 1, ..., 5; the rates log-normal about 0.15 and 0.4 (sigma 0.4).
  Laplace. Seed 1785700.
- ``panel-weibull``: 60 such units on the forward clock; scales
  log-normal about 6 and 3 (sigma 0.3), shapes about 1.3 and 1 (sigma
  0.25). Laplace. Seed 1786000.
- ``panel-regression``: 60 such units with constant rates, half with a
  covariate of 1; the rates as in ``panel-exponential``, the coefficients
  normal about 0 (sd 0.5). Laplace. Seed 1786300.

Results of the first full run (25 Dec 2026), the 50% and 90% coverage of
each parameter; every rule was met and no fit was refused:

- ``jelinski-moranda``: ``N`` 0.517, 0.883; ``phi`` 0.517, 0.907.
- ``littlewood-verrall``: ``alpha`` 0.493, 0.907; ``beta0`` 0.557, 0.943;
  ``beta1`` 0.533, 0.883.
- ``panel-exponential``: the rates 0.463, 0.873 and 0.440, 0.883. (All on
  the low side by chance: the exact posterior of the same 300 data sets,
  on a grid of the likelihood written out, covers 0.467, 0.883 and 0.437,
  0.883, and that of 4,000 others 0.499, 0.903 and 0.498, 0.897.)
- ``panel-weibull``: scales 0.487, 0.903 and 0.493, 0.897; shapes 0.560,
  0.917 and 0.553, 0.917.
- ``panel-regression``: rates 0.520, 0.917 and 0.463, 0.883; coefficients
  0.470, 0.887 and 0.480, 0.880.

The intervals that are not of a parameter (the chances of the states and
the time spent in them, the faults left, the failure rate now, the time to
the next failure) are counted on the same fits, under the rules of
``_bayes_quantities.py``, which were fixed after the run above and before
any of them was counted. Their results are there; the parameters' were the
same again in that run.

The data are simulated from the models' definitions, not with the
package's simulators.
"""

import types

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
)
from surpyval.recurrent import JelinskiMoranda, LittlewoodVerrall
from surpyval.tests.bayes import kit
from surpyval.tests.calibration import _bayes_quantities as quantities
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    smoke_reps,
    smoke_run,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/bayes/",
    "surpyval/multistate/_panel_likelihood.py",
    "surpyval/multistate/_parameter_cb.py",
    "surpyval/multistate/panel_bayes.py",
    "surpyval/multistate/parametric.py",
    "surpyval/multistate/parametric_panel.py",
    "surpyval/recurrent/software/",
    "surpyval/univariate/parametric/distributions/exponential.py",
    "surpyval/univariate/parametric/distributions/lognormal.py",
    "surpyval/univariate/parametric/distributions/normal.py",
    "surpyval/univariate/regression/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_sbc[jelinski-moranda]",
        "JelinskiMoranda[bayes]",
        "param_cri",
        "credible",
        part="phi; N with its whole numbers spread evenly over plus or "
        "minus a half",
    ),
    covers(
        "test_sbc[littlewood-verrall]",
        "LittlewoodVerrall[bayes]",
        "param_cri",
        "credible",
    ),
    covers(
        "test_sbc[panel-exponential]",
        "ParametricPanelMultiState[bayes]",
        "param_cri",
        "credible",
    ),
    covers(
        "test_sbc[panel-regression]",
        "ParametricPanelMultiStateRegression[bayes]",
        "param_cri",
        "credible",
    ),
    covers(
        "test_sbc[jelinski-moranda]",
        "JelinskiMoranda[bayes]",
        (
            "cri:cif",
            "cri:iif",
            "remaining_faults_cri",
            "current_rate_cri",
            "quantile_cri",
        ),
        "credible",
    ),
    covers(
        "test_sbc[littlewood-verrall]",
        "LittlewoodVerrall[bayes]",
        ("cri:next_failure_sf", "current_rate_cri", "quantile_cri"),
        "credible",
    ),
    covers(
        "test_sbc[panel-exponential]",
        "ParametricPanelMultiState[bayes]",
        ("occupancy_cri:occupancy", "length_of_stay_cri:length_of_stay"),
        "credible",
    ),
    covers(
        "test_sbc[panel-regression]",
        "ParametricPanelMultiStateRegression[bayes]",
        ("occupancy_cri:occupancy", "length_of_stay_cri:length_of_stay"),
        "credible",
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(300)
#: The Laplace studies' band.
LAPLACE = {
    "tolerance": {0.5: 0.09, 0.9: 0.05},
    "uniform": False,
    "allow_refused": 0.05,
}
CHAIN = [("ok", "worn"), ("worn", "failed")]


def _lognormal(median, sigma):
    return sp.LogNormal.from_params([np.log(median), sigma])


def _draw(rng, medians):
    return {
        k: float(m * np.exp(s * rng.standard_normal()))
        for k, (m, s) in medians.items()
    }


def _jelinski_moranda():
    end = 100.0
    priors = {"N": sp.prior.uniform(10, 60), "phi": _lognormal(0.012, 0.4)}

    def truth(rng):
        N = int(rng.integers(10, 61))
        out = _draw(rng, {"phi": (0.012, 0.4)})
        return {"N": N + rng.uniform(-0.5, 0.5), **out}

    def simulate(t, rng):
        found = rng.exponential(1.0 / t["phi"], int(np.round(t["N"])))
        return np.append(np.sort(found[found < end]), end)

    def fit(x):
        c = np.r_[np.zeros(x.size - 1), 1]
        model = JelinskiMoranda.fit_bayes(x, c, priors=priors)
        post = model.posterior
        spread = np.random.default_rng(x.size).uniform(
            -0.5, 0.5, len(post.weights)
        )
        points = post.points + np.stack([spread, 0 * spread], axis=1)
        return types.SimpleNamespace(
            model=model,
            posterior=types.SimpleNamespace(
                points=points,
                weights=post.weights,
                parameter_names=post.parameter_names,
                _exact=lambda name: None,
            ),
        )

    return truth, simulate, fit, ["N", "phi"], 1785100, {}


def _littlewood_verrall():
    medians = {"alpha": (3.0, 0.5), "beta0": (10.0, 0.4), "beta1": (2.0, 0.4)}
    priors = {k: _lognormal(*v) for k, v in medians.items()}

    def simulate(t, rng):
        psi = t["beta0"] + t["beta1"] * np.arange(1, 26)
        return rng.exponential(1.0 / rng.gamma(t["alpha"], 1.0 / psi))

    def fit(gaps):
        return LittlewoodVerrall.fit_bayes(gaps, gaps=True, priors=priors)

    return (
        lambda rng: _draw(rng, medians),
        simulate,
        fit,
        list(medians),
        1785400,
        {},
    )


def _visits(worn, failed):
    """Units seen at 0, 1, ..., 5, or to the first visit after they
    failed, from the times they wore and failed."""
    x, s, i = [], [], []
    for u, (a, b) in enumerate(zip(worn, failed)):
        for t in range(6):
            state = "ok" if t < a else "worn" if t < b else "failed"
            x.append(t)
            s.append(state)
            i.append(u)
            if state == "failed":
                break
    return dict(x=x, s=s, i=i, transitions=CHAIN)


NAMES = ("ok -> worn", "worn -> failed")
RATES = {
    f"{NAMES[0]}: failure_rate": (0.15, 0.4),
    f"{NAMES[1]}: failure_rate": (0.4, 0.4),
}


def _panel_exponential():
    priors = {k: _lognormal(*v) for k, v in RATES.items()}

    def simulate(t, rng):
        q, r = t.values()
        worn = rng.exponential(1 / q, 40)
        return _visits(worn, worn + rng.exponential(1 / r, 40))

    def fit(data):
        return ParametricPanelMultiState.fit_bayes(
            **data, dist=sp.Exponential, priors=priors
        )

    return (
        lambda rng: _draw(rng, RATES),
        simulate,
        fit,
        list(RATES),
        1785700,
        LAPLACE,
    )


def _panel_weibull():
    medians = {
        f"{NAMES[0]}: alpha": (6.0, 0.3),
        f"{NAMES[0]}: beta": (1.3, 0.25),
        f"{NAMES[1]}: alpha": (3.0, 0.3),
        f"{NAMES[1]}: beta": (1.0, 0.25),
    }
    priors = {k: _lognormal(*v) for k, v in medians.items()}

    def simulate(t, rng):
        a1, b1, a2, b2 = t.values()
        worn = a1 * rng.exponential(1, 60) ** (1 / b1)
        # (the hazard of failure runs on the time since the start)
        failed = a2 * ((worn / a2) ** b2 + rng.exponential(1, 60)) ** (1 / b2)
        return _visits(worn, failed)

    def fit(data):
        return ParametricPanelMultiState.fit_bayes(**data, priors=priors)

    return (
        lambda rng: _draw(rng, medians),
        simulate,
        fit,
        list(medians),
        1786000,
        LAPLACE,
    )


def _panel_regression():
    coefs = [f"{n}: z0" for n in NAMES]
    priors = {
        **{k: _lognormal(*v) for k, v in RATES.items()},
        **{k: sp.Normal.from_params([0.0, 0.5]) for k in coefs},
    }
    Z = np.arange(60) % 2

    def truth(rng):
        out = _draw(rng, RATES)
        return {
            **out,
            **{k: 0.5 * float(rng.standard_normal()) for k in coefs},
        }

    def simulate(t, rng):
        q, r, b, d = t.values()
        worn = rng.exponential(1 / (q * np.exp(b * Z)))
        data = _visits(worn, worn + rng.exponential(1 / (r * np.exp(d * Z))))
        return {**data, "Z": Z[np.asarray(data["i"])].astype(float)[:, None]}

    def fit(data):
        return ParametricPanelMultiStateRegression.fit_bayes(
            **data, model=sp.ExponentialPH, priors=priors
        )

    return truth, simulate, fit, [*RATES, *coefs], 1786300, LAPLACE


SCENARIOS = {
    "jelinski-moranda": _jelinski_moranda,
    "littlewood-verrall": _littlewood_verrall,
    "panel-exponential": _panel_exponential,
    "panel-weibull": _panel_weibull,
    "panel-regression": _panel_regression,
}


#: The intervals counted besides the parameters', on the same fits.
QUANTITIES = {
    "jelinski-moranda": quantities.jelinski_moranda,
    "littlewood-verrall": quantities.littlewood_verrall,
    "panel-exponential": quantities.panel,
    "panel-regression": quantities.panel_regression,
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_sbc(name):
    truth, simulate, fit, names, seed, rules = SCENARIOS[name]()
    also = quantities.Held(QUANTITIES.get(name, lambda t, data: {}))
    result = kit.sbc(truth, simulate, fit, names, REPS, seed, also)
    print(f"\n{name}: {kit.describe_sbc(result)}")
    also.check(
        name,
        exact=not rules,
        atoms=quantities.ATOMS if name == "jelinski-moranda" else (),
    )
    if smoke_run():
        # the intervals' coverage by the smoke rule; the PIT's uniformity
        # is the full run's
        refused = result["refused"]
        assert len(refused) <= np.ceil(
            rules.get("allow_refused", 0.0) * REPS
        ), refused[:3]
        for k, u in result["pit"].items():
            for level in (0.5, 0.9):
                hits = result["coverage"][k][level] * len(u)
                check_rate(hits, len(u), level, f"{name} {k} {level:.0%}", 0.0)
        return
    kit.check_sbc(result, **rules)
