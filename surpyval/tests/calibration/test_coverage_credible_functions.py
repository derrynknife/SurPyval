"""Coverage of the Bayesian fits' credible intervals of functions.

The other Bayesian studies check the intervals of the parameters. This one
takes the same scenarios -- their priors, designs, data and seeds, so the
same fits -- and checks the intervals people read off them: with the true
parameters drawn from the prior, a 90% credible interval of any function
of them holds its true value 90% of the time.

- ``Weibull`` (30% censored, weak priors, n = 20) and ``Exponential``
  (Gamma prior, 30% censored, n = 20), from ``test_sbc_bayes``: ``cri``
  on the survival, the failure probability, the cumulative hazard and the
  density at the prior's central median, and ``mean_cri``.
- ``WeibullPH``, ``WeibullPO`` and ``ExponentialAH``, from
  ``test_coverage_laplace_regression``; the distributional, zero-inflated,
  promotion-time and frailty Weibulls, from
  ``test_coverage_laplace_families``; and the Weibull mixture cure, from
  ``test_coverage_mixture_cure_bayes``: the same four functions at one
  time and ``quantile_cri`` at 0.1 (0.4 for the zero-inflated one, whose
  10% point is usually 0), at covariate 0.5 (1 for the cure model). The
  survival and the failure probability of the four from
  ``test_coverage_laplace_families`` are repeated with them.
- ``CrowAMSAA``, ``HPP`` and ``ProportionalIntensityHPP`` (at Z = 1), from
  ``test_sbc_recurrent_bayes``: ``cri`` on the expected events, the
  intensity and the instantaneous MTBF at half the time watched, and
  ``mtbf_cri`` there.
- ``ParametricCompetingRisks``, from ``test_sbc_competing_risks_bayes``:
  the all-cause survival and failure probability at 100, and
  ``param_cri`` of each cause's two parameters.

The true values come from each model's definition (``_functions.Truth``),
not from the package. 300 replicates each, the seeds those of the study
the scenario is from. The rule is ``check_coverage``'s: within three Monte
Carlo standard errors plus 0.01 of 0.90 (0.90 +- 0.062), a nan bound a
miss. A fit that refuses its data is left out, and a scenario may refuse
no more than the study it is from allows: none, or 10% of those from
``test_coverage_laplace_families``. The quantities, times, replicates and
the rule were fixed before any run of these intervals; the parameters'
results on the same fits were known.
"""

import functools
import warnings

import numpy as np
import pytest
from scipy.special import expit, logit

import surpyval as sp
from surpyval.tests.calibration import (
    test_coverage_laplace_families as families,
)
from surpyval.tests.calibration import (
    test_coverage_laplace_regression as regression,
)
from surpyval.tests.calibration import test_coverage_mixture_cure_bayes as cure
from surpyval.tests.calibration import test_sbc_bayes as plain
from surpyval.tests.calibration import test_sbc_competing_risks_bayes as risks
from surpyval.tests.calibration import test_sbc_recurrent_bayes as recurrent
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import Truth, replicates
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    check_rate,
    smoke_reps,
    smoke_run,
)
from surpyval.univariate.competing_risks import ParametricCompetingRisks

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/bayes/",
    "surpyval/diagnostics/",
    "surpyval/recurrent/",
    "surpyval/univariate/competing_risks/",
    "surpyval/univariate/parametric/",
    "surpyval/univariate/regression/",
)

ON = ("sf", "ff", "Hf", "df")
_CURVES = ("cri:sf", "cri:ff", "cri:Hf", "cri:df")
_COUNTS = ("cri:cif", "cri:iif", "cri:mtbf", "mtbf_cri")
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_credible_intervals_of_functions[{name}]",
            f"{name}[bayes]",
            (*_CURVES, "mean_cri"),
            "credible",
        )
        for name in ("Weibull", "Exponential")
    ),
    *(
        covers(
            f"test_credible_intervals_of_functions[{name}]",
            f"{name}[bayes]",
            (*_CURVES, "quantile_cri:qf"),
            "credible",
        )
        for name in (
            "WeibullPH",
            "WeibullPO",
            "ExponentialAH",
            "WeibullDistributional",
            "WeibullZeroInflated",
            "WeibullPromotionTimeCure",
            "WeibullFrailty",
            "WeibullMixtureCure",
        )
    ),
    *(
        covers(
            f"test_credible_intervals_of_functions[{name}]",
            f"{name}[bayes]",
            _COUNTS,
            "credible",
        )
        for name in ("CrowAMSAA", "HPP", "ProportionalIntensityHPP")
    ),
    covers(
        "test_credible_intervals_of_functions[ParametricCompetingRisks]",
        "ParametricCompetingRisks[bayes]",
        ("cri:sf", "cri:ff", "param_cri"),
        "credible",
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(300)
LEVEL = 0.90
ALPHA = 0.10
UPPER = 1e6


# --- the scenarios of the other studies ------------------------------------
# Each builder gives ``draw(r) -> (fit, answers)``: a function that makes
# replicate r's fit, and ``{label: (true value, model -> interval)}``.
def _plain(name):
    def draw(r):
        rng = np.random.default_rng(8100 + r)
        if name == "Exponential":
            a, b = plain.EXPONENTIAL_PRIOR
            theta = [float(rng.gamma(a, 1 / b))]
            priors = {"failure_rate": sp.Gamma.from_params([a, b])}
            data = plain._type_one(
                sp.Exponential, theta, 20, 0.3, rng, [a / b]
            )
            t, life = np.log(2) * b / a, Truth(lambda t: theta[0] * t, UPPER)
            mean = 1 / theta[0]
        else:
            dist, key, simulate, n = plain.SCENARIOS["Weibull 30% censored"]
            priors = plain.PRIORS[key]
            theta = plain._draw_prior(dist, priors, rng)
            centre = plain._centre(dist, priors)
            data = simulate(dist, theta, n, rng, centre)
            t = centre[0] * np.log(2) ** (1 / centre[1])
            life = Truth(lambda t: (t / theta[0]) ** theta[1], UPPER)
            mean = float(sp.Weibull.mean(*theta))
        answers = {on: (getattr(life, on)(t), _curve(on, t)) for on in ON}
        answers["mean"] = (mean, lambda m: m.mean_cri(alpha_ci=ALPHA))
        fitter = getattr(sp, name)
        return lambda: fitter.fit_bayes(**data, priors=priors), answers

    return draw


def _curve(on, t, *z):
    return lambda m: m.cri(t, *z, on=on, alpha_ci=ALPHA)


def _regression_answers(H, t, z, p):
    life = Truth(H, UPPER)
    out = {on: (getattr(life, on)(t), _curve(on, t, [[z]])) for on in ON}
    out[f"quantile {p}"] = (
        life.qf(p),
        lambda m: m.quantile_cri(p, [[z]], alpha_ci=ALPHA),
    )
    return out


def _H(name, theta, z):
    """``H(t | z)`` of each regression: its definition."""
    if name == "ExponentialAH":
        rate, coef = theta
        return lambda t: (rate + coef * z) * t
    a, b, *more = theta
    if name == "WeibullPH":
        return lambda t: (t / a) ** b * np.exp(more[0] * z)
    if name == "WeibullPO":
        phi = np.exp(more[0] * z)  # the survival odds' multiplier

        def odds(t):
            h = (t / a) ** b
            return h + np.log(np.exp(-h) - np.expm1(-h) / phi)

        return odds
    if name == "WeibullDistributional":
        scale, shape = a * np.exp(-more[0] * z), b * np.exp(more[1] * z)
        return lambda t: (t / scale) ** shape
    if name == "WeibullZeroInflated":
        f0, a_coef, f_coef = more
        dead = expit(logit(f0) + f_coef * z)
        scale = a * np.exp(-a_coef * z)
        return lambda t: (t / scale) ** b - np.log1p(-dead)
    if name == "WeibullPromotionTimeCure":
        ceiling = more[0] * np.exp(more[1] * z)
        return lambda t: -ceiling * np.expm1(-((t / a) ** b))
    if name == "WeibullFrailty":
        coef, variance = more  # the frailty averaged over
        return lambda t: (
            np.log1p(variance * (t / a) ** b * np.exp(coef * z)) / variance
        )
    assert name == "WeibullMixtureCure"
    p, a_coef, p_coef = more
    fails = expit(logit(p) + p_coef * z)
    scale = a * np.exp(-a_coef * z)
    return lambda t: -np.log1p(fails * np.expm1(-((t / scale) ** b)))


def _laplace_regression(name):
    spec = regression.SCENARIOS[name]
    fitter, priors, censor = spec["fitter"], spec["priors"], spec["censor"]()
    Z = regression.Z
    template = fitter.fit(np.linspace(10.0, 300.0, regression.N), Z)
    names = list(template.parameter_names)

    def draw(r):
        rng = np.random.default_rng(47100 + r)
        theta = regression._truth(priors, names, rng)
        life, _ = template.with_params(theta).random(1, Z, random_state=rng)
        x, c = np.minimum(life, censor), (life > censor).astype(int)
        return (
            lambda: fitter.fit_bayes(x, Z, c, priors=priors),
            _regression_answers(_H(name, theta, 0.5), 80.0, 0.5, 0.1),
        )

    return draw


def _laplace_family(name):
    spec = families.PRIOR_SCENARIOS[name]
    first = families.PRIOR_SEED + 1000 * list(families.PRIOR_SCENARIOS).index(
        name
    )
    p = 0.4 if name == "WeibullZeroInflated" else 0.1

    def draw(r):
        rng = np.random.default_rng(first + r)
        priors = spec["priors"]
        theta = np.array(
            [
                float(priors[k].random(1, random_state=rng)[0])
                for k in spec["names"]
            ]
        )
        data, more = spec["data"](theta, rng)
        return (
            lambda: spec["fitter"]().fit_bayes(*data, priors=priors, **more),
            _regression_answers(_H(name, theta, 0.5), 80.0, 0.5, p),
        )

    return draw


def _mixture_cure(name):
    truth, simulate, fit, names, seed, _ = cure.SCENARIOS["weibull-logit"]()

    def draw(r):
        rng = np.random.default_rng(seed + r)
        true = truth(rng)
        data = simulate(true, rng)
        H = _H(name, [true[k] for k in names], 1.0)
        return lambda: fit(data), _regression_answers(H, 10.0, 1.0, 0.1)

    return draw


# {model: (the scenario, half the time watched, true (events, intensity))}
PROCESSES = {
    "CrowAMSAA": (
        "crow-amsaa",
        500.0,
        lambda p, t: (
            (t / p["alpha"]) ** p["beta"],
            p["beta"] / t * (t / p["alpha"]) ** p["beta"],
        ),
    ),
    "HPP": ("hpp", 250.0, lambda p, t: (p["lambda"] * t, p["lambda"])),
    "ProportionalIntensityHPP": (
        "pi-hpp",
        150.0,
        lambda p, t: (
            p["lambda"] * np.exp(p["coef_0"]) * t,
            p["lambda"] * np.exp(p["coef_0"]),
        ),
    ),
}


def _process(name):
    scenario, t, curves = PROCESSES[name]
    truth, simulate, fit, _, seed, _ = recurrent.SCENARIOS[scenario]()
    z = ([1.0],) if name == "ProportionalIntensityHPP" else ()

    def draw(r):
        rng = np.random.default_rng(seed + r)
        true = truth(rng)
        data = simulate(true, rng)
        events, rate = curves(true, t)
        return lambda: fit(data), {
            "cif": (events, _curve("cif", t, *z)),
            "iif": (rate, _curve("iif", t, *z)),
            "mtbf": (1 / rate, _curve("mtbf", t, *z)),
            "mtbf_cri": (
                1 / rate,
                lambda m: m.mtbf_cri(*z, x=t, alpha_ci=ALPHA),
            ),
        }

    return draw


def _risks(name):
    priors, t = risks._priors(), risks.AT

    def param(cause, p):
        return lambda m: m.param_cri(cause, p, alpha_ci=ALPHA)

    def draw(r):
        rng = np.random.default_rng(risks.SEED + r)
        true = risks._truth(rng)
        x, e = risks._simulate(true, rng)
        sf = float(np.exp(-sum((t / a) ** b for a, b in true.values())))
        answers = {
            "sf": (sf, _curve("sf", t, None)),
            "ff": (1 - sf, _curve("ff", t, None)),
        }
        for cause, values in true.items():
            for p, value in zip(("alpha", "beta"), values):
                answers[f"{cause} {p}"] = (value, param(cause, p))
        return (
            lambda: ParametricCompetingRisks.fit_bayes(x, e, priors=priors),
            answers,
        )

    return draw


BUILDERS = {
    "Weibull": _plain,
    "Exponential": _plain,
    **dict.fromkeys(
        ("WeibullPH", "WeibullPO", "ExponentialAH"), _laplace_regression
    ),
    **dict.fromkeys(families.PRIOR_SCENARIOS, _laplace_family),
    "WeibullMixtureCure": _mixture_cure,
    **dict.fromkeys(PROCESSES, _process),
    "ParametricCompetingRisks": _risks,
}


@functools.cache
def _scenario(name):
    return BUILDERS[name](name)


def _one(job):
    """``{label: (true value, lower, upper)}``, or the refusal's words."""
    name, r = job
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    fit, answers = _scenario(name)(r)
    try:
        model = fit()
    except ValueError as error:
        return str(error)[:160]
    return {
        label: (value, *np.ravel(interval(model)))
        for label, (value, interval) in answers.items()
    }


@pytest.mark.parametrize("name", list(BUILDERS))
def test_credible_intervals_of_functions(name):
    out = replicates(_one, [(name, r) for r in range(REPS)])
    refused = [o for o in out if isinstance(o, str)]
    made = [o for o in out if not isinstance(o, str)]
    print(f"{name}: {len(refused)} of {REPS} refused")
    allowed = (
        families.PRIOR_REFUSED if name in families.PRIOR_SCENARIOS else 0.0
    )
    if smoke_run():
        check_rate(
            len(refused), REPS, allowed, f"{name} refused", 0.0, "upper"
        )
    else:
        assert len(refused) <= allowed * REPS, refused[:3]
    missed = []
    for label in made[0]:
        row = np.array([o[label] for o in made])
        assert row.shape == (len(made), 3)
        value, lo, hi = row[:, :1], row[:, 1:2], row[:, 2:]
        try:
            check_coverage(lo, hi, value, LEVEL, f"{name} {label}")
        except AssertionError as error:  # every line is printed
            missed.append(str(error))
    assert not missed, "\n".join(missed)
