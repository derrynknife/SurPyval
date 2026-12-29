"""Every maximum-likelihood fit reports and verifies its maximum
(principles 12 and 13).

A fit that maximises a likelihood -- a parametric distribution, a
mixture, a parametric or semi-parametric regression, a frailty model, a
competing-risks model, a recurrence process, a copula, a degradation
process or destructive degradation model -- records what it
reached as its model's ``maximum``, one of
``surpyval.utils.no_maximum.MAXIMUM_STATES``. For every registered case
whose fit is a likelihood maximisation, and for its time-varying
covariate fit where its fitter has one, the property checks that

- the fitted model's ``maximum`` is what a fit can reach: ``"verified"``,
  ``"not proven"``, ``"unverified"`` or ``"no finite maximum"``, or
  ``"local maximum"``
  (``"unknown"`` is only for a
  model restored from a dictionary saved without it, ``"not applicable"``
  for parameters that do not come from a likelihood);
- the fit warned that it "did not reach a verified maximum" exactly when
  ``maximum`` is ``"unverified"`` (``warn_unverified``; a few fitters say
  so in their own words, :data:`OWN_WORDS`), and "No finite maximum"
  exactly when it is ``"no finite maximum"`` (``warn_no_maximum``);
- the fit has a proof (``maximum_gap``, the most its log-likelihood can
  be below the maximum: at most 1e-6) exactly when ``maximum`` is
  ``"verified"``, and a saved model keeps both;
- what it says of whether there is a maximum at all agrees with it:
  ``maximum_exists`` is ``True`` where the fit is ``"verified"``, no proof
  says otherwise there, and a saved model says the same
  (``utils.maximum_check``). ``"no finite maximum"`` says where a search
  ended, and is not said where a maximum is shown to exist;
- where ``maximum`` is ``"verified"``, ``"not proven"`` or
  ``"local maximum"``, an independent check at the
  reported parameters passes: the gradient of the model's own negative
  log-likelihood, scaled per observation and by each parameter's size,
  is ~0 and its Hessian positive definite (``is_local_minimum``). The
  check is made in the unconstrained space the fitter searches (see each
  ``_search_*`` function): the univariate fit's own search vector and
  transforms, the regression fits' (``bounds_convert``), and for the
  others the log of a positive parameter, the logit of a probability and
  a coefficient as it is. A parameter on a boundary of its space where
  that is the maximum -- a frailty variance of 0, where the model is the
  one without frailty -- is held out of the check, and the likelihood
  must not rise as it moves off the boundary instead. A covariate
  coefficient is measured in its own covariate's units
  (``coefficient_floor``): its least unit is ``1 / range(Z_j)`` where
  that range is below 1 or above 100, so that the check means the same
  whatever units a covariate is recorded in.

The fixture's fit is checked, and so is the starved fit of the
convergence property (``Case.starve``), which reaches the other states:
it must say what it reached in the same way. So is the fit with every
covariate in millionths of its units (#577), where a coefficient's
gradient is a millionth of what it was at its start of 0: below an
absolute tolerance, which a search and a check in fixed units met at
once. So is the fit with every covariate in units of 1e4 (#606, #612):
it reaches the maximum the fit in the covariates' own units does.
Cases whose estimate is
not a likelihood maximisation are excluded with the reason
(``registry_families.NOT_A_LIKELIHOOD_FIT`` and the case's
``exclude``).
"""

import functools
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad, hessian, jacobian
from scipy.optimize import minimize

import surpyval as sp
from surpyval.tests.conformance import leaks
from surpyval.tests.conformance.far import check_far, reached
from surpyval.tests.conformance.registry import (
    CASE_BY_NAME,
    CASES,
    REGRESSION,
    reg_data,
    tvc_path,
)
from surpyval.univariate.parametric.fitters import (
    OPTIMUM_GTOL,
    bounds_convert,
    is_local_minimum,
    numerical_derivatives,
    search_floor,
)
from surpyval.utils.covariates import coefficient_floor
from surpyval.utils.maximum_check import asked
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    AT_A_MAXIMUM,
    MAXIMUM_STATES,
    NoFiniteMaximumError,
    fit_anyway,
    ordinary_maximum,
)

UNVERIFIED = "did not reach a verified maximum"
NO_MAXIMUM = "No finite maximum"
FITTED = (*AT_A_MAXIMUM, "unverified", "no finite maximum")

# Fitters that say a search did not reach a verified maximum in their own
# words, each saying why (the state is "unverified" all the same).
OWN_WORDS = {
    # The univariate MLE that fell back to its starting point
    "MLE Failed": "the univariate search returned its start",
    # The parametric additive hazards fit that ended on the boundary of its
    # support (#828), or at the positivity boundary, short of the maximum
    # for all its search knows
    "may also have stopped short": "the additive hazards boundaries",
    # An accelerated life fit with fewer stress levels than parameters
    "is not identifiable": "a ridge of accelerated life parameters",
}

# What a fit says that is held on the boundary of its support, H = 0 at an
# observation: its ``held_at`` is not None.
HELD = "ended on the boundary of the model's support"

# Cases whose verified maximum has no gradient to check, and why.
NOT_DIFFERENTIABLE = {
    "Uniform": (
        "the maximum is on the sample's extremes, the support's ends, "
        "where the likelihood is not differentiable"
    ),
    "Uniform[censored]": "the first age is that of the first failure",
    "Binomial": "the number of trials is an integer parameter",
    "JelinskiMoranda": (
        "the number of faults is a whole number: the fit is the best of "
        "them, found exactly, with the rate in closed form"
    ),
    "FixedEventProbability": (
        "a closed-form share of events, of a distribution with no hazard "
        "for the general likelihood to read"
    ),
    "ExactEventTime": (
        "the likelihood is flat between the censoring times on either "
        "side of the estimate (a point mass)"
    ),
}


def _said(fit: Callable[[], Any]) -> tuple[Any, list[str]]:
    """``fit()`` and the deliberate warnings it gave."""
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with leaks.deliberate() as found:
            model = fit()
    return model, [message for _, message in found]


def _check_the_proof(model, state):
    """``"verified"`` is what is proven: the fit has its proof, the most
    its log-likelihood can be below the maximum, exactly where it says so,
    and keeps both in a saved model. So does each model it is made of: one
    that took its parameters from a joint fit has no proof of its own."""
    gap = getattr(model, "maximum_gap", None)
    assert (gap is not None) == (
        state == "verified"
    ), f"maximum={state!r} with maximum_gap={gap!r}"
    assert gap is None or 0.0 <= gap <= PROVEN_WITHIN
    parts = getattr(model, "models", None)
    for part in parts.values() if isinstance(parts, dict) else ():
        said = getattr(part, "maximum", None)
        held = getattr(part, "maximum_gap", None)
        assert (held is not None) == (
            said == "verified"
        ), f"a part's maximum={said!r} with maximum_gap={held!r}"
    if hasattr(model, "to_dict"):
        saved = sp.from_dict(model.to_dict())
        again = getattr(saved, "maximum_gap", None)
        assert (saved.maximum, again is None) == (state, gap is None)
        # (a model that keeps its data is fitted again from them)
        assert gap is None or again == pytest.approx(gap, abs=1e-12)


def _check_existence(model, state):
    """Whether there is a maximum at all, which is known of more fits than
    are proven to be at it."""
    exists = model.maximum_exists
    assert exists in (True, False, None)
    if state == "verified":
        assert exists is True, "verified, and no maximum known to exist"
        assert asked(model).exists is not False, "a proof says there is none"
    if state == "no finite maximum":
        assert exists is not True, "it is said that there is none, and shown"
    if hasattr(model, "to_dict"):
        saved = sp.from_dict(model.to_dict())
        assert saved.maximum_exists is exists


def _check(case, model, said, data, short=np.inf):
    """The property for ``model``, fitted with the warnings ``said``;
    ``data`` is the case's fixture, or ``None`` for a starved fit, whose
    data only the starve knows (a family whose check needs the fixture --
    the model keeps neither its data nor its likelihood -- is then not
    checked independently). ``short`` is how far its log-likelihood is
    known to be below the maximum: a fit proven to be within
    ``maximum_gap`` of it can still be on a slope that this check sees."""
    state = getattr(model, "maximum", None)
    assert state in MAXIMUM_STATES, f"maximum is {state!r}"
    assert state in FITTED, (
        f"a likelihood fit reports maximum={state!r}: it should say "
        f"whether it reached a verified maximum, one of {FITTED}"
    )
    unverified = any(
        UNVERIFIED in m or any(w in m for w in OWN_WORDS) for m in said
    )
    no_maximum = any(m.startswith(NO_MAXIMUM) for m in said)
    assert unverified == (state == "unverified"), (
        f"maximum={state!r} but the fit "
        f"{'warned' if unverified else 'did not warn'} that it did not "
        f"reach a verified maximum: {said}"
    )
    assert no_maximum == (state == "no finite maximum"), (
        f"maximum={state!r} but the fit "
        f"{'warned' if no_maximum else 'did not warn'} 'No finite "
        f"maximum': {said}"
    )
    _check_the_proof(model, state)
    _check_existence(model, state)
    held = getattr(model, "held_at", None)
    if getattr(model, "_joint", None) is None:
        # (transitions fitted together do not know)
        assert any(HELD in m for m in said) == (
            held is not None
        ), f"held_at={held!r}, but the fit said: {said}"
    assert ordinary_maximum(model) == (state in AT_A_MAXIMUM and held is None)
    if state not in AT_A_MAXIMUM or case.name in NOT_DIFFERENTIABLE:
        return
    gap = getattr(model, "maximum_gap", None)
    if gap is not None and short <= gap:
        return
    searches = SEARCHES[type(model).__name__](model, data)
    for search in searches or ():
        assert search.verified(), (
            f"maximum={state!r}, but the reported parameters are not a "
            "verified maximum of the model's likelihood: " + search.why()
        )


def _params(key, where=None, slow=False):
    """The cases of the property, marked with their known failures of
    ``key`` ("maximum", "maximum[starved]" or "maximum[tvc]"), and
    ``slow`` where the case's refits are, or for every case."""
    out = []
    for case in CASES:
        if not case.applies("maximum") or key in case.exclude:
            continue
        if where is not None and not where(case):
            continue
        marks = []
        if slow or case.is_slow("maximum"):
            marks.append(pytest.mark.slow)
        if key in case.xfail:
            marks.append(
                pytest.mark.xfail(strict=True, reason=case.xfail[key])
            )
        out.append(pytest.param(case, id=case.name, marks=marks))
    return out


@functools.cache
def _own_fit(name):
    """The fit of a case to its own data, and what it said: made once for the
    tests that read it."""
    case = CASE_BY_NAME[name]
    return _said(lambda: case.fit(case.data()))


@pytest.mark.parametrize("case", _params("maximum"))
def test_a_fit_says_what_it_reached(case):
    data = case.data()
    model, said = _own_fit(case.name)
    _check(case, model, said, data)
    if reached(case):
        # (here, as the fit is made: #1993)
        check_far(case, model, SEARCHES[type(model).__name__](model, data))


@pytest.mark.parametrize("max_iter", [1000, 1])
def test_a_turnbull_of_the_kaplan_meier_kind_says_what_it_reached(max_iter):
    """The option that is the most likely distribution (the registered case
    is the default, Fleming-Harrington, which is not)."""
    (case,) = (case for case in CASES if case.name == "Turnbull")
    data = case.data()
    model, said = _said(
        lambda: sp.Turnbull.fit(
            **data, turnbull_estimator="Kaplan-Meier", max_iter=max_iter
        )
    )
    _check(case, model, said, data)
    assert model.maximum == "verified"


# The starved fits are the convergence property's, which the pull-request
# job runs; their states are checked in the full suite (two thirds of this
# module's time).
@pytest.mark.parametrize(
    "case",
    _params("maximum[starved]", lambda c: c.starve is not None, slow=True),
)
def test_a_starved_fit_says_what_it_reached(case):
    try:
        model, said = _said(lambda: case.starve(case.data()))
    except ValueError:
        return  # refused, saying why (the convergence property)
    _check(case, model, said, None)


def _tvc(case):
    return case.paths.get("fit_tvc") or tvc_path(case)


@pytest.mark.parametrize(
    "case", _params("maximum[tvc]", lambda c: _tvc(c) is not None)
)
def test_a_tvc_fit_says_what_it_reached(case):
    data = case.data()
    model, said = _said(lambda: _tvc(case)(data))
    _check(case, model, said, data)


#: The factor the covariates are multiplied by in the small-scale fit.
SMALL_SCALE = 1e-6


def _small_scale(case):
    data = case.data()
    Z = np.asarray(data[case.covariates], dtype=float)
    return {**data, case.covariates: Z * SMALL_SCALE}


# A covariate in millionths of its units: an Arrhenius 1/T in kelvin spans
# 3e-4, and a WeibullPH fit to it stopped at its start and reported a
# verified maximum (#577). The time-varying fit takes the same search.
@pytest.mark.parametrize(
    "case",
    _params("maximum[small-scale]", lambda c: c.covariates is not None),
)
def test_577_a_small_scale_covariate_fit_says_what_it_reached(case):
    data = _small_scale(case)
    model, said = _said(lambda: case.fit(data))
    _check(case, model, said, data)


@pytest.mark.parametrize(
    "case",
    _params(
        "maximum[small-scale tvc]",
        lambda c: c.covariates is not None and _tvc(c) is not None,
        slow=True,
    ),
)
def test_577_a_small_scale_covariate_tvc_fit_says_what_it_reached(case):
    data = _small_scale(case)
    model, said = _said(lambda: _tvc(case)(data))
    _check(case, model, said, data)


#: The factor the covariates are multiplied by in the large-scale fit.
LARGE_SCALE = 1e4


def _neg_ll(model):
    """The maximised negative log-likelihood the fit reports, or ``None``
    where it reports none (a Fine-Gray competing-risks model: the sum of
    its causes' then)."""
    try:
        return float(model.neg_ll())
    except (AttributeError, ValueError):
        fg = getattr(model, "_fg_models", None)
        return None if fg is None else sum(m.neg_ll() for m in fg.values())


# A covariate in units of 1e4 (a date in days, an income): exp(beta'Z)
# overflowed at the first step of the Fine-Gray search, and the fit failed
# with "SVD did not converge" (#606). A covariate's units must not change
# the maximised likelihood (principle 6): a fit that reaches a verified
# maximum in the covariates' own units reaches it, verified, in units of
# 1e4 too. Searched in units of 1, 14 of these fits stopped up to 0.023
# short of it and said so (#612).
@pytest.mark.parametrize(
    "case",
    _params("maximum[large-scale]", lambda c: c.covariates is not None),
)
def test_612_a_large_scale_covariate_fit_reaches_the_maximum(case):
    data = case.data()
    Z = np.asarray(data[case.covariates], dtype=float)
    scaled = {**data, case.covariates: Z * LARGE_SCALE}
    model, said = _said(lambda: case.fit(scaled))
    _check(case, model, said, scaled)
    reference, _ = _own_fit(case.name)
    if reference.maximum not in AT_A_MAXIMUM:
        return
    assert model.maximum == reference.maximum, said
    if _neg_ll(model) is not None:
        assert _neg_ll(model) == pytest.approx(_neg_ll(reference), rel=1e-8)


def _corner(data):
    """The regression fixture with every event at ``Z = (0, 0)`` and the
    censored rows spread over the other three corners of the unit square:
    any direction of the quadrant that lowers those rows' hazard (or
    lengthens their lives) raises the likelihood, so both coefficients
    run off together, whatever the family's baseline (the events' cell is
    at the origin, so no intercept is needed to hold it)."""
    c = np.asarray(data["c"])
    Z = np.zeros((c.size, 2))
    cells = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Z[c == 1] = cells[np.arange(np.sum(c == 1)) % 3]
    return {**data, "Z": Z}


def _log_linear(case):
    # The parametric PH, AFT and PO fits and the log-linear accelerated
    # life model on the regression fixture. (The additive hazards
    # likelihood rises without bound in its own ways, through a hazard
    # that goes negative at censored rows, #376.)
    return (
        case.interface == REGRESSION
        and case.data is reg_data
        and case.model_class
        in (
            "surpyval.univariate.regression.ParametricRegressionModel",
            "surpyval.univariate.regression.DistributionalRegressionModel",
        )
        and not case.name.endswith("AH")
    )


# All the failures in one cell of a two-stress test: a WeibullAFT reached
# coefficients of -52674 and 70 with its scale at 9.1e134, within 1e-5 of
# the supremum, and reported a verified maximum without a word (#628).
@pytest.mark.parametrize("case", _params("maximum[corner]", _log_linear))
def test_628_events_in_one_corner_have_no_finite_maximum(case):
    data = _corner(case.data())
    if case.name.endswith(("PH", "PO", "AFT")):
        # refused before the search, by name
        with pytest.raises(
            NoFiniteMaximumError, match="'coef_0', 'coef_1' grow without"
        ):
            case.fit(data)
    elif case.name.endswith("Distributional"):
        with pytest.raises(
            NoFiniteMaximumError, match="_coef_0', '.*_coef_1' grow without"
        ):
            case.fit(data)
    # The search's own check, which is all that the other families have
    with fit_anyway():
        model, said = _said(lambda: case.fit(data))
    _check(case, model, said, data)
    assert model.maximum == "no finite maximum", said


# ---------------------------------------------------------------------------
# The independent check: each family's negative log-likelihood, in the
# space its fitter searches, at the reported parameters
# ---------------------------------------------------------------------------
class Search(NamedTuple):
    """A negative log-likelihood ``fun`` in a search space, the point
    ``x`` the model reports there, and the scales of ``is_local_minimum``
    (``n_obs`` observations, ``floor`` per component). ``held`` are
    components on a boundary of their space, where the likelihood falls
    as they move off it (checked by the family's function), and ``jac``
    and ``hess`` the derivatives where autograd does not take them."""

    fun: Callable
    x: Any
    n_obs: float
    floor: Any = 1.0
    held: tuple = ()
    jac: "Callable | None" = None
    hess: "Callable | None" = None
    name: str = ""

    def in_covariate_units(self, coefs, Z):
        """This search with each coefficient's least unit its covariate's
        (``coefficient_floor``; ``coefs`` its ``(position, column)``
        pairs), as the fits search and judge it (#577, #612)."""
        floor = np.array(
            np.broadcast_to(
                np.asarray(self.floor, dtype=float), np.shape(self.x)
            )
        )
        units = coefficient_floor(np.size(self.x), coefs, Z)
        at = [pos for pos, _ in coefs]
        floor[at] = units[at]
        return self._replace(floor=floor)

    def _parts(self):
        x = np.asarray(self.x, dtype=float)
        keep = [i for i in range(x.size) if i not in self.held]
        jac, hess = self.jac, self.hess
        floor = np.broadcast_to(np.asarray(self.floor, float), x.shape)
        if jac is None or hess is None:
            jac, hess = _derivatives(self.fun, x, floor)
        return x, keep, jac, hess, floor

    def verified(self) -> bool:
        x, keep, jac, hess, floor = self._parts()
        with np.errstate(all="ignore"):
            if not self.held:
                return is_local_minimum(
                    self.fun, jac, hess, x, floor=floor, obj_scale=self.n_obs
                )
            # The derivatives in the other components, at ``x``
            g = np.asarray(jac(x), float)[keep]
            H = np.atleast_2d(np.asarray(hess(x), float))[np.ix_(keep, keep)]
            return is_local_minimum(
                self.fun,
                lambda _: g,
                lambda _: H,
                x[keep],
                floor=floor[keep],
                obj_scale=self.n_obs,
            )

    def why(self) -> str:
        x, keep, jac, hess, floor = self._parts()
        with np.errstate(all="ignore"):
            g = np.asarray(jac(x), float)[keep]
            H = np.atleast_2d(np.asarray(hess(x), float))[np.ix_(keep, keep)]
        scale = np.maximum(np.abs(x[keep]), floor[keep])
        eig = np.linalg.eigvalsh(0.5 * (H + H.T) * np.outer(scale, scale))
        return "{}at {}: scaled gradient {}, scaled Hessian {}".format(
            f"{self.name} " if self.name else "",
            np.round(x, 6).tolist(),
            np.round(scale * g / self.n_obs, 8).tolist(),
            f"eigenvalues {np.round(eig / self.n_obs, 8).tolist()}",
        )


def _derivatives(fun, x, floor=1.0):
    """``(jac, hess)`` of ``fun``: autograd's, or central differences for
    a likelihood autograd cannot differentiate, or whose autograd
    derivatives are not finite at ``x``.

    The differences are the fits' own (``numerical_derivatives``): in
    steps of each component's unit, ``floor``. A step from a unit of 1 is
    below the likelihood's rounding for a coefficient near 0 whose
    covariate is in millionths (a unit of 1e6): the differences are then
    rounding noise times 1e12, and a verified maximum was "refused" or
    not by the last bit of ``x`` (scaled gradient 0 or +/-0.0036, scaled
    Hessian eigenvalue 1.8e6, 7.1e6 or -3.3 at the same point)."""
    jac, hess = jacobian(fun), hessian(fun)
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = np.all(np.isfinite(np.asarray(jac(x), float))) and np.all(
                np.isfinite(np.asarray(hess(x), float))
            )
    except Exception:
        ok = False
    if ok:
        return jac, hess
    return numerical_derivatives(fun, x, floor)


def _canonical(neg_ll, params, bounds, n_obs, held=(), name=""):
    """``neg_ll`` of the natural parameters as a :class:`Search` in the
    unconstrained space the fitters without one of their own search: the
    log of the distance from a one-sided bound, the logit between two, a
    free parameter as it is."""
    params = np.asarray(params, dtype=float)

    def to_natural(u):
        out = []
        for k, (lo, hi) in enumerate(bounds):
            if lo is not None and hi is not None:
                out.append(lo + (hi - lo) / (1.0 + anp.exp(-u[k])))
            elif lo is not None:
                out.append(lo + anp.exp(u[k]))
            elif hi is not None:
                out.append(hi - anp.exp(u[k]))
            else:
                out.append(u[k])
        return out  # (a list: a parameter is a scalar, as a fit gives it)

    u = []
    for value, (lo, hi) in zip(params, bounds):
        with np.errstate(all="ignore"):
            if lo is not None and hi is not None:
                f = (value - lo) / (hi - lo)
                u.append(np.log(f) - np.log1p(-f))
            elif lo is not None:
                u.append(np.log(value - lo))
            elif hi is not None:
                u.append(np.log(hi - value))
            else:
                u.append(value)
    return Search(
        lambda v: neg_ll(to_natural(v)),
        np.array(u),
        n_obs,
        held=held,
        name=name,
    )


def _search_parametric(model, data, name=""):
    """The univariate fit's own search: ``res.x`` mapped by its
    ``fitting_info``; a closed form in the canonical space."""
    dist = model.dist
    offset, lfp, zi = model.offset, model.lfp, model.zi

    def split(params):
        gamma, f0, p = 0.0, 0.0, 1.0
        if offset:
            gamma, *params = params
        if zi:
            *params, f0 = params
        if lfp:
            *params, p = params
        return params, gamma, f0, p

    surv_data = getattr(model, "surv_data", None)
    if surv_data is None and data is None:
        return None
    if surv_data is None:
        surv_data = sp.SurpyvalData(
            data["x"], data.get("c"), data.get("n"), data.get("t")
        )
    info = getattr(model, "fitting_info", None) or {}
    if "inv_trans" in info and getattr(model, "res", None) is not None:
        inv, const = info["inv_trans"], info["const"]
        x = np.asarray(model.res.x, dtype=float)
        reported = [model.gamma] if offset else []
        reported += list(model.params)
        reported += [model.lfp_p] if lfp else []
        reported += [model.f0] if zi else []
        searched = np.asarray(inv(const(x)), float)
        if type(dist).__name__ == "Hypoexponential_":
            # (the rates are reported in order, and searched in any)
            searched = np.sort(searched)
        np.testing.assert_allclose(
            searched,
            reported,
            rtol=1e-12,
            err_msg="the search vector is not at the reported parameters",
        )

        def fun(u):
            params, gamma, f0, p = split(inv(const(u)))
            return dist._neg_ll_func(surv_data, *params, gamma, f0, p)

        def natural(values):
            params, gamma, f0, p = split(values)
            return dist._neg_ll_func(surv_data, *params, gamma, f0, p)

        n_obs = float(np.sum(surv_data.n))
        free = [i for i in range(len(reported)) if i not in info["fixed_idx"]]
        held = _on_range_ends(
            natural, np.array(reported, float), model.bounds, free, n_obs
        )
        if held and not info["fixed_idx"]:
            # (a fit with fixed parameters is refitted only with them)
            _no_higher_off_the_ends(model, surv_data, reported, held, free)
        return [
            Search(
                fun,
                x,
                n_obs,
                search_floor(model),
                held=tuple(held),
                name=name,
            )
        ]

    # A closed form: no search vector of its own
    bounds = list(model.bounds)
    params = list(model.params)

    def neg_ll(v):
        return dist._neg_ll_func(surv_data, *v, 0.0, 0.0, 1.0)

    return [_canonical(neg_ll, params, bounds, float(np.sum(surv_data.n)))]


def _on_range_ends(neg_ll, values, bounds, free, n_obs):
    """The positions in the search vector (``free``: the natural parameter
    of each) of the parameters on an end of a range bounded at both (a
    limited-failure ``p`` of 1, a zero-inflation ``f0`` of 0), where the
    likelihood (``neg_ll`` of the natural ``values``) stops depending on
    them: the same, to rounding, a millionth of the way closer. Each must
    be a maximum there, the likelihood not rising off the end by more
    than the verification's tolerance (``OPTIMUM_GTOL`` per observation)
    a millionth of the range into it. Searched as a scaled arctanh, such
    a parameter reaches its end in floating point, where its gradient and
    curvature are zero or rounding, so the search vector's check cannot
    judge it (#579)."""
    f = float(neg_ll(values))
    level = 1e-12 * max(abs(f), 1.0)
    held = []
    for k, i in enumerate(free):
        lo, hi = bounds[i]
        if lo is None or hi is None:
            continue
        width = float(hi) - float(lo)
        for bound, inward in ((lo, 1.0), (hi, -1.0)):
            toward, away = values.copy(), values.copy()
            toward[i] = bound + (values[i] - bound) * 1e-6
            away[i] = bound + inward * 1e-6 * width
            with np.errstate(all="ignore"):
                if not abs(float(neg_ll(toward)) - f) <= level:
                    continue
                rise = (f - float(neg_ll(away))) / (1e-6 * width) / n_obs
            assert rise < OPTIMUM_GTOL, (
                f"parameter {i} is on the end {bound} of its range, but the "
                f"likelihood rises off it ({rise:.3g} per observation)"
            )
            held.append(k)
            break
    return held


def _no_higher_off_the_ends(model, surv_data, reported, held, free):
    """A fit with a parameter on an end of its range (``held``, see
    :func:`_on_range_ends`) is refitted from the reported parameters with
    each such parameter a tenth of its range into it: the likelihood the
    refit reaches must not be higher. The default start of a Weibull with
    ``lfp=True`` on interval-censored counts ran ``p`` to 1, a point the
    likelihood rises off, though by less than the tolerance there: a
    search off the end found a maximum 0.84 higher (#579)."""
    start = np.array(reported, dtype=float)
    for k in held:
        i = free[k]
        lo, hi = model.bounds[i]
        near_hi = abs(start[i] - hi) < abs(start[i] - lo)
        start[i] = hi - 0.1 * (hi - lo) if near_hi else lo + 0.1 * (hi - lo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refit = model.dist._fit_from_surpyval_data(
            surv_data,
            offset=model.offset,
            lfp=model.lfp,
            zi=model.zi,
            init=start,
        )
    gap = model.neg_ll() - refit.neg_ll()
    assert gap <= 1e-6 * max(1.0, abs(model.neg_ll())), (
        f"maximum='verified' with parameter(s) {[free[k] for k in held]} on "
        f"an end of their range, but a fit started off it reaches a "
        f"log-likelihood {gap:.4g} higher"
    )


def _search_mixture(model, data):
    """The mixture's own search space (``_pack``) and likelihood."""

    def fun(theta):
        return model.neg_ll_of(*model._unpack(theta))

    x = model._pack(model.w, model.params)
    return [Search(fun, x, float(np.sum(model.data.n)))]


def _search_regression(model, data):
    """``bounds_convert``'s space (the regression fits search in it, with
    units of 1), at the parameters the covariance is computed at: the
    centred fit's, where the baseline was moved to ``Z = 0`` (#463)."""
    names = list(model.parameter_names)
    held = model._held()
    free = [i for i, nm in enumerate(names) if nm not in held]
    if model.held_at is not None:
        _no_higher_inside_the_support(model, free)
        return []
    if model._fit_centring is not None:
        p_hat, center = model._fit_centring[:2]
    else:
        p_hat, center = model._eval_params(), model.center
    p_hat = np.asarray(p_hat, dtype=float)
    fitted = model.data
    if center is not None and np.any(center):
        from surpyval.univariate.regression._fit_skeleton import centred_copy

        fitted = centred_copy(fitted, center)
    bounds = [model._parameter_bounds()[i] for i in free]
    pmap = {str(i): i for i in range(len(free))}
    to_search, to_natural, _, _, _ = bounds_convert(None, bounds, None, pmap)

    def fun(u):
        full = list(p_hat)
        for k, value in zip(free, to_natural(u)):
            full[k] = value
        return model.model.neg_ll(fitted, *full)

    tvc = getattr(model.model, "_tvc", None)
    if tvc is not None and model.is_tvc:
        # The accumulated-age likelihood: one term per subject
        n_obs = float(np.sum(tvc["weight"]))
    else:
        n_obs = float(np.sum(fitted.n))
    search = Search(fun, to_search(p_hat[free]), n_obs)
    coefs = _coefficients(model, names, free)
    return [search.in_covariate_units(coefs, model.data.Z)]


def _no_higher_inside_the_support(model, free):
    """An additive hazards fit held on the boundary of its support has no
    zero gradient. It is a maximum there: a search from it over the
    parameters that leave no hazard, nor its integral, below 0 at an
    observation (sequential quadratic programming, on the likelihood written
    here) finds nothing higher. For exact and right-censored data."""
    from surpyval.univariate.regression._fit_skeleton import centred_copy

    data, k, fitter = model.data, model.k_dist, model.model
    if model.center is not None and np.any(model.center):
        data = centred_copy(data, model.center)
    c, n = np.asarray(data.c), np.asarray(data.n, dtype=float)
    assert set(c) <= {0, 1} and not data.x_tl.size, "a search of its own"
    x, Z = np.asarray(data.x, dtype=float), np.asarray(data.Z, dtype=float)
    params = np.array(model._eval_params(), dtype=float)
    size = np.maximum(np.abs(params), 1e-3 * np.max(np.abs(params)))[free]

    def parts(y):
        full = list(params)
        for i, step, unit in zip(free, range(len(free)), size):
            full[i] = params[i] + y[step] * unit
        add = anp.dot(Z, anp.array(full[k:]))
        h = fitter.hf_dist(x, *full[:k]) + add
        return h, fitter.Hf_dist(x, *full[:k]) + x * add

    def neg_ll(y):
        h, H = parts(y)
        failed = anp.where(h > 0, h, 1e-300)
        return anp.sum(n * H) - anp.sum((n * anp.log(failed))[c == 0])

    start = np.zeros(len(free))
    room = np.maximum(np.concatenate([np.ones(x.size), x]), 1e-300)
    room = room * np.max(fitter.hf_dist(x, *params[:k]))
    inside = lambda y: anp.concatenate(parts(y)) / room  # noqa: E731
    best = float(neg_ll(start))
    np.testing.assert_allclose(best, model.neg_ll(), rtol=1e-8)
    with np.errstate(all="ignore"):
        found = minimize(
            neg_ll,
            start,
            jac=grad(neg_ll),
            method="SLSQP",
            constraints={
                "type": "ineq",
                "fun": inside,
                "jac": jacobian(inside),
            },
            options={"ftol": 1e-13, "maxiter": 200},
        )
    if np.min(inside(found.x)) > -1e-10:
        assert found.fun > best - 1e-6 * max(1.0, abs(best)), (
            f"held_at={model.held_at}, but the log-likelihood is "
            f"{best - found.fun:.3g} higher along the boundary"
        )


def _coefficients(model, names, free):
    """``(position, column)`` of each coefficient of a column of ``Z``
    (the model's ``_coefficient_names``, in column order) among the
    parameters ``names`` at the positions ``free``."""
    columns = getattr(model, "_coefficient_columns", None)
    if columns is not None:
        # A coefficient per column per parameter (distributional)
        column = columns()
    else:
        column = {name: j for j, name in enumerate(model._coefficient_names())}
    return [
        (k, column[names[i]]) for k, i in enumerate(free) if names[i] in column
    ]


def _search_frailty(model, data):
    """The marginal likelihood of the fitter, on the case's data, in the
    canonical space; a frailty variance at 0 is held out, the likelihood
    flat towards 0 and not rising away from it."""
    from surpyval.univariate.regression.frailty.frailty_fitter import (
        _AUTOGRAD,
        grouped_rows,
    )

    if data is None:
        return None
    fitter = sp.Frailty(model.dist, family=model.family)
    rows = grouped_rows(
        *(data[k] for k in ("x", "Z", "c", "n", "groups")), data.get("tl")
    )
    held = rows.fit_data(rows.Z, model.dist.support, model.family)
    n_beta = model.beta.size
    nat = np.r_[model.dist_params, model.beta, model.theta]
    bounds = [*model.dist.bounds, *[(None, None)] * n_beta, (0, None)]
    n_obs = float(np.sum(rows.w))

    def neg_ll(v):
        return fitter._neg_ll_of(anp.array(v), held, n_beta, _AUTOGRAD)

    search = _canonical(neg_ll, nat, bounds, n_obs).in_covariate_units(
        [(model.dist_params.size + j, j) for j in range(n_beta)], rows.Z
    )
    f = search.fun(search.x)
    toward = search.x.copy()
    toward[-1] -= 10.0
    if abs(search.fun(toward) - f) <= 1e-12 * max(abs(f), 1.0):
        # On the boundary: the likelihood must not rise off it
        away = search.x.copy()
        away[-1] = np.log(1e-6)
        rise = (f - search.fun(away)) / 1e-6 / n_obs
        assert rise < OPTIMUM_GTOL, (
            "the frailty variance is at 0, but the likelihood rises as it "
            f"moves off it (by {rise:.3g} per observation per unit)"
        )
        search = search._replace(held=(search.x.size - 1,))
    return [search]


def _search_causes_frailty(model, data):
    """The competing-risks shared-frailty likelihood in the canonical
    space, the frailty variance inside its space on these data."""
    from surpyval.univariate.regression.frailty.frailty_fitter import (
        AUTOGRAD_OPS,
    )

    if data is None:
        return None
    assert model.theta > 0
    lik = model._lik
    where = [
        (part.coef.start + j, int(col))
        for part in lik.parts
        for j, col in enumerate(part.kept)
    ]
    return [
        _canonical(
            lambda v: lik.neg_ll(anp.array(v), AUTOGRAD_OPS),
            model.params,
            model._declared_bounds(),
            float(np.sum(lik.n)),
        ).in_covariate_units(where, lik.Z)
    ]


def _search_cox(model, data):
    """The partial likelihood's score and information (``model.jac``, of
    the centred fit) at the coefficients; aliased ones left out."""
    beta = np.asarray(model.res.x, dtype=float)
    kept = np.flatnonzero(~np.isnan(np.asarray(model.beta, float)))
    n_events = _cox_events(model, data)

    def jac(b):
        full = beta.copy()
        full[kept] = b
        return np.atleast_1d(model.jac(full)[0])[kept]

    def hess(b):
        full = beta.copy()
        full[kept] = b
        return np.atleast_2d(model.jac(full)[1])[np.ix_(kept, kept)]

    search = Search(
        lambda b: 0.0,
        beta[kept],
        n_events,
        jac=jac,
        hess=hess,
    )
    if data is None or data.get("Z") is None:
        return [search]  # (a starved fit: its data only the starve knows)
    Z = np.asarray(data["Z"], dtype=float).reshape(len(data["x"]), -1)
    return [search.in_covariate_units(_columns(kept), Z[:, kept])]


def _search_recurrent_cox(model, data):
    """The Cox fit of the layout's rows (which are not the fixture's rows,
    so the search stays in the fit's own covariate units). A fit whose
    every coefficient is aliased searched nothing."""
    if np.isnan(np.asarray(model.params, dtype=float)).all():
        return None
    return _search_cox(model.cox, None)


def _search_multistate_cox(model, data):
    """The stratified Cox fit of the stacked data (one stratum per
    transition), whose rows and expanded covariates are not the fixture's,
    so the search stays in the fit's own covariate units."""
    if np.isnan(np.asarray(model.params, dtype=float)).all():
        return None
    return _search_cox(model.cox, None)


def _search_multistate_joint(model, lik, n_obs, seen=None):
    """The likelihood ``lik`` of a jointly fitted parametric multi-state
    model, over every transition's parameters on the scale the fit
    searches (the log of positive parameters), with the gradient and
    Hessian by central differences (the likelihood is a product integral
    on a fixed grid, or tanh-sinh integrals, both smooth in the
    parameters), each step of a component's own size: ``max(|x|,
    unit)``, a regression coefficient's unit its covariate's (where
    ``seen``, the covariates and the times, gives them; else 1)."""
    from surpyval.multistate._joint import Packer, coefficient_units
    from surpyval.utils.linalg import numerical_hessian

    pack = Packer.of(model._models())
    floor = np.ones(pack.k)
    if seen is not None:
        got = coefficient_units(model._models(), *seen)
        floor = floor if got is None else got

    def fun(theta):
        return lik.neg_ll(pack.rebuild(pack.from_search(theta)))

    step = np.finfo(float).eps ** (1 / 3)

    def jac(theta):
        out = np.empty(theta.size)
        for j in range(theta.size):
            e = np.zeros(theta.size)
            e[j] = step * max(abs(theta[j]), floor[j])
            out[j] = (fun(theta + e) - fun(theta - e)) / (2 * e[j])
        return out

    def hess(theta):
        h = np.finfo(float).eps ** 0.25 * np.maximum(np.abs(theta), floor)
        return numerical_hessian(fun, theta, h)

    return [
        Search(
            fun,
            pack.to_search(pack.est),
            float(n_obs),
            floor=floor,
            jac=jac,
            hess=hess,
        )
    ]


def _search_interval_multistate(model):
    """A fit to interval-censored moves: the joint likelihood (the
    transitions share the factors of the moves whose times are
    unknown), each regression coefficient in its covariate's units."""
    return _search_multistate_joint(
        model,
        model._interval_likelihood(),
        float(np.sum(model._data.n)),
        (model._Z, model._data.x) if model._regression else None,
    )


def _search_parametric_multistate(model, data):
    """Each transition's own fit (it keeps its data: the spells in its
    'from' state, the others censored, each left truncated at its
    start); the joint likelihood where some moves are interval
    censored."""
    if model._interval_likelihood() is not None:
        return _search_interval_multistate(model)
    out = []
    for pair, m in model.models.items():
        out += _search_parametric(m, None, name=f"transition {pair!r}")
    return out


def _search_parametric_multistate_regression(model, data):
    """Each transition's own regression search (its fit keeps its
    data); the joint likelihood where some moves are interval
    censored."""
    if model._interval_likelihood() is not None:
        return _search_interval_multistate(model)
    out = []
    for m in model.models.values():
        out += _search_regression(m, None)
    return out


def _search_joint_frailty(model, data):
    """The joint frailty model's marginal likelihood (it keeps it) at the
    reported parameters, in the logs of the positive ones (the Weibull
    scales and shapes and theta); the coefficients in their covariates'
    units. A fit with theta on its boundary 0 reports the model without
    frailty, whose own fits are those of the two parts."""
    lik = model._lik
    free = np.flatnonzero(model._estimated())
    p_hat = model._p()
    if not free.size or not model._estimated()[4]:
        return None

    def natural(u):
        parts = list(p_hat)
        for k, j in enumerate(free):
            parts[j] = anp.exp(u[k]) if j < 5 else u[k]
        return anp.array(parts)

    def fun(u):
        return lik(natural(u))

    u = np.array([np.log(p_hat[j]) if j < 5 else p_hat[j] for j in free])
    search = Search(fun, u, model._n_obs)
    p = model.n_covariates
    coefs = [(k, (j - 6) % p) for k, j in enumerate(free) if j >= 6]
    return [search.in_covariate_units(coefs, lik.Z)]


def _search_shared_frailty(model, data):
    """The shared-frailty Poisson process's marginal likelihood (the
    model keeps it) at the reported parameters, in the space of its fit:
    the baseline's parameters unconstrained (a positive one as its log)
    and in their own units (Cox-Lewis's slope in units of one over the
    longest time), the log of theta, and the coefficients in their
    covariates' units. A fit with theta on its boundary 0 reports the
    model without frailty, whose own fit is the plain one's."""
    from surpyval.recurrent._bounded import unconstraining_maps

    lik = model._lik
    k = len(model.dist.parameter_names)
    estimated = model._estimated()
    if not estimated[k]:
        return None
    p_hat = model._p()
    units = (
        np.asarray(model.dist._search_units(model.data), dtype=float)
        if hasattr(model.dist, "_search_units")
        else np.ones(k)
    )
    to_natural, to_search = unconstraining_maps(list(model.dist.bounds))
    kept = np.flatnonzero(estimated[k + 1 :])

    def natural(u):
        base = to_natural(u[:k] * units)
        parts = [base[j] for j in range(k)] + [anp.exp(u[k])]
        coefs = [0.0 * u[0]] * model.n_covariates
        for at, j in enumerate(kept):
            coefs[j] = u[k + 1 + at]
        return anp.array(parts + coefs)

    def fun(u):
        return lik(natural(u))

    u = np.r_[
        to_search(p_hat[:k]) / units, np.log(p_hat[k]), p_hat[k + 1 :][kept]
    ]
    search = Search(fun, u, model._n_obs)
    coefs = [(k + 1 + at, int(j)) for at, j in enumerate(kept)]
    return [search.in_covariate_units(coefs, lik.Z)]


def _search_cause_specific_frailty(model, data):
    """The marginal likelihood of the event types with a frailty of the
    item (the model keeps it), each type's part in the space of its fit as
    in ``_search_shared_frailty`` and the log of theta last. A fit with
    theta on its boundary 0 reports the model without frailty."""
    from surpyval.recurrent._bounded import unconstraining_maps

    lik = model._lik
    if lik is None or model.theta == 0:
        return None
    p_hat, estimated = model._p(), model._estimated()
    units, bounds, coefs, free = np.ones(p_hat.size - 1), [], [], []
    for dist, (base, coef) in zip(lik.dists, lik.parts):
        if hasattr(dist, "_search_units"):
            units[base] = np.asarray(dist._search_units(model.data), float)
        bounds += [*dist.bounds, *[(None, None)] * model.n_covariates]
        free += range(base.start, base.stop)
        for j in np.flatnonzero(estimated[coef]):
            coefs.append((len(free), int(j)))
            free.append(coef.start + int(j))
    to_natural, to_search = unconstraining_maps(bounds)

    def fun(u):
        parts = [0.0 * u[0]] * (p_hat.size - 1)
        for at, j in enumerate(free):
            parts[j] = u[at] * units[j]
        base = to_natural(anp.array(parts))
        return lik(anp.concatenate([base, anp.exp(u[-1:])]))

    u = np.r_[(to_search(p_hat[:-1]) / units)[free], np.log(p_hat[-1])]
    return [Search(fun, u, model._n_obs).in_covariate_units(coefs, lik.Z)]


def _search_recurrent_cox_frailty(model, data):
    """The marginal likelihood of the Andersen-Gill model with a frailty,
    with the log of every jump of the baseline a parameter, the
    coefficients those of the scaled covariates and the log of theta."""
    if model._rows is None or model.theta == 0:
        return None
    from surpyval.recurrent.regression._cox_frailty_engine import State

    engine, state, *_ = model._engine("lr")
    k = engine.K

    def fun(u):
        return -engine.value(u[:k], u[k:-1], float(np.exp(u[-1])))

    def jac(u):
        u = np.asarray(u, dtype=float)
        parts = engine._system(
            State(u[:k], u[k:-1], float(np.exp(u[-1]))), True
        )
        return -np.r_[parts["g_eta"], parts["g_e"]]

    def hess(u):
        steps = 1e-5 * np.eye(np.size(u))
        return np.array([(jac(u + e) - jac(u - e)) / 2e-5 for e in steps])

    u = np.r_[state.eta, state.beta, np.log(state.theta)]
    return [Search(fun, u, float(model.n_events), jac=jac, hess=hess)]


def _search_nested_frailty(model, data):
    """As :func:`_search_shared_frailty`, with the logs of the two
    variances (of the one above 0, where the other is on its boundary)."""
    from surpyval.recurrent._bounded import unconstraining_maps

    lik = model._lik
    k = len(model.dist.parameter_names)
    estimated = model._estimated()
    p_hat = model._p()
    free = [j for j in (k, k + 1) if estimated[j]]
    if not free:
        return None
    units = (
        np.asarray(model.dist._search_units(model.data), dtype=float)
        if hasattr(model.dist, "_search_units")
        else np.ones(k)
    )
    to_natural, to_search = unconstraining_maps(list(model.dist.bounds))
    kept = np.flatnonzero(estimated[k + 2 :])
    first = k + len(free)

    def natural(u):
        base = to_natural(u[:k] * units)
        pair = [0.0 * u[0]] * 2
        for at, j in enumerate(free):
            pair[j - k] = anp.exp(u[k + at])
        coefs = [0.0 * u[0]] * model.n_covariates
        for at, j in enumerate(kept):
            coefs[j] = u[first + at]
        return anp.array([base[j] for j in range(k)] + pair + coefs)

    u = np.r_[
        to_search(p_hat[:k]) / units,
        np.log(p_hat[free]),
        p_hat[k + 2 :][kept],
    ]
    search = Search(lambda u: lik(natural(u)), u, model._n_obs)
    coefs = [(first + at, int(j)) for at, j in enumerate(kept)]
    return [search.in_covariate_units(coefs, lik.Z)]


def _search_panel_multistate(model, data):
    """The panel likelihood (the forward recursion over each unit's
    visits) in the space the fit searches: log intensities in units of
    the mean gap between visits, coefficients of standardised covariates
    and period log ratios, with its exact gradient and the Hessian by
    central differences of it."""
    lik = model._likelihood()
    return [
        Search(
            lik.fun,
            np.asarray(model._theta, dtype=float),
            float(lik.n_obs),
            jac=lik.jac,
            hess=lik.hess,
        )
    ]


def _search_parametric_panel_multistate(model, data):
    """The joint panel likelihood of every transition's parameters (see
    :func:`_search_multistate_joint`), each coefficient in its
    covariate's units."""
    seen = None
    if model._regression:
        panel = model._panel
        seen = (panel.Z[panel.intervals() - 1], panel.x)
    return _search_multistate_joint(
        model, model._panel_likelihood(), float(model.n_obs), seen
    )


def _columns(kept):
    """``(position, column)`` of coefficients that are all searched, in
    the order of ``kept``'s columns (of a ``Z`` restricted to them)."""
    return [(k, k) for k in range(np.size(kept))]


def _cox_events(model, data):
    # The weighted events at each time of the baseline
    return max(float(np.sum(model.d)), 1.0)


def _search_cox_frailty(model, data):
    """The profile (integrated) likelihood in ``log theta``, from refits
    at fixed ``theta``; at ``theta = 0`` (no frailty, the Cox model) the
    Cox fit's partial likelihood, and the profile not rising off 0."""
    if data is None:
        return None
    fit = {k: data[k] for k in ("x", "Z", "c", "n", "groups")}
    n_obs = float(np.sum(data["n"]))
    tie_method = model.tie_method
    # (refitted in the model's own family, whose likelihood it reports)
    fit["family"] = model.family
    if model.theta == 0:
        cox = sp.CoxPH.fit(
            data["x"], data["Z"], data["c"], data["n"], tie_method=tie_method
        )
        off = sp.CoxFrailty.fit(**fit, theta=1e-6, tie_method=tie_method)
        rise = (off.log_likelihood - model.log_likelihood) / 1e-6 / n_obs
        assert rise < OPTIMUM_GTOL, (
            "theta is 0, but the profile likelihood rises as it moves off "
            f"it (by {rise:.3g} per observation per unit)"
        )
        return _search_cox(cox, data)

    def profile(log_theta):
        refit = sp.CoxFrailty.fit(
            **fit, theta=float(np.exp(log_theta)), tie_method=tie_method
        )
        return -refit.log_likelihood

    u = float(np.log(model.theta))
    h = 1e-3

    def jac(v):
        v = float(np.ravel(v)[0])
        return np.array([(profile(v + h) - profile(v - h)) / (2 * h)])

    def hess(v):
        v = float(np.ravel(v)[0])
        return np.array(
            [[(profile(v + h) - 2 * profile(v) + profile(v - h)) / h**2]]
        )

    return [Search(profile, np.array([u]), n_obs, jac=jac, hess=hess)]


def _search_cox_mixed_effects(model, data):
    """The profile (integrated) likelihood in the log of the random
    intercept's variance, from refits at a fixed variance; at variance 0
    (the Cox model) the Cox fit's partial likelihood, and the profile not
    rising off 0."""
    if data is None:
        return None
    fit = {k: data[k] for k in ("x", "Z", "c", "n", "groups")}
    n_obs = float(np.sum(data["n"]))
    tie_method = model.tie_method
    variance = float(model.variance_components()["variance"].iloc[0])
    if variance == 0:
        cox = sp.CoxPH.fit(
            data["x"], data["Z"], data["c"], data["n"], tie_method=tie_method
        )
        off = sp.CoxMixedEffects.fit(
            **fit, variance=[1e-6], tie_method=tie_method
        )
        rise = (off.log_likelihood - model.log_likelihood) / 1e-6 / n_obs
        assert rise < OPTIMUM_GTOL, (
            "the variance is 0, but the profile likelihood rises as it "
            f"moves off it (by {rise:.3g} per observation per unit)"
        )
        return _search_cox(cox, data)

    def profile(log_variance):
        refit = sp.CoxMixedEffects.fit(
            **fit,
            variance=[float(np.exp(log_variance))],
            tie_method=tie_method,
        )
        return -refit.log_likelihood

    u = float(np.log(variance))
    h = 1e-3

    def jac(v):
        v = float(np.ravel(v)[0])
        return np.array([(profile(v + h) - profile(v - h)) / (2 * h)])

    def hess(v):
        v = float(np.ravel(v)[0])
        return np.array(
            [[(profile(v + h) - 2 * profile(v) + profile(v - h)) / h**2]]
        )

    return [Search(profile, np.array([u]), n_obs, jac=jac, hess=hess)]


def _search_proportional_odds(model, data):
    """The profile likelihood in ``gamma = -beta``, the baseline solved at
    each point (the fit's inner problem), by central differences."""
    from surpyval.univariate.regression._fit_skeleton import covariate_center
    from surpyval.univariate.regression.proportional_odds import (
        proportional_odds as po,
    )

    fd = model._fit_data
    x, c, n, Z, tl = fd["x"], fd["c"], fd["n"], fd["Z"], fd["tl"]
    lik = po._POLikelihood(x, c, n, tl, Z - covariate_center(Z, n))
    start = lik.start(x, n, tl)

    def fun(gamma):
        _, der = po._inner(lik, np.asarray(gamma, float), start, 1e-12)
        return -float(der["value"])

    gamma = -np.asarray(model.beta, dtype=float)
    n_events = float(n[c == 0].sum())
    search = _numerical(fun, gamma, n_events)
    return [search.in_covariate_units(_columns(gamma), Z)]


def _search_interval_cox(model, data):
    """The profile likelihood of the interval-censored Cox model, the
    baseline's increments maximised at each ``beta`` (the fit's own
    projected Newton, from the fitted baseline), by central differences."""
    from surpyval.univariate.regression.proportional_hazards import (
        _interval_npmle as engine,
    )
    from surpyval.univariate.regression.proportional_hazards import (
        interval_cox,
    )

    fd = model._fit_data
    kept = np.flatnonzero(~np.isnan(np.asarray(model.beta, dtype=float)))
    fit = interval_cox._Fit(fd, kept, 1e-12)
    d_hat = fit.solution.d

    def fun(beta):
        sol = engine.profile(fit.lik, np.asarray(beta, float), d_hat)
        return -float(sol.value)

    beta = np.asarray(model.beta, dtype=float)[kept]
    events = float(np.sum(fd.n[fd.c != 1]))
    search = _numerical(fun, beta, events)
    return [search.in_covariate_units(_columns(beta), fd.Z[:, kept])]


def _search_cox_npmle(model, data):
    """The profile likelihood of CoxPH's full-likelihood fit over every
    cause's coefficients, the baselines maximised at each point (the
    fit's own projected Newton, from the fitted baselines), by central
    differences."""
    from surpyval.univariate.regression.proportional_hazards import (
        _cs_npmle as engine,
    )
    from surpyval.univariate.regression.proportional_hazards import cox_npmle

    fd = model._fit_data
    K, p = np.shape(model.betas)
    kept = np.flatnonzero(~np.isnan(np.asarray(model.betas)[0]))
    fit = cox_npmle._Fit(fd, K, kept, 1e-12)
    theta = fit.solution.theta

    def fun(beta):
        b = np.asarray(beta, float).reshape(K, kept.size)
        return -float(engine.profile(fit.lik, b, theta).value)

    beta = np.asarray(model.betas, dtype=float)[:, kept].ravel()
    events = float(np.sum(fd.n[fd.c != 1]))
    search = _numerical(fun, beta, events)
    Zk = np.tile(fd.Z[:, kept], (1, K))
    return [search.in_covariate_units(_columns(beta), Zk)]


def _search_discrete_time(model, data):
    """The discrete-time regression's person-period likelihood in its
    parameters (the free baseline's alphas at the counts it estimates,
    then the kept coefficients), by central differences."""
    from surpyval.univariate.binomial_regression import _log_likelihood

    d = model._design
    q = d.q
    idx = np.r_[np.arange(q), q + model._kept]

    def fun(params):
        bs = np.linalg.solve(model._T, np.asarray(params, dtype=float))
        return -_log_likelihood(d.y, d.m, model.link, d.X @ bs)

    x = np.asarray(model.params, dtype=float)[idx]
    search = _numerical(fun, x, d.trials)
    coefs = [(q + j, j) for j in range(model._kept.size)]
    return [search.in_covariate_units(coefs, model.Z[:, model._kept])]


def _search_discrete_time_causes(model, data):
    """The discrete-time competing-risks likelihood in every cause's
    parameters, by central differences."""
    d = model._design
    kept = ~np.isnan(np.asarray(model.params, dtype=float))

    def fun(params):
        bs = np.linalg.solve(d.T(), np.asarray(params, dtype=float))
        return -d.log_likelihood(bs, model.link)

    x = np.asarray(model.params, dtype=float)[kept]
    search = _numerical(fun, x, d.trials)
    where, start = [], 0
    for q, own in zip(d.q, d.kept):
        where += [(start + q + r, int(c)) for r, c in enumerate(own)]
        start += q + own.size
    return [search.in_covariate_units(where, model.Z)]


def _search_discrete_time_multistate(model, data):
    """The discrete-time multi-state likelihood in every transition's
    parameters: one discrete-time competing-risks likelihood for each
    state left, each searched apart."""
    return [
        search
        for sub in model.models.values()
        for search in _search_discrete_time_causes(sub, data)
    ]


def _numerical(fun, x, n_obs):
    """A :class:`Search` of a likelihood written in plain numpy, by
    central differences (see :func:`_derivatives`)."""
    from surpyval.utils.linalg import numerical_gradient, numerical_hessian

    x = np.asarray(x, dtype=float)
    steps = 1e-5 * np.maximum(np.abs(x), 1.0)
    return Search(
        fun,
        x,
        n_obs,
        jac=lambda v: numerical_gradient(fun, v, 1e-2 * steps),
        hess=lambda v: numerical_hessian(fun, v, steps),
    )


def _search_fine_gray(model, data, name=""):
    """The weighted partial likelihood the fit kept (``_objective``, of
    the centred covariates), at the coefficients it did not alias."""
    if data is None:
        return None
    neg_ll = model._objective
    kept = ~np.isnan(np.asarray(model.beta, dtype=float))
    beta = np.asarray(model.coefficients, dtype=float)[kept]
    e = np.asarray(data["e"], dtype=object)
    c = np.asarray(data.get("c", np.zeros(e.size)))
    n = np.asarray(data.get("n", np.ones(e.size)), dtype=float)
    is_cause = np.array([v == model.cause for v in e])
    events = max(float(n[(c == 0) & is_cause].sum()), 1.0)
    Z = np.asarray(data["Z"], dtype=float).reshape(e.size, -1)[:, kept]
    search = Search(neg_ll, beta, events, name=name)
    return [search.in_covariate_units(_columns(beta), Z)]


def _search_ghosh_lin(model, data, name=""):
    """The weighted partial likelihood whose gradient is Ghosh and Lin's
    estimating equation, written out: at each recurrent event the unit's
    ``exp(beta'Z)`` over the sum of the units under observation and, by
    the chance of still being followed, of those the terminal event has
    ended."""
    if data is None:
        return None
    x, i, c = (np.asarray(data[k]) for k in ("x", "i", "c"))
    end = c == 1
    order = np.argsort(i[end], kind="stable")
    stop = x[end][order].astype(float)
    dead = np.asarray(data["terminal"])[end][order] == 1
    Z = np.asarray(data["Z"], dtype=float)[end][order]
    times = x[c == 0].astype(float)
    who = np.searchsorted(i[end][order], i[c == 0])

    def followed(t):
        """The product limit of the ends of observation before ``t``,
        which come after the terminal events of their time."""
        out = 1.0
        for s in np.unique(stop[~dead & (stop < t)]):
            left = (stop > s) | (~dead & (stop == s))
            out *= 1 - np.sum(~dead & (stop == s)) / left.sum()
        return out

    G_end = np.array([followed(s) for s in stop])
    G_at = np.array([followed(t) for t in times])
    W = (times[:, None] <= stop) + ((times[:, None] > stop) & dead) * G_at[
        :, None
    ] / G_end
    kept = ~np.isnan(np.asarray(model.beta, dtype=float))
    Z = Z[:, kept]

    def neg_ll(beta):
        eta = Z @ beta
        return np.sum(np.log(W @ np.exp(eta)) - eta[who])

    beta = np.asarray(model.beta, dtype=float)[kept]
    search = Search(neg_ll, beta, max(times.size, 1.0), name=name)
    return [search.in_covariate_units(_columns(beta), Z)]


def _search_crph(model, data):
    if data is None:
        return None
    if model.model == "Fine-Gray":
        return [
            s
            for event, fg in model._fg_models.items()
            for s in _search_fine_gray(fg, data, name=f"cause {event!r}")
        ]
    from surpyval.univariate.competing_risks.labels import label_mask

    out = []
    for event, i in model.event_idx_map.items():
        c_e = np.where(label_mask(np.asarray(data["e"]), event), 0, 1)
        cox = sp.CoxPH.fit(
            data["x"],
            data["Z"],
            c_e,
            data.get("n"),
            tl=data.get("tl"),
            tie_method="efron",
        )
        cox.res.x = np.where(
            np.isnan(model.betas[i]), 0.0, np.asarray(model.betas[i], float)
        )
        cox.beta = np.asarray(model.betas[i], float)
        out += [
            s._replace(name=f"cause {event!r}")
            for s in _search_cox(cox, {**data, "c": c_e})
        ]
    return out


def _search_parametric_competing_risks(model, data):
    if data is None:
        return None
    out = []
    for k in model.causes:
        e = np.asarray(data["e"], dtype=object)
        c = np.asarray(data.get("c", np.zeros(e.size)))
        c_k = np.where(np.array([v == k for v in e]) & (c == 0), 0, 1)
        out += _search_parametric(
            model.models[k], {**data, "c": c_k}, name=f"cause {k!r}"
        )
    return out


def _search_parametric_competing_regression(model, data):
    """Each cause's own regression search (its fit keeps its data, the
    other causes censored)."""
    if data is None:
        return None
    out = []
    for k in model.causes:
        out += _search_regression(model.models[k], data)
    return out


def _on_bounds(neg_ll, x, bounds, n_obs):
    """The components of ``x`` on a bound of their space where the
    likelihood stops depending on them (it is the same, to rounding, a
    millionth of the way closer); each must be a maximum there, the
    likelihood not rising ``1e-6`` off the bound."""
    x = np.asarray(x, dtype=float)
    f = float(neg_ll(x))
    held = []
    for j, (lo, hi) in enumerate(bounds):
        for bound, inward in ((lo, 1.0), (hi, -1.0)):
            if bound is None:
                continue
            toward, away = x.copy(), x.copy()
            toward[j] = bound + (x[j] - bound) * 1e-6
            if abs(float(neg_ll(toward)) - f) > 1e-12 * max(abs(f), 1.0):
                continue
            away[j] = bound + inward * 1e-6
            rise = (f - float(neg_ll(away))) / 1e-6 / n_obs
            assert rise < OPTIMUM_GTOL, (
                f"parameter {j} is on its bound {bound}, but the likelihood "
                f"rises off it ({rise:.3g} per observation)"
            )
            held.append(j)
            break
    return held


def _search_recurrence(model, data, name=""):
    """The process's likelihood in its natural parameters (``_neg_ll``,
    which the likelihood inference reads), in the canonical space, at the
    parameters it estimated; a parameter on a bound of its space (an ARA
    repair efficiency of 1, a Kijima ``q`` of 0) held out where it is a
    maximum there (:func:`_on_bounds`)."""
    mle = np.asarray(model._mle, dtype=float)
    bounds = list(model._parameter_bounds())
    bounds += [(None, None)] * (mle.size - len(bounds))
    estimated = np.flatnonzero(~np.isnan(mle))

    def at(v):
        # (not a number where the parameters are of no process, as a spline
        # that falls is: as unlikely as can be, not the same as at the fit)
        value = float(model._neg_ll(np.where(np.isnan(mle), 0.0, v)))
        return np.inf if np.isnan(value) else value

    with np.errstate(all="ignore"):
        on_bounds = _on_bounds(
            at,
            mle,
            bounds,
            float(model._n_obs),
        )
    free = np.array([i for i in estimated if i not in on_bounds], dtype=int)
    if free.size == 0:
        return []

    def neg_ll(v):
        # the free parameters from ``v``; those on a bound at their value,
        # and an aliased coefficient (nan) at the 0 it predicts with
        full = list(np.where(np.isnan(mle), 0.0, mle))
        for k, i in enumerate(free):
            full[i] = v[k]
        return model._neg_ll(anp.array(full))

    search = _canonical(
        neg_ll,
        mle[free],
        [bounds[i] for i in free],
        float(model._n_obs),
        name=name,
    )
    # A parameter searched in its own unit, where the likelihood carries
    # one (``search_floor``: a Cox-Lewis ``beta``, a rate per unit time,
    # in one over the longest time, #746, #760), is checked in it
    floor = getattr(model._neg_ll, "search_floor", None)
    if floor is not None:
        search = search._replace(floor=np.asarray(floor, dtype=float)[free])
    # The covariates' coefficients follow the process's own parameters
    n_base = len(model._parameter_bounds()) - np.size(
        getattr(model, "coeffs", ())
    )
    Z = getattr(getattr(model, "data", None), "Z", None)
    if Z is None or not np.size(Z):
        return [search]
    coefs = [(k, i - n_base) for k, i in enumerate(free) if i >= n_base]
    return [search.in_covariate_units(coefs, Z)]


def _search_cause_specific_cox(model, data):
    """Each cause's Andersen-Gill fit, as ``RecurrentCoxModel``'s."""
    return [
        s
        for cause in model.event_types
        for s in (_search_recurrent_cox(model.models[cause], data) or [])
    ]


def _search_cause_specific_nhpp(model, data):
    return [
        s
        for cause in model.event_types
        for s in _search_recurrence(model.models[cause], data, f"{cause!r}")
    ]


def _search_copula_regression(model, data):
    """The joint likelihood in every parameter, the copula's and the two
    regressions', each on its canonical scale (the fixtures' estimates are
    inside their spaces)."""
    layout = model._parameter_layout()
    fitted = model.data

    def neg_ll(params):
        parts = layout.build(params)
        if parts is None:
            return np.inf
        entries, margins = parts
        dims = [m.prepare(*fitted.dimension(d)) for d, m in enumerate(margins)]
        return layout.copula.neg_ll(entries, dims, fitted.n)

    n_obs = float(np.sum(fitted.n))
    bounds = list(layout.bounds)
    return [_canonical(neg_ll, layout.values, bounds, n_obs)]


def _search_copula(model, data):
    """The two-stage (IFM) estimate: each margin's own fit, and the
    copula's likelihood in its parameters, the margins as fitted, in the
    space the fit searches (``_bounds_transforms``). A parameter on a
    bound of its family where the likelihood is highest (the AMH's
    ``theta = 1``, a Clayton at its independence end) is checked there
    instead (:func:`_on_bounds`), the others in the canonical space."""
    copula, fitted = model.copula, model.data
    out = []
    for d, margin in enumerate(model.margins):
        if isinstance(margin, sp.NonParametric):
            continue  # (a step function, checked by its own case)
        if getattr(margin, "maximum", None) in AT_A_MAXIMUM:
            out += _search_parametric(margin, None, name=f"margin {d}")
    if not copula.parameter_names:
        return out
    dims = [
        copula._prepare_dim(model.margins[d], *fitted.dimension(d))
        for d in range(fitted.D)
    ]
    to_unbounded, to_bounded = copula._bounds_transforms()
    n_obs = float(np.sum(fitted.n))
    theta = np.asarray(model.params, float)

    def neg_ll(params):
        return float(copula.neg_ll(params, dims, fitted.n))

    with np.errstate(all="ignore"):
        held = _on_bounds(neg_ll, theta, list(copula.bounds), n_obs)
    if held:
        free = [j for j in range(theta.size) if j not in held]
        if not free:
            return out

        def reduced(v):
            full = list(theta)
            for k, j in enumerate(free):
                full[j] = v[k]
            return neg_ll(np.array(full, dtype=float))

        bounds = [copula.bounds[j] for j in free]
        search = _canonical(reduced, theta[free], bounds, n_obs)
        return out + [search._replace(name="copula")]

    def fun(phi):
        return copula.neg_ll(to_bounded(phi), dims, fitted.n)

    x = np.asarray(to_unbounded(theta), float)
    return out + [Search(fun, x, n_obs, name="copula")]


def _search_royston_parmar(model, data):
    """The spline coefficients' likelihood the fit kept (``_objective``);
    they are searched as they are."""
    return [_numerical(model._objective, model.params, float(model.n))]


def _increments(data):
    """The pooled increments ``(dt, dy)`` of degradation readings, each
    unit's in time order."""
    x, y, i = (np.asarray(data[k]) for k in ("x", "y", "i"))
    dts, dys = [], []
    for unit in np.unique(i):
        order = np.argsort(x[i == unit])
        dts.append(np.diff(x[i == unit][order]))
        dys.append(np.diff(y[i == unit][order]))
    return np.concatenate(dts), np.concatenate(dys)


def _search_wiener(model, data):
    """The Gaussian likelihood of the increments, ``N(mu dt, sigma^2
    dt)``, in ``(mu, log sigma)``."""
    if data is None or model.is_accelerated:
        return None
    dt, dy = _increments(data)

    def neg_ll(p):
        mu, sigma = p
        var = sigma**2 * dt
        return anp.sum(
            0.5 * anp.log(2 * np.pi * var) + (dy - mu * dt) ** 2 / (2 * var)
        )

    bounds = [(None, None), (0.0, None)]
    return [_canonical(neg_ll, model.params, bounds, float(dt.size))]


def _search_gamma_process(model, data):
    """The likelihood of the increments, ``Gamma(alpha dt, beta)``
    densities (a zero increment censored at the smallest positive one, the
    fit's default resolution), in ``(log alpha, log beta)``."""
    from scipy.special import gammainc, gammaln

    if data is None or model.is_accelerated:
        return None
    dt, dy = _increments(data)
    pos = dy > 0
    resolution = dy[pos].min()

    def neg_ll(p):
        alpha, beta = (float(v) for v in p)
        k = alpha * dt
        ll = np.sum(
            k[pos] * np.log(beta)
            + (k[pos] - 1) * np.log(dy[pos])
            - beta * dy[pos]
            - gammaln(k[pos])
        )
        ll += np.sum(np.log(gammainc(k[~pos], beta * resolution)))
        return -ll

    bounds = [(0.0, None), (0.0, None)]
    return [_canonical(neg_ll, model.params, bounds, float(dt.size))]


def _search_destructive(model, data):
    """The likelihood of the measurements the model kept, ``dist(beta0 +
    beta1 phi(x), sigma)`` (censored ones by their survival or CDF), in
    ``(beta0, beta1, log sigma)``."""
    x, y, c = (model.data[k] for k in ("x", "y", "c"))
    phi, dist = model._phi(x), model.distribution

    def neg_ll(p):
        b0, b1, sigma = (float(v) for v in p)
        loc = b0 + b1 * phi
        parts = [
            dist.log_df(y[c == 0], loc[c == 0], sigma),
            dist.log_sf(y[c == 1], loc[c == 1], sigma),
            dist.log_ff(y[c == -1], loc[c == -1], sigma),
        ]
        return -sum(float(np.sum(part)) for part in parts)

    params = [*model.beta, model.sigma]
    bounds = [(None, None), (None, None), (0.0, None)]
    return [_canonical(neg_ll, params, bounds, float(x.size))]


def _search_joint(model, data):
    """The likelihood the joint fit searches, by the adaptive nodes placed
    at the model's parameters, in its search space (the logs of the
    positive parameters, the log-Cholesky factor of the spread)."""
    if data is None:
        return None
    from surpyval.univariate.joint.joint_ph import search_space

    f, u, n = search_space(model, **data)
    # a coefficient in its covariate's units: the path means' shifts, then
    # the hazard's (search order)
    layout = model._layout
    shifts = [(at, col) for at, _, col in layout.shift_positions()]
    hazard = layout.hazard_positions()
    Z = np.asarray(data["Z"], dtype=float)[:, model._kept]
    return [Search(f, u, n).in_covariate_units(shifts + hazard, Z)]


def _search_equivalence(model, data):
    """The equivalent-scale likelihood (with the clock-rate Jacobian) at
    the model's parameters, in the logs of the positive ones and of k, and
    the covariates' coefficients; a k fitted at 0 is held out, and the
    likelihood must fall as k moves off it."""
    from surpyval.univariate.equivalence import _Data, _log_lik

    if data is None:  # (a starved fit: the model keeps its data)
        d = model._data
    else:
        d = _Data(
            data["x"],
            data["x2"],
            data.get("c"),
            data.get("n"),
            Z=data.get("Z"),
        )
    dist = model.dist
    at = len(dist.parameter_names)
    positive = [b[0] == 0 for b in dist.bounds]
    k0 = float(model.k)
    beta = np.asarray(model.params, dtype=float)[at + 1 :]

    def fun(u):
        theta = [
            anp.exp(u[j]) if pos else u[j] for j, pos in enumerate(positive)
        ]
        k = u[at] if k0 == 0 else anp.exp(u[at])
        return -_log_lik(dist, d, theta, k, u[at + 1 :])

    u = np.r_[
        [np.log(t) if pos else t for t, pos in zip(model.params, positive)],
        0.0 if k0 == 0 else np.log(k0),
        beta,
    ]
    held = ()
    if k0 == 0:
        held = (at,)
        step = np.zeros(u.size)
        step[at] = 1e-6 * np.median(d.h[d.h > 0]) / np.median(d.s[d.s > 0])
        assert fun(u + step) >= fun(u)
    # (a coefficient in one over its covariate's units)
    floor = np.r_[np.ones(at + 1), 1.0 / np.std(d.Z, axis=0)]
    return [Search(fun, u, d.size, held=held, floor=floor)]


def _search_service_ageing(model, data):
    """The likelihood of a life that ages with the time since a service, in
    the logs of its positive parameters and ``b`` times the typical time
    since a service; a parameter held in the fit is out of it."""
    if data is None:
        return None
    from surpyval.univariate._service_data import ServiceData, log_lik
    from surpyval.univariate._service_rate import to_core

    d = ServiceData(
        data["x"], list(data["services"]), data.get("c"), data.get("n")
    )
    params = np.asarray(model.params, dtype=float)
    positive = [lo == 0 for lo, _ in model._parameter_bounds()]
    k = len(model.dist.parameter_names)
    held = [q in model.fixed for q in model.parameter_names]
    at = np.array(
        [
            np.log(v) if pos else v * d.ref if j >= k else v
            for j, (v, pos) in enumerate(zip(params, positive))
        ]
    )[~np.array(held)]

    def fun(u):
        rest = iter(range(len(u)))
        natural = []
        for j, pos in enumerate(positive):
            if held[j]:
                natural.append(params[j])
                continue
            v = u[next(rest)]
            natural.append(anp.exp(v) if pos else v / d.ref if j >= k else v)
        core = to_core(model.rate_shape, natural[k:], d.ref)
        return -log_lik(model.dist, d, natural[:k], model.rate_shape, core)

    return [Search(fun, at, d.size)]


def _search_excess_hazard(model, data):
    """The excess hazard likelihood, rate table and all, in the natural
    log-rates and the coefficients (each in its covariate's units)."""
    if data is None:
        return None
    from surpyval.univariate.relative.excess_hazard import search_space

    fun, u, n_obs, floor = search_space(model, data)
    return [Search(fun, u, n_obs, floor=floor)]


def _search_gaps(model):
    """The Littlewood-Verrall likelihood where it was searched: in the
    logs of alpha and of psi at the first gap and at the next."""
    data = model._data
    return Search(
        lambda u: -data.log_likelihood(*np.exp(np.asarray(u, dtype=float))),
        np.asarray(model._u, dtype=float),
        float(model.n),
    )


def _search_bivariate_turnbull(model, data):
    """No search in parameters: the masses are on a simplex, most of its
    walls touching the maximum. The Karush-Kuhn-Tucker conditions instead,
    from the rows and rectangles: no mass's derivative above ``N``, and
    ``N`` where there is mass."""
    a, b = model.rectangles[..., 0], model.rectangles[..., 1]
    lower, upper = model.lower[:, None], model.upper[:, None]
    held = ((lower <= a) & (b <= upper)).all(axis=2)
    slope = (model.n / (held @ model.mass)) @ held / model.n.sum()
    assert slope.max() <= 1 + 1e-9
    np.testing.assert_allclose(slope[model.mass > 0], 1, atol=1e-7)


def _search_nonparametric(model, data):
    """No search in parameters: the masses that the curve drops by, each
    on the piece of time it is reported for (a failure time itself, for
    Kaplan-Meier), and the slope of the likelihood of the rows given their
    windows in the mass of every piece: 0 where there is mass, and nowhere
    above it."""
    times, drops = model.x, -np.diff(np.r_[1.0, model.R, 0.0])
    if model.model == "Turnbull":
        a, b = np.r_[-np.inf, times], np.r_[times, np.inf]
    else:
        a, b = np.r_[times, times[-1]], np.r_[times, np.inf]
    x, c, n, t = (np.asarray(model.data[k]) for k in "xcnt")
    left, right = (x, x) if x.ndim == 1 else x.T
    left = np.where(c == -1, -np.inf, left)[:, None]
    right = np.where(c == 1, np.inf, right)[:, None]
    exact = (left == right) & (a == left) & (b == left)
    left = np.where(left < right, np.maximum(left, t[:, :1]), left)
    held = (left < right) & (left <= a) & (b <= right) & (b > left) | exact
    seen = (t[:, :1] <= a) & (b <= t[:, 1:]) & (b > t[:, :1])
    p = np.where(np.abs(drops) < 1e-14, 0.0, drops)
    slope = (n / (held @ p)) @ held - (n / (seen @ p)) @ seen
    assert slope.max() <= 1e-6 * n.sum()
    np.testing.assert_allclose(slope[p > 1e-9] / n.sum(), 0, atol=1e-6)


def _search_shares(model, data):
    """No search: at each time the multinomial likelihood of what happened
    to the units at risk is highest at their shares, which the estimate is
    the product of."""
    if type(model).__name__ == "MultiState":
        for g in range(model.r.shape[0]):
            at = model.r[g] > 0
            np.testing.assert_allclose(
                np.delete(model.dA[at, g], g, axis=1).T * model.r[g][at],
                np.delete(model.d[g], g, axis=0)[:, at],
                atol=1e-12,
            )
        return
    alive = np.r_[1.0, 1.0 - model.CIF.sum(axis=0)][:-1]
    np.testing.assert_allclose(
        model.IIF * model.r, alive * model.d_e, atol=1e-9 * model.r.max()
    )


def _search_interval_causes(model, data):
    """The Karush-Kuhn-Tucker conditions, from the rows and the masses: no
    mass's derivative above ``N``, and ``N`` where there is mass."""
    a = np.r_[model.atom_lower, np.inf]
    b, cause = np.r_[model.atom_upper, np.inf], np.r_[model.atom_cause, -1]
    p = np.r_[model.atom_mass, model.beyond]
    left, right = model.data_xl[:, None], model.data_xr[:, None]
    kind = model.data_cause[:, None]
    inside = (left <= a) & (b <= right) & (b > left)
    inside |= (left == a) & (b == right) & (a == b)
    held = inside & ((kind == cause) | (kind == -1))
    slope = (model.data_n / (held @ p)) @ held / model.data_n.sum()
    assert slope.max() <= 1 + 1e-6
    np.testing.assert_allclose(slope[p > 1e-9], 1, atol=1e-6)


def _search_panel(model, data):
    """The slope of the working likelihood in the values of the mean function
    at the inspections, each step up or down that keeps it a mean function,
    and in the coefficients: none gains, at the fit, written from the rows
    of its panel."""
    if type(model).__name__.startswith("CauseSpecific"):
        for cause in model.event_types:
            _search_panel(model.models[cause], None)
        return
    panel = model._panel
    with_z = hasattr(model, "params")
    beta = model.params[model._kept] if with_z else np.zeros(1)
    Z = panel.Z if with_z else np.zeros((panel.n_units, 1))
    base = model.baseline_hat if with_z else model.mcf_hat
    w, unit = np.exp(Z @ beta), panel.unit

    def neg_ll(lam, b=beta):
        eta = (Z @ b)[unit]
        at = lam[panel.hi]
        count = panel.N
        if model.how == "MLE":
            first = np.r_[True, unit[1:] != unit[:-1]]
            at = at - np.where(first, 0.0, np.r_[0.0, at[:-1]])
            count = panel.n
        mean = at * np.exp(eta)
        logs = np.zeros(at.size)
        some = count > 0
        logs[some] = np.log(mean[some])
        return float(np.sum(mean - count * logs))

    here, size = neg_ll(base), 1e-4 * base[-1]
    starts = np.flatnonzero(np.diff(np.r_[-1.0, base]) > 0)
    for k in starts:
        # A level of the estimate, or the times from within it on, up a
        # little; the level, or the times up to within it, down
        end = np.searchsorted(base, base[k], "right")
        for j in range(k, end):
            up, down = base.copy(), base.copy()
            up[j:end] = np.minimum(
                up[j:end] + size, base[end] if end < base.size else np.inf
            )
            down[k : j + 1] = np.maximum(
                down[k : j + 1] - size, base[k - 1] if k else 0.0
            )
            assert min(neg_ll(up), neg_ll(down)) >= here - 1e-6
    if with_z:
        totals = panel.total if model.how == "MLE" else panel.N
        rows = slice(None) if model.how == "MLE" else unit
        last = panel.last if model.how == "MLE" else panel.hi
        slope = Z[rows].T @ (totals - w[rows] * base[last])
        size = totals @ np.abs(Z[rows]) + 1.0
        assert np.all(np.abs(slope) <= 1e-6 * size)


SEARCHES: dict[str, Callable] = {
    "PanelCountMCF": _search_panel,
    "PanelCountRegression": _search_panel,
    "CauseSpecificPanelCountMCF": _search_panel,
    "CauseSpecificPanelCountRegression": _search_panel,
    "CompetingRisks": _search_shares,
    "MultiState": _search_shares,
    "_IntervalCompetingRisks": _search_interval_causes,
    "NonParametric": _search_nonparametric,
    "BivariateTurnbullModel": _search_bivariate_turnbull,
    "EquivalenceModel": _search_equivalence,
    "ServiceAgeingModel": _search_service_ageing,
    "ExcessHazard": _search_excess_hazard,
    "JointModel": _search_joint,
    "Parametric": _search_parametric,
    "MixtureModel": _search_mixture,
    "RoystonParmarModel": _search_royston_parmar,
    "ParametricRegressionModel": _search_regression,
    "DistributionalRegressionModel": _search_regression,
    "MixtureCureModel": _search_regression,
    "PromotionTimeCureModel": _search_regression,
    "ZeroInflatedModel": _search_regression,
    "FrailtyModel": _search_frailty,
    "CompetingRisksFrailty": _search_causes_frailty,
    "CoxFrailtyModel": _search_cox_frailty,
    "CoxMixedEffectsModel": _search_cox_mixed_effects,
    "SemiParametricRegressionModel": _search_cox,
    "NestedCaseControlModel": _search_cox,
    "ProportionalOddsModel": _search_proportional_odds,
    "IntervalCoxPHModel": _search_interval_cox,
    "DiscreteTimeCompetingRisksModel": _search_discrete_time_causes,
    "DiscreteTimeMultiState": _search_discrete_time_multistate,
    "DiscreteTimeRegressionModel": _search_discrete_time,
    "CoxNPMLEModel": _search_cox_npmle,
    "FineGrayModel": _search_fine_gray,
    "GhoshLinModel": _search_ghosh_lin,
    "CompetingRisksProportionalHazards": _search_crph,
    "MultiStateProportionalHazards": _search_multistate_cox,
    "ParametricMultiState": _search_parametric_multistate,
    "JointFrailtyModel": _search_joint_frailty,
    "SharedFrailtyModel": _search_shared_frailty,
    "NestedFrailtyModel": _search_nested_frailty,
    "ParametricMultiStateRegression": (
        _search_parametric_multistate_regression
    ),
    "PanelMultiState": _search_panel_multistate,
    "ParametricPanelMultiState": _search_parametric_panel_multistate,
    "ParametricPanelMultiStateRegression": (
        _search_parametric_panel_multistate
    ),
    "PanelMultiStateRegression": _search_panel_multistate,
    "ParametricCompetingRisks": _search_parametric_competing_risks,
    "ParametricCompetingRisksRegression": (
        _search_parametric_competing_regression
    ),
    "ParametricRecurrenceModel": _search_recurrence,
    "ProportionalIntensityModel": _search_recurrence,
    "RecurrentCoxModel": _search_recurrent_cox,
    "RecurrentCoxFrailtyModel": _search_recurrent_cox_frailty,
    "RenewalModel": _search_recurrence,
    "RenewalRegressionModel": _search_recurrence,
    "CauseSpecificFrailty": _search_cause_specific_frailty,
    "CauseSpecificNHPP": _search_cause_specific_nhpp,
    # (each cause's own proportional-intensity model, as above)
    "CauseSpecificProportionalIntensity": _search_cause_specific_nhpp,
    # (each cause's own Andersen-Gill model)
    "CauseSpecificAndersenGill": _search_cause_specific_cox,
    "CopulaModel": _search_copula,
    "CopulaRegressionModel": _search_copula_regression,
    # (a copula of more than two series)
    "MultivariateCopulaModel": _search_copula,
    "WienerProcessModel": _search_wiener,
    "GammaProcessModel": _search_gamma_process,
    "DestructiveDegradationModel": _search_destructive,
    # A whole number of faults, found exactly: no gradient to check (the
    # case is in NOT_DIFFERENTIABLE; its own tests compare the estimate
    # with a search over every whole number).
    "JelinskiMorandaModel": lambda model, data: (),
    "LittlewoodVerrallModel": lambda model, data: [_search_gaps(model)],
}


def test_every_family_has_its_check():
    # (a family whose fits are all known failures has none yet)
    missing = sorted(
        {
            case.model_class.rpartition(".")[2]
            for case in CASES
            if case.applies("maximum") and "maximum" not in case.xfail
        }
        - set(SEARCHES)
    )
    assert not missing, (
        "give these model classes their likelihood in SEARCHES: " f"{missing}"
    )


# -- the check itself, and the differences this module takes ----------------


def test_a_saddle_with_a_gradient_is_not_a_verified_maximum():
    """``is_local_minimum`` refuses a point by its numbers, whatever
    search reached it: a scaled gradient of (-4e-08, -3e-08, -0.0036) and
    scaled Hessian eigenvalues of (-1.12, 0.91, 24.05) (per observation,
    as a failing run reported them) are not a maximum of a likelihood;
    nor is either fault alone."""
    n_obs = 5.0
    g = n_obs * np.array([-4e-08, -3e-08, -0.0036])
    saddle = n_obs * np.diag([-1.12, 0.91, 24.05])
    bowl = n_obs * np.diag([1.12, 0.91, 24.05])
    x = np.zeros(3)

    def refused(grad, H):
        def fun(v):
            return float(grad @ v + 0.5 * v @ H @ v)

        return not is_local_minimum(
            fun, lambda v: grad + H @ v, lambda v: H, x, obj_scale=n_obs
        )

    assert refused(g, saddle)
    assert refused(np.zeros(3), saddle)
    assert refused(g, bowl)
    assert not refused(np.zeros(3), bowl)


def test_577_differences_are_taken_in_each_components_unit():
    """The check of a coefficient near 0 whose covariate is in millionths
    does not turn on the last bit of the estimate. The proportional
    intensity of the cause with no covariate effect is such a fit: its
    likelihood is in plain numpy, so this module differences it, and in
    steps from a unit of 1 the coefficient's differences were rounding
    noise (see :func:`_derivatives`): the same verified maximum passed or
    failed by the build. In the covariate's unit every nearby point gives
    the same curvature."""
    case = next(
        c for c in CASES if c.name == "CauseSpecificProportionalIntensity"
    )
    data = _small_scale(case)
    model, _ = _said(lambda: case.fit(data))
    assert model.models["b"].maximum == "verified"
    (search,) = (
        s for s in _search_cause_specific_nhpp(model, data) if s.name == "'b'"
    )
    x = np.asarray(search.x, dtype=float)
    floor = np.asarray(search.floor, dtype=float)
    # the coefficient is near 0 in a unit of a million
    assert floor[-1] == 1e6 and abs(x[-1]) < 1.0
    scale = np.maximum(np.abs(x), floor)
    eigenvalues = []
    for k in range(6):
        at = search._replace(x=x * (1 + k * 1e-12))
        assert at.verified(), at.why()
        _, _, _, hess, _ = at._parts()
        H = np.asarray(hess(np.asarray(at.x, dtype=float)), dtype=float)
        eigenvalues.append(
            np.linalg.eigvalsh(0.5 * (H + H.T) * np.outer(scale, scale))
        )
    eigenvalues = np.array(eigenvalues) / search.n_obs
    assert (eigenvalues > 0).all()
    np.testing.assert_allclose(
        eigenvalues, np.tile(eigenvalues[0], (6, 1)), rtol=1e-3
    )
