r"""A life that ages faster the longer since its last service.

Greasing a bearing, changing an engine's oil or the water of a vase does
not make the thing new. It makes it age slowly again: the longer since the
last service, the faster it ages, until the next one. So a service resets
the *rate* of ageing, not the age.

``ServiceAgeing(Weibull)`` fits that. With :math:`s(u)` the time since the
last service at age :math:`u` (since new, before the first), an item ages
at the rate :math:`r(s)`, :math:`r(0) = 1`, and by age :math:`t` has the
*effective age*

.. math::
    v(t) = \int_0^t r(s(u))\,du ,

the age at which an item serviced without a pause would be as worn. The
life is a distribution :math:`F` of the effective age: the item has failed
by :math:`t` with probability :math:`F(v(t))`. Two shapes of the rate:

- ``rate="exponential"``: :math:`r(s) = e^{b s}`. ``b`` is per unit of
  time; below 0 an item ages *slower* the longer it is left alone, as where
  the servicing itself does harm.
- ``rate="power"``: :math:`r(s) = 1 + (s / \theta)^p`. ``theta`` is a
  time: that long after a service an item ages twice as fast as just after
  it. ``p = 1`` is a straight line.

``b`` (or ``theta`` and ``p``) and the distribution's parameters are fitted
together, by maximum likelihood.

The likelihood
--------------
Between two services :math:`g` apart an item ages :math:`R(g) = \int_0^g
r(s)\,ds`, which both shapes give in closed form, so :math:`v` is a sum
over an item's gaps with no steps in time. Then

- a failure at age :math:`t` contributes the density in time,
  :math:`f(v(t))\,r(s(t))`, with :math:`s` read just before the failure;
- an item still running contributes :math:`S(v(t))`, one that had failed
  before it was seen :math:`F(v(t))`, and one that failed between two
  inspections :math:`S(v(t_1)) - S(v(t_2))`;
- an item that came under observation at age :math:`t_l` is divided by
  :math:`S(v(t_l))`, so its services before then are needed too.

The factor :math:`r(s(t))` is the rate at the failure itself. An
accelerated life with the item's *average* rate in its place is another
model, and gives another answer.

What the data can say of the rate
---------------------------------
The rate is learned from items that were serviced differently: at the same
age one has just been serviced, and another not for a while.

- If **no item was serviced** before its end, every item has the same
  effective age :math:`v(t)`, and :math:`F(v(t))` is one distribution of
  :math:`t`. Any rate fits as well, with another life to match. The fit
  refuses such data.
- If **every item had the same schedule**, the same is true, unless the
  life is smooth over a service interval. With many services in a life the
  rate still shows, by when between two services the failures fall. With
  one or two only the assumed family says anything of it.

So the fit measures it. ``rate_share`` is how much of what it knows of the
rate would be left if the life could have any smooth shape, and not only
the family's: near 1 it comes from how the items were serviced, near 0
from having assumed, say, a Weibull. ("Any smooth shape" is the fitted
life's hazard times a smooth curve in the effective age, with 6 numbers of
its own that are free to bend it.) Below 0.8 the fit warns. A small share
is not a small effect, and a large one is not a precise estimate: that is
what the bounds are for.

With ``rate="power"`` and ``p`` fitted, the likelihood has no highest point
where the longest time since a service in the data is a failure's: a rate
that shoots up just there makes that one failure as likely as you please.
The fit is then the usual peak inside the range, and its ``maximum`` says
``"local maximum"``, as for a distribution with an offset.

With ``p`` held the likelihood can be highest as ``theta`` goes to 0, which is
no member: a rate that is all rise. The fit is then refused, or, where there
is an ordinary peak short of that, it is that peak, with a warning, and its
``maximum`` is ``"local maximum"`` too.

References
----------
Cox, D. R. and Oakes, D. (1984). *Analysis of Survival Data*, section 5.2
(time-dependent acceleration). Chapman and Hall.

Bickel, P. J., Klaassen, C. A. J., Ritov, Y. and Wellner, J. A. (1993).
*Efficient and Adaptive Estimation for Semiparametric Models*. Johns
Hopkins University Press.

Royston, P. and Parmar, M. K. B. (2002). Flexible parametric proportional
hazards and proportional odds models for censored survival data.
*Statistics in Medicine* 21, 2175-2197.

Self, S. G. and Liang, K.-Y. (1987). Asymptotic properties of maximum
likelihood estimators and likelihood ratio tests under nonstandard
conditions. *Journal of the American Statistical Association* 82, 605-610.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad, hessian
from scipy.stats import chi2

import surpyval.utils.boxed_numpy as anp
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate import _service_ageing_bounds as _bounds
from surpyval.univariate._profile_proof import Verdict
from surpyval.univariate._service_data import (
    ServiceData,
    free_shape_score,
    log_lik,
    rate_share,
)
from surpyval.univariate._service_mean import mean_life
from surpyval.univariate._service_proof import (
    judge,
    judge_p,
    judge_power,
    refuse_no_maximum,
)
from surpyval.univariate._service_rate import (
    P_RANGE,
    SHAPES,
    SUPPORT,
    Schedule,
    log_rate,
    to_core,
    to_natural,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.utils.aliases import canonical_name, family_name
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.linalg import standard_errors_of, wald_bound_on_support
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    estimates_only_active,
    fit_anyway,
    fitted_anyway,
    maximum_entry,
    reached,
    restored_gap,
    restored_maximum,
    warn_local_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    ask_for_99_percent,
    check_alpha_ci,
    check_bound_method,
    check_option,
    option_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

#: The lifetime distributions it takes: those on the positive half-line
#: that are closed under a change of scale.
DISTRIBUTIONS = ("Weibull", "LogNormal", "LogLogistic", "Gamma", "Exponential")

#: What ``cb`` and ``cb_at_interval`` bound.
_CB_ON = ("sf", "R", "ff", "F", "Hf")

_METHODS = ("wald", "lr", "bootstrap", "bca")

#: The share of the information on the rate (``rate_share``) below which
#: the fit says that its answer rests on the assumed family.
ENOUGH = 0.8

#: How far a parameter of the rate may run, on the scale it is searched
#: on, before the fit asks whether it has a finite maximum: ``b`` times the
#: longest gap, and ``log kappa``.
_FAR = 7.0


def _check_distribution(dist: Any) -> None:
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    if not isinstance(dist, ParametricFitter):
        raise ValueError(
            "ServiceAgeing takes a lifetime distribution (Weibull, "
            "LogNormal, LogLogistic, Gamma or Exponential); got "
            f"{dist!r}."
        )
    # (one of the user's own that is built on one of them is taken too)
    if family_name(dist) not in DISTRIBUTIONS:
        raise ValueError(
            "A life that ages with the time since a service is not "
            f"available with the {dist.name} distribution: it takes one of "
            f"{', '.join(DISTRIBUTIONS)} (lifetimes on the positive "
            "half-line, whose scale the effective age can stretch)."
        )


def _check_fixed(fixed: Any, shape: str, dist: Any) -> dict[str, float]:
    """``fixed`` as the rate's parameters held in the fit."""
    if fixed is None:
        return {}
    if not isinstance(fixed, dict):
        raise ValueError(
            "fixed is a dict of the rate's parameters to hold and their "
            f"values, e.g. {{'p': 1}}; got {fixed!r}."
        )
    out = {}
    names = SHAPES[shape]
    for name, value in fixed.items():
        if name in dist.parameter_names:
            raise ValueError(
                f"fixed holds the rate's parameters only, {list(names)}; "
                f"{name!r} is the {dist.name} distribution's, which this "
                "fit always estimates."
            )
        if name not in names:
            other = [s for s, own in SHAPES.items() if name in own]
            hint = f" {name!r} is of rate={other[0]!r}." if other else ""
            raise ValueError(
                f"fixed names {name!r}, but the parameters of the "
                f"{shape!r} rate are {list(names)}.{hint}"
            )
        try:
            held = float(value)
        except (TypeError, ValueError):
            held = np.nan
        positive = SUPPORT[name][0] == 0
        if not np.isfinite(held) or (positive and held <= 0):
            above = " above 0" if positive else ""
            raise ValueError(
                f"fixed[{name!r}] must be a finite number{above}; got "
                f"{value!r}."
            )
        out[name] = held
    return out


# -- the search --------------------------------------------------------------
class _Search:
    """The coordinates the fit is searched in: the distribution's
    parameters relative to a start (as a log for a positive one), then the
    rate's that are fitted, ``b ref``, or ``log kappa`` and ``log p``
    (``kappa = (ref / theta)^p``). All are of order 1 whatever the units
    of the data."""

    def __init__(
        self,
        dist: Any,
        shape: str,
        ref: float,
        fixed: dict[str, float],
        theta0: npt.ArrayLike,
    ) -> None:
        self.dist, self.shape, self.ref = dist, shape, float(ref)
        self.fixed = fixed
        self.positive = [b[0] == 0 for b in dist.bounds]
        self.theta0 = np.asarray(theta0, dtype=float)
        self.free = [q for q in SHAPES[shape] if q not in fixed]

    def core(self, u: Any) -> tuple:
        """The rate's core parameters at its coordinates ``u``."""
        at = dict(zip(self.free, range(len(self.free))))
        if self.shape == "exponential":
            if "b" in at:
                return (u[0] / self.ref,)
            return (self.fixed["b"],)
        p = anp.exp(u[at["p"]]) if "p" in at else self.fixed["p"]
        if "theta" in at:
            return (anp.exp(u[at["theta"]]), p)
        log_ratio = np.log(self.ref) - np.log(self.fixed["theta"])
        return (anp.exp(p * log_ratio), p)

    def theta(self, v: Any) -> list:
        return [
            (
                self.theta0[j] * anp.exp(v[j])
                if positive
                else self.theta0[j] + v[j]
            )
            for j, positive in enumerate(self.positive)
        ]

    def model(self, v: Any) -> tuple[list, tuple]:
        return self.theta(v), self.core(v[len(self.positive) :])

    def start(self, theta: npt.ArrayLike, u: npt.ArrayLike) -> npt.NDArray:
        """The coordinates of the distribution's parameters ``theta`` and
        the rate's coordinates ``u``."""
        th = np.asarray(theta, dtype=float)
        own = [
            np.log(th[j] / self.theta0[j]) if pos else th[j] - self.theta0[j]
            for j, pos in enumerate(self.positive)
        ]
        return np.concatenate([own, np.asarray(u, dtype=float).ravel()])

    def rate_from(self, natural: npt.NDArray) -> npt.NDArray:
        """The rate's coordinates of its reported parameters."""
        if self.shape == "exponential":
            return np.array([natural[0] * self.ref])[: len(self.free)]
        theta, p = natural
        out = {
            "theta": p * (np.log(self.ref) - np.log(theta)),
            "p": np.log(p),
        }
        return np.array([out[q] for q in self.free])

    def jacobian(self, v: npt.NDArray) -> npt.NDArray:
        """The slope of the reported parameters in the coordinates."""
        theta, core = self.model(v)
        k, names = len(theta), SHAPES[self.shape]
        out = np.zeros((k + len(names), v.size))
        for j, positive in enumerate(self.positive):
            out[j, j] = float(theta[j]) if positive else 1.0
        at = {q: k + i for i, q in enumerate(self.free)}
        if self.shape == "exponential":
            if at:
                out[k, at["b"]] = 1.0 / self.ref
            return out
        # log theta = log ref - log kappa / p
        kappa, p = float(core[0]), float(core[1])
        own = float(to_natural("power", (kappa, p), self.ref)[0])
        if "theta" in at:
            out[k, at["theta"]] = -own / p
            if "p" in at:
                out[k, at["p"]] = own * np.log(kappa) / p
        if "p" in at:
            out[k + 1, at["p"]] = p
        return out

    def far_off(
        self, u: npt.NDArray, longest: float
    ) -> tuple[str, npt.NDArray] | None:
        """The parameter that is far out, and the rate further out
        still."""
        for j, (q, value) in enumerate(zip(self.free, u)):
            size = abs(value) * longest / self.ref if q == "b" else value
            if q in ("b", "theta") and size > _FAR:
                further = np.array(u, dtype=float)
                further[j] = 1.5 * value if q == "b" else value + 5.0
                return q, further
        return None

    def p_ran_off(self, u: npt.NDArray) -> bool:
        """Whether ``p`` has left the range it is looked for in."""
        if "p" not in self.free:
            return False
        low, high = np.log(P_RANGE)
        return not low < u[self.free.index("p")] < high


def _objective(search: _Search, d: ServiceData) -> Any:
    def fun(v: Any) -> Any:
        theta, core = search.model(v)
        return -log_lik(search.dist, d, theta, search.shape, core)

    return fun


def _profile(
    dist: Any, d: ServiceData, shape: str, core: tuple
) -> tuple[float, npt.NDArray] | None:
    """The log-likelihood maximised over the distribution's parameters at
    a known rate, and where: the distribution's own fit to the effective
    ages. ``None`` where it has none."""
    with ignoring_warnings(), fit_anyway(), np.errstate(all="ignore"):
        try:
            x, tl = d.as_univariate(
                np.asarray(d.ages(shape, core), dtype=float)
            )
            if not np.isfinite(x).all():
                return None
            fitted = dist.fit(x, d.c, d.n, tl=tl)
            theta = np.asarray(fitted.params, dtype=float)
            value = float(log_lik(dist, d, list(theta), shape, core))
        except Exception:
            return None
    return (value, theta) if np.isfinite(value) else None


def _grid(search: _Search, longest: float) -> list[npt.NDArray]:
    """Where the rate's coordinates are first looked for."""
    if not search.free:
        return [np.zeros(0)]
    if search.shape == "exponential":
        most = 5.0 * search.ref / longest
        at = (-3.0, -1.0, -0.3, 0.0, 0.3, 1.0, 3.0, most)
        return [np.array([u]) for u in at]
    kappa = np.log([0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    if search.free == ["theta"]:
        return [np.array([k]) for k in kappa]
    powers = (0.5, 1.0, 2.0, 4.0, 8.0)
    if search.free == ["p"]:
        return [np.array([np.log(p)]) for p in powers]
    # theta from well inside the typical time since a service to the
    # longest: a rate with a large p says something only from theta on
    far = longest / search.ref
    thetas = np.unique([0.3, 1.0, 2.0, 0.5 * far, 0.9 * far])
    return [
        np.array([-p * np.log(theta), np.log(p)])
        for p in powers
        for theta in thetas
    ]


class _Found:
    """What a fit's search came to: ``value`` the log-likelihood, the
    coordinates ``v`` in ``search``, and the parameter that ``ran`` off."""

    def __init__(self, value: float, search: _Search, v: npt.NDArray) -> None:
        self.value, self.search, self.v = value, search, v
        self.ran: str | None = None


def _climb(
    dist: Any,
    d: ServiceData,
    shape: str,
    fixed: dict[str, float],
    starts: list[tuple[npt.NDArray, npt.NDArray]],
) -> list[_Found]:
    from surpyval.univariate.parametric.fitters import preconditioned_bfgs

    out = []
    for theta, u in starts:
        search = _Search(dist, shape, d.ref, fixed, theta)
        fun = _objective(search, d)
        with np.errstate(all="ignore"), ignoring_warnings():
            res = preconditioned_bfgs(
                fun,
                search.start(theta, u),
                jac=grad(fun),
                floor=1.0,
                obj_scale=d.size,
            )
            v = np.asarray(res.x, dtype=float)
            value = -float(fun(v))
        if np.isfinite(value) and np.isfinite(v).all():
            found = _Found(value, search, v)
            found.ran = _ran_off(d, found)
            out.append(found)
    return out


def _ran_off(d: ServiceData, found: _Found) -> str | None:
    """The parameter of the rate that has no finite best value from where
    the search stopped: ``p`` out of the range it is looked for in, or
    ``b`` or ``theta`` far out with the likelihood no lower further out
    still."""
    search = found.search
    u = found.v[len(search.positive) :]
    if search.p_ran_off(u):
        return "p"
    far = search.far_off(u, d.longest)
    if far is None:
        return None
    name, further = far
    beyond = _profile(search.dist, d, search.shape, search.core(further))
    if beyond is not None and beyond[0] < found.value - 1e-7 * d.size:
        return None
    return name


def _starts(
    fitter: ServiceAgeingFitter,
    d: ServiceData,
    shape: str,
    fixed: dict[str, float],
    init: Any,
) -> list[tuple[npt.NDArray, npt.NDArray]]:
    """The places the search climbs from: the best of a coarse grid of the
    rate (for each ``p`` of the grid, where it is fitted), each with the
    distribution fitted to its effective ages, and ``init``."""
    dist = fitter.dist
    search = _Search(dist, shape, d.ref, fixed, np.ones(len(dist.bounds)))
    best: dict[float, tuple[float, npt.NDArray, npt.NDArray]] = {}
    for u in _grid(search, d.longest):
        found = _profile(dist, d, shape, search.core(u))
        if found is None:
            continue
        key = float(u[1]) if u.size == 2 else 0.0
        if key not in best or found[0] > best[key][0]:
            best[key] = (*found, u)
    starts = [(theta, u) for _, theta, u in best.values()]
    if init is not None:
        names = fitter.names(shape)
        init = np.asarray(init, dtype=float).ravel()
        if init.size != len(names):
            raise ValueError(
                f"init holds {len(names)} values, {names}; got {init.size}."
            )
        k = len(dist.bounds)
        rate = init[k:].copy()
        for j, name in enumerate(SHAPES[shape]):
            rate[j] = fixed.get(name, rate[j])
        with np.errstate(all="ignore"):
            u = search.rate_from(rate)
        if np.isfinite(u).all():
            starts.insert(0, (init[:k], u))
    return starts


class _Answer:
    """What the fit reports: the distribution's parameters, the rate's
    ``core``, the state of its maximum, where it was ``found`` (``None``
    for no effect, the edge of a power rate), and a better fit ``beyond``
    the range of ``p``, if the search met one."""

    def __init__(
        self,
        d: ServiceData,
        found: _Found | None,
        none: tuple[npt.NDArray, tuple] | None,
        maximum: str,
        beyond: _Found | None = None,
    ) -> None:
        self.found, self.maximum, self.beyond = found, maximum, beyond
        #: Whether theta at 0, which is no member, is known to do better
        self.short_of_limit = False
        if found is None:
            assert none is not None
            self.theta, self.core = none
        else:
            theta, core = found.search.model(found.v)
            self.theta = np.array([float(q) for q in theta])
            self.core = tuple(float(q) for q in core)

    @property
    def edge(self) -> bool:
        return self.found is None


def _choose(
    d: ServiceData,
    shape: str,
    dist: Any,
    fixed: dict[str, float],
    found: list[_Found],
    null: tuple[float, npt.NDArray] | None,
    unbounded: str | None,
) -> _Answer:
    """The best peak inside the range of the rate's parameters, no effect
    among them; a parameter that runs off where there is none, or where
    the limit it runs to fits better."""
    slack = 1e-7 * d.size
    inside = [f for f in found if f.ran is None]
    none = None
    if shape == "power" and null is not None:
        # (A climb that came down to no effect found no peak of its own.)
        inside = [f for f in inside if f.value > null[0] + slack]
    top = max(inside, key=lambda f: f.value, default=None)
    value = -np.inf if top is None else top.value
    if shape == "power" and null is not None and top is None:
        powers = [fixed["p"]] if "p" in fixed else np.geomspace(*P_RANGE, 25)
        if _falls_from_none(dist, d, null[1], powers):
            value = null[0]
            none = (null[1], (0.0, fixed.get("p", 1.0)))
    out = max(
        (f for f in found if f.ran is not None),
        key=lambda f: f.value,
        default=None,
    )
    if top is None and none is None:
        if out is None and unbounded:
            raise NoFiniteMaximumError(unbounded)
        if out is None:
            raise ValueError(
                "The search failed from every start: check the data, or "
                "give a start with init."
            )
        if unbounded and out.ran == "p":
            raise NoFiniteMaximumError(unbounded)
        return _Answer(d, out, None, "no finite maximum")
    beyond = None
    if out is not None and out.value > value + slack:
        if out.ran != "p":
            return _Answer(d, out, None, "no finite maximum")
        # A rate that is a step fits better, or one with no shape at all.
        beyond = out
    state = "local maximum" if unbounded or beyond else reached(True)
    return _Answer(d, top, none, state, beyond)


def _fit(
    fitter: ServiceAgeingFitter,
    d: ServiceData,
    shape: str,
    fixed: dict[str, float],
    init: Any = None,
    tell: bool = True,
    near: bool = False,
    again: int = 3,
) -> ServiceAgeingModel:
    """The fit. ``tell`` is False for a refit whose data are a resample of
    a fit's that has been told (a bootstrap's); ``near`` climbs from
    ``init`` alone, where it can. Where the proof of the answer meets a
    better one it is searched from there, up to ``again`` times."""
    dist = fitter.dist
    learns = [q for q in SHAPES[shape] if q not in fixed]
    if learns and tell:
        _refuse_never(fitter, d, learns)
    unbounded = refuse_no_maximum(fitter, d, shape, fixed)

    found: list[_Found] = []
    if near and init is not None:
        k = len(dist.bounds)
        first = _Search(dist, shape, d.ref, fixed, init[:k])
        with np.errstate(all="ignore"):
            u = first.rate_from(np.asarray(init[k:], dtype=float))
        if np.isfinite(u).all():
            found = _climb(dist, d, shape, fixed, [(init[:k], u)])
    if not found or found[0].ran:
        starts = _starts(fitter, d, shape, fixed, init)
        if not starts:
            raise ValueError(
                f"The {dist.name} distribution could not be fitted to the "
                "effective ages at any rate of ageing: check the data (are "
                "there enough distinct failure ages?)."
            )
        found += _climb(dist, d, shape, fixed, starts)
    null = None
    if SHAPES[shape][0] in learns:
        none = (0.0,) if shape == "exponential" else (0.0, 1.0)
        null = _profile(dist, d, shape, none)
    answer = _choose(d, shape, dist, fixed, found, null, unbounded)
    if answer.maximum != "no finite maximum" and not _is_peak(answer, d, dist):
        answer.maximum = "unverified"
    if answer.maximum in PASSED_CHECKS and list(fixed) == ["theta"]:
        _no_effect_does_better(dist, d, answer)
    gap = None
    if tell and not (fitted_anyway() or estimates_only_active()):
        proof = _proof(fitter.name, dist, d, shape, fixed, answer)
        if proof.refusal is not None:
            # (a limit does better than any answer: an ordinary peak short
            # of it is kept, and said to be no more than that)
            if answer.maximum in PASSED_CHECKS and proof.at_peak:
                answer.maximum, answer.short_of_limit = "local maximum", True
            elif proof.better is None or not again:
                raise NoFiniteMaximumError(proof.refusal)
            else:
                return _fit(
                    fitter,
                    d,
                    shape,
                    fixed,
                    proof.better,
                    tell,
                    True,
                    again - 1,
                )
        elif proof.better is not None and again:
            return _fit(
                fitter, d, shape, fixed, proof.better, tell, near, again - 1
            )
        if proof.gap is not None and answer.maximum in PASSED_CHECKS:
            answer.maximum, gap = reached(True, proven=True), proof.gap

    model = ServiceAgeingModel()
    model.dist = dist
    model.rate_shape = shape
    model.fixed = dict(fixed)
    natural = to_natural(shape, answer.core, d.ref)
    if answer.edge and "p" not in fixed:
        natural[1] = np.nan
    model.params = np.concatenate([answer.theta, natural])
    model.maximum, model.maximum_gap = answer.maximum, gap
    model._no_highest_point = bool(
        unbounded and answer.maximum == "local maximum"
    )
    model.longest_gap = d.longest
    model._ref = d.ref
    model._data = d
    model.data = d.to_arrays()
    model._neg_ll = -float(
        log_lik(dist, d, list(answer.theta), shape, answer.core)
    )
    model._null_neg_ll = None if null is None else -float(null[0])
    if answer.found is not None:
        model._covariance = _covariance(answer.found, d)
    _say_maximum(answer, model)
    if learns and tell and answer.maximum != "no finite maximum":
        steps = _directions(shape, answer.core, learns, d.ref, answer.edge)
        model.rate_share = rate_share(
            dist, d, answer.theta, shape, answer.core, steps
        )
        _tell_share(fitter, d, model.rate_share)
    return model


def _no_effect_does_better(dist: Any, d: ServiceData, answer: _Answer) -> None:
    """With ``theta`` held a rate goes back to a constant one as ``p`` goes
    to 0, and to infinity where no gap is longer than ``theta``. Where a
    constant one does as well as the answer, ``p`` has no best value: the
    likelihood is only flat where the search stopped."""
    none = _profile(dist, d, "power", (0.0, 1.0))
    found = answer.found
    if none is None or found is None or found.value > none[0]:
        return
    found.ran, answer.maximum = "p", "no finite maximum"


def _proof(
    name: str,
    dist: Any,
    d: ServiceData,
    shape: str,
    fixed: dict[str, float],
    answer: _Answer,
) -> Verdict:
    """What is proven of the answer."""
    if shape == "exponential":
        b = float(answer.core[0])
        return judge(dist, d, answer.theta, b, "b" in fixed)
    if list(fixed) == ["p"]:
        kappa = float(answer.core[0])
        return judge_power(name, dist, d, answer.theta, kappa, fixed["p"])
    if list(fixed) == ["theta"] and answer.found is not None:
        at = float(answer.core[1])
        return judge_p(dist, d, answer.theta, fixed["theta"], at)
    return Verdict()


def _is_peak(answer: _Answer, d: ServiceData, dist: Any) -> bool:
    """Whether the answer passes the checks of a maximum: a zero gradient
    and a likelihood that curves down every way. At no effect they are of
    the distribution's parameters (that the likelihood falls as the rate
    starts to rise has been checked)."""
    from surpyval.univariate.parametric.fitters import is_local_minimum

    if answer.found is not None:
        fun = _objective(answer.found.search, d)
        at = answer.found.v
    else:
        core = answer.core
        search = _Search(
            dist, "power", d.ref, {"theta": d.ref, "p": 1.0}, answer.theta
        )

        def fun(v: Any) -> Any:
            return -log_lik(dist, d, search.theta(v), "power", core)

        at = np.zeros(answer.theta.size)
    with np.errstate(all="ignore"):
        return is_local_minimum(
            fun, grad(fun), hessian(fun), at, floor=1.0, obj_scale=d.size
        )


def _falls_from_none(
    dist: Any, d: ServiceData, theta: npt.NDArray, powers: Any
) -> bool:
    """Whether the likelihood falls as a power rate starts to rise from
    none, for each ``p`` of ``powers``."""

    def slope(p: float) -> float:
        return float(
            grad(
                lambda kappa: log_lik(
                    dist, d, list(theta), "power", (kappa, float(p))
                )
            )(0.0)
        )

    with np.errstate(all="ignore"):
        return all(slope(p) < 1e-6 * d.size for p in powers)


def _directions(
    shape: str, core: tuple, learns: list[str], ref: float, edge: bool
) -> npt.NDArray:
    """The steps in the core parameters that :func:`rate_share` asks
    about: the first of the rate's parameters that is fitted, then the
    other."""
    if shape == "exponential":
        return np.array([[1.0 / ref]])
    kappa, p = core
    at_theta, at_p = [max(kappa, 1e-2), 0.0], [0.0, p]
    if edge:
        # one-sided at kappa = 0: the likelihood goes on past it
        return np.array([at_theta])
    if "theta" not in learns:
        # theta held: kappa = (ref / theta)^p moves with p
        return np.array([[kappa * np.log(max(kappa, 1e-300)), p]])
    return np.array([at_theta] + ([at_p] if "p" in learns else []))


def _covariance(found: _Found, d: ServiceData) -> npt.NDArray | None:
    """The inverse observed information, over the reported parameters
    (rows and columns of zeros for a fixed one); ``None`` where it is not
    positive definite."""
    with np.errstate(all="ignore"):
        try:
            info = np.asarray(hessian(_objective(found.search, d))(found.v))
            if not np.isfinite(info).all():
                return None
            info = 0.5 * (info + info.T)
            np.linalg.cholesky(info)
            slope = found.search.jacobian(found.v)
            cov = slope @ np.linalg.inv(info) @ slope.T
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            return None
    return 0.5 * (cov + cov.T) if np.isfinite(cov).all() else None


# -- what the user is told -------------------------------------------------
_TELL_APART = (
    "Give the fit items whose times between services differ (another site's, "
    "a trial of a longer interval, services that came late)"
)


#: How often a fit found an effect that wasn't there, at one schedule with
#: a service or two in a life, where the life wasn't the family fitted:
#: test_false_effects_where_the_share_is_low.
_FALSE_EFFECTS = "23% to 58%"


def _refuse_never(
    fitter: ServiceAgeingFitter, d: ServiceData, learns: list[str]
) -> None:
    if d.schedules() != "never" or fitted_anyway():
        return
    raise ValueError(
        "No item was serviced before its end, so the data can't tell a rate "
        "of ageing that changes with the time since a service from the "
        "life's own shape: every item has the same effective age, and any "
        f"value of {' and '.join(learns)} fits as well with another life to "
        f"match. {_TELL_APART}; or fit the life alone, "
        f"{fitter.dist.name}.fit(x, c, n)."
    )


def _tell_share(
    fitter: ServiceAgeingFitter, d: ServiceData, share: float
) -> None:
    """Warn where what is known of the rate comes from the assumed family
    and not from the servicing. (The trial it quotes is
    ``tests/calibration/test_coverage_service_ageing.py``.)"""
    if share >= ENOUGH:
        return
    known = 0.0 if np.isnan(share) else share
    name = fitter.dist.name
    one = d.schedules() == "one"
    how = (
        "Every item was serviced on the same schedule"
        if one
        else "The items were serviced much alike"
    )
    look = (
        ""
        if one
        else ", and see rate_score_test(), which assumes no distribution"
    )
    warnings.warn(
        f"{how}, so only about {100 * known:.0f}% of what the fit knows of "
        "the rate of ageing comes from the servicing (rate_share): the rest "
        f"comes from taking the life to be {name}. A life of another shape "
        "could give the same data with no effect of servicing at all. In a "
        "trial of 150 items on one schedule, with a service or two in a life "
        "and no effect, a Weibull fitted to lives that weren't Weibull found "
        f"a significant one in {_FALSE_EFFECTS} of the samples. To tell the "
        "two apart, vary the interval between items (another site's, a trial "
        "of a longer one, services that came late). Until then, compare the "
        f"answer with another distribution's{look}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _say_maximum(answer: _Answer, model: ServiceAgeingModel) -> None:
    """The warning of what the fit's answer is not."""
    shape = model.rate_shape
    if answer.maximum == "no finite maximum":
        assert answer.found is not None
        u = answer.found.v[len(answer.theta) :]
        _warn_ran_off(answer.found.ran, u, shape)
    elif answer.maximum == "unverified":
        warn_unverified(
            "The fit of a life that ages with the time since a service"
        )
    elif answer.short_of_limit:
        warn_local_maximum(
            "the likelihood is higher still as theta goes to 0, a rate with "
            "which an item hardly ages at all just after a service, beside "
            "what it does later",
            "The answer is the best peak short of that",
            "check the service times, hold p at another value, or use "
            "rate='exponential'",
        )
    elif answer.beyond is not None and not model._no_highest_point:
        low, high = P_RANGE
        what = (
            f"p below {low:g} (one that hardly depends on the time)"
            if answer.beyond.v[-1] < 0
            else f"p above {high:g} (one that jumps, at theta)"
        )
        gain = answer.beyond.value + model._neg_ll
        warn_local_maximum(
            f"a power rate of ageing with {what} fits better, by "
            f"{gain:.3g} in log-likelihood",
            f"The answer is the best peak with p from {low:g} to {high:g}",
            "the data say little of the rate's shape, so hold p with "
            "fixed={'p': 1}, or use rate='exponential'",
        )


def _warn_ran_off(name: str | None, u: npt.NDArray, shape: str) -> None:
    if name == "b":
        way = "infinity" if u[0] > 0 else "minus infinity"
        why = (
            "only the longest time without a service matters to the life"
            if u[0] > 0
            else "only the number of services matters to the life"
        )
        advice = "check the service times, or use rate='power'"
    elif name == "theta":
        way = "0"
        why = (
            "just after a service an item hardly ages at all, beside what "
            "it does later"
        )
        advice = "check the service times, or use rate='exponential'"
    else:
        way = "0" if u[-1] < 0 else "infinity"
        why = "the data don't show the shape of the rate"
        advice = "hold it with fixed={'p': 1}, or use rate='exponential'"
    warn_no_maximum(
        f"{name}, in the rate of ageing since a service, runs off towards "
        f"{way}: {why}",
        f"The reported {name}, its standard error and its bounds are "
        "meaningless",
        advice,
    )


# -- the fitter --
@refuses_fit_bayes(
    "A life that ages with the time since a service",
    NO_TARGET,
    "Use fit and its bounds.",
)
class ServiceAgeingFitter:
    """A fitter of a life that ages faster the longer since its last
    service; build one with :func:`ServiceAgeing`, or use a prebuilt one
    (``WeibullServiceAgeing``, ...).

    Examples
    --------
    >>> from surpyval import ServiceAgeing, Weibull
    >>> ServiceAgeing(Weibull)
    WeibullServiceAgeing: a Weibull life, its ageing rate reset by services
    """

    def __init__(self, dist: Any) -> None:
        _check_distribution(dist)
        self.dist = dist
        self.name = canonical_name(dist) + "ServiceAgeing"

    def __repr__(self) -> str:
        return (
            f"{self.name}: a {self.dist.name} life, its ageing rate reset "
            "by services"
        )

    def __reduce__(self) -> Any:
        return (ServiceAgeing, (self.dist,))

    def names(self, rate: str = "exponential") -> list[str]:
        """The names of a fitted model's ``params`` with this ``rate``: the
        distribution's, then the rate's.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> WeibullServiceAgeing.names("power")
        ['alpha', 'beta', 'theta', 'p']
        """
        check_option("rate", rate, tuple(SHAPES))
        return [*self.dist.parameter_names, *SHAPES[rate]]

    @property
    def parameter_names(self) -> list[str]:
        """The names of a fitted model's ``params`` with the default
        rate; :meth:`names` gives them for either."""
        return self.names()

    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike,
        services: Any = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        rate: str = "exponential",
        fixed: dict[str, float] | None = None,
        init: npt.ArrayLike | None = None,
    ) -> ServiceAgeingModel:
        r"""
        Fit the life and the rate of ageing since a service together, by
        maximum likelihood (the module's introduction gives the
        likelihood).

        Parameters
        ----------
        x : array_like
            Each item's age at its failure, or when last seen running; for
            an interval row (``c = 2``) its ``[lower, upper]`` (an ``N x
            2`` array, equal columns elsewhere).
        services : list of array_like
            Each item's service times, as ages of the item: one list per
            item, ``[]`` for one never serviced. Give every service since
            the item was new, those before ``tl`` too. A service at ``x``
            itself is taken as after it.
        c : array_like, optional
            Censoring: 0 failed (the default), 1 still running, -1 failed
            before it was seen, 2 failed between two inspections. By
            default 2 where ``x``'s interval has width, else 0.
        n : array_like, optional
            The count of items in each row.
        tl : array_like or float, optional
            Late entry: the age at which each item came under observation.
            An item found failed (``c = -1``) failed between then and ``x``.
        rate : {"exponential", "power"}, optional
            The shape of the rate of ageing in the time ``s`` since a
            service: ``exp(b s)`` (the default) or ``1 + (s / theta)^p``.
            ``aic()`` compares them.
        fixed : dict, optional
            Parameters of the rate to hold: ``{"p": 1}`` for a power rate
            that rises in a straight line.
        init : array_like, optional
            A start for the search: the distribution's parameters, then
            the rate's. The default starts are searched as well, and the
            best answer kept.

        Returns
        -------
        ServiceAgeingModel

        Examples
        --------
        Forty vases of cut flowers. The water is changed every 1, 2, 3 or 5
        days, and the flowers last until they wilt:

        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 10)
        >>> days = true.random(40, every, random_state=1)
        >>> changes = [np.arange(e, d, e) for e, d in zip(every, days)]
        >>> model = WeibullServiceAgeing.fit(days, changes, unit="days")
        >>> model.params.round(2)
        array([20.79,  4.05,  0.32])

        A change every day or every five:

        >>> model.qf_at_interval(0.5, [1, 5]).round(1)
        array([16.1,  8.6])
        """
        check_option("rate", rate, tuple(SHAPES))
        held = _check_fixed(fixed, rate, self.dist)
        d = ServiceData(x, services, c, n, tl)
        return _fit(self, d, rate, held, init)

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        services_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: Any = None,
        *,
        xl_col: str | None = None,
        xr_col: str | None = None,
        rate: str = "exponential",
        fixed: dict[str, float] | None = None,
        init: npt.ArrayLike | None = None,
    ) -> ServiceAgeingModel:
        """
        :meth:`fit` from a DataFrame with one row per item:
        ``services_col`` is a column whose entries are lists of service
        times. The other columns are as for any univariate fit (``x_col``,
        or ``xl_col`` and ``xr_col`` for intervals; ``c_col``, ``n_col``,
        ``tl_col``, which also takes one number for every row). For a log
        with a row per service, :meth:`fit_timeline_from_df`.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 10)
        >>> days = true.random(40, every, random_state=1)
        >>> df = pd.DataFrame({"days": days})
        >>> df["changed"] = [
        ...     np.arange(e, d, e) for e, d in zip(every, days)]
        >>> model = WeibullServiceAgeing.fit_from_df(df, "days", "changed")
        >>> model.parameter_names
        ['alpha', 'beta', 'b']
        """
        df = _frame(
            df, x_col, services_col, c_col, n_col, xl_col, xr_col, tl_col
        )
        if services_col is None:
            raise ValueError(
                "services_col, the column of each item's list of service "
                "times, is needed (or fit_timeline_from_df, for a log with "
                "a row per service)."
            )
        if x_col is not None and (xl_col is not None or xr_col is not None):
            raise ValueError(
                "Give x as one column (x_col) or as two (xl_col and "
                "xr_col), not both."
            )
        if x_col is None and (xl_col is None or xr_col is None):
            raise ValueError(
                "x_col, the column of each item's age at its end, is needed "
                "(or xl_col and xr_col, for intervals)."
            )
        x: Any = (
            df[x_col].to_numpy()
            if x_col is not None
            else df[[xl_col, xr_col]].to_numpy()
        )
        return self.fit(
            x,
            list(df[services_col]),
            c=None if c_col is None else df[c_col].to_numpy(),
            n=None if n_col is None else df[n_col].to_numpy(),
            tl=df[tl_col].to_numpy() if isinstance(tl_col, str) else tl_col,
            rate=rate,
            fixed=fixed,
            init=init,
        )

    @takes_unit
    def fit_timeline(
        self,
        i: npt.ArrayLike,
        x: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        rate: str = "exponential",
        fixed: dict[str, float] | None = None,
        init: npt.ArrayLike | None = None,
    ) -> ServiceAgeingModel:
        """
        :meth:`fit` from a log with one row per service. An item's rows,
        in time order, are its services, and its **last** row is its end:
        its failure, or when it was last seen running.

        Parameters
        ----------
        i : array_like
            The item each row is of.
        x : array_like
            The item's age at the row.
        c : array_like, optional
            On an item's last row, its censoring: 0 failed (the default),
            1 still running, -1 failed before it was seen. On a row before
            the last it is 1 (the item was running when it was serviced)
            or missing.
        n, tl : array_like, optional
            The count of items and the age at entry, read from each item's
            last row.
        rate, fixed, init
            As for :meth:`fit`.

        An item that failed and was replaced is two items: give the new one
        a label of its own, and its ages from its own start.

        Examples
        --------
        Six vases of flowers (too few to learn the rate from, so it is
        held):

        >>> from surpyval import WeibullServiceAgeing
        >>> item = [1, 1, 1, 2, 3, 3, 4, 4, 4, 4, 5, 5, 6]
        >>> age = [3, 6, 14, 9, 5, 11, 2, 7, 12, 17, 6, 10, 8]
        >>> still = [1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0]
        >>> model = WeibullServiceAgeing.fit_timeline(
        ...     item, age, still, fixed={"b": 0.3})
        >>> [t.tolist() for t in model.data["services"]]
        [[3.0, 6.0], [], [5.0], [2.0, 7.0, 12.0], [6.0], []]
        """
        ends, services, cn = _from_timeline(i, x, c, n, tl)
        return self.fit(ends, services, *cn, rate=rate, fixed=fixed, init=init)

    @takes_unit
    def fit_timeline_from_df(
        self,
        df: Any,
        i_col: str,
        x_col: str,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        rate: str = "exponential",
        fixed: dict[str, float] | None = None,
        init: npt.ArrayLike | None = None,
    ) -> ServiceAgeingModel:
        """
        :meth:`fit_timeline` from a DataFrame with one row per service and
        each item's end last: ``i_col``, ``x_col``, ``c_col``, ``n_col``
        and ``tl_col`` name the columns passed as ``i``, ``x``, ``c``,
        ``n`` and ``tl``.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import WeibullServiceAgeing
        >>> log = pd.DataFrame({
        ...     "vase": [1, 1, 1, 2, 3, 3, 4, 4, 4, 4, 5, 5, 6],
        ...     "day": [3, 6, 14, 9, 5, 11, 2, 7, 12, 17, 6, 10, 8],
        ...     "fresh": [1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0],
        ... })
        >>> model = WeibullServiceAgeing.fit_timeline_from_df(
        ...     log, "vase", "day", "fresh", fixed={"b": 0.3})
        >>> int(model.data["c"].sum())
        1
        """
        df = _frame(df, i_col, x_col, c_col, n_col, tl_col)
        return self.fit_timeline(
            df[i_col].to_numpy(),
            df[x_col].to_numpy(),
            c=None if c_col is None else df[c_col].to_numpy(),
            n=None if n_col is None else df[n_col].to_numpy(),
            tl=None if tl_col is None else df[tl_col].to_numpy(),
            rate=rate,
            fixed=fixed,
            init=init,
        )

    @takes_unit
    def from_params(
        self, params: npt.ArrayLike, rate: str = "exponential"
    ) -> ServiceAgeingModel:
        """
        A model with given parameters: the distribution's, then the rate's
        (``b``, or ``theta`` and ``p``; ``theta = inf`` is no effect). It
        predicts but has no bounds.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params(
        ...     [3000, 2.5, 130, 2], rate="power")
        >>> float(model.ageing_rate(130))  # twice as fast
        2.0
        """
        check_option("rate", rate, tuple(SHAPES))
        names = self.names(rate)
        params = _to_floats(params, names)
        k = len(self.dist.parameter_names)
        own = params[k:]
        if rate == "exponential":
            if not np.isfinite(own[0]):
                raise ValueError(f"b must be a finite number; got {own[0]}.")
        elif not own[0] > 0 or not (
            np.isfinite(own[1]) and own[1] > 0 or np.isinf(own[0])
        ):
            raise ValueError(
                "theta must be above 0 (inf for no effect), and p a finite "
                f"number above 0; got theta = {own[0]}, p = {own[1]}."
            )
        self.dist.from_params(list(params[:k]))  # checks its own
        model = ServiceAgeingModel()
        model.dist = self.dist
        model.rate_shape = rate
        model.fixed = {}
        model.params = params
        model.maximum = "not applicable"
        model._ref = _own_ref(rate, own)
        return model


def _own_ref(rate: str, own: npt.NDArray) -> float:
    """A reference time for a model with no data, from its rate."""
    if rate == "power" and np.isfinite(own[0]):
        return float(own[0])
    if rate == "exponential" and own[0] != 0:
        return float(1.0 / abs(own[0]))
    return 1.0


def _to_floats(params: Any, names: list[str]) -> npt.NDArray:
    try:
        out = np.asarray(params, dtype=float).ravel()
    except (TypeError, ValueError):
        out = np.empty(0)
    if out.size != len(names):
        raise ValueError(
            f"params holds {len(names)} values, {names}; got {params!r}."
        )
    return out


def _frame(df: Any, *names: Any) -> Any:
    """``df`` as pandas, with every column named in it."""
    from surpyval.utils.dataframe import as_pandas as _as_pandas

    df = _as_pandas(df)
    for name in names:
        if isinstance(name, str) and name not in df.columns:
            raise ValueError(
                f"Column {name!r} is not in the DataFrame, whose columns are "
                f"{list(df.columns)}."
            )
    return df


def _from_timeline(i: Any, x: Any, c: Any, n: Any, tl: Any) -> tuple:
    """A log of services as ``fit`` takes it: the ends, the service times
    and ``(c, n, tl)`` of each item."""
    items = np.asarray(i)
    if items.dtype.kind == "O":
        labels = {v: k for k, v in enumerate(dict.fromkeys(items.tolist()))}
        items = np.array([labels[v] for v in items.tolist()])
        named = list(labels)
    else:
        uniq, items = np.unique(items, return_inverse=True)
        named = uniq.tolist()
    ages = np.asarray(x, dtype=float)
    if ages.ndim != 1 or items.shape != ages.shape or ages.size == 0:
        raise ValueError(
            "i and x have one value per row of the log; got shapes "
            f"{np.shape(i)} and {np.shape(x)}."
        )
    if not np.isfinite(ages).all():
        raise ValueError(
            f"x has {int(np.sum(~np.isfinite(ages)))} missing or infinite "
            "value(s): every row of the log needs the item's age."
        )

    def per_row(values: Any, name: str) -> Any:
        if values is None:
            return None
        out = np.asarray(values, dtype=float)
        if out.ndim == 0:
            out = np.full(ages.shape, float(out))
        if out.shape != ages.shape:
            raise ValueError(
                f"{name} has one value per row of the log, {ages.size}; got "
                f"shape {out.shape}."
            )
        return out

    columns = [per_row(v, k) for v, k in ((c, "c"), (n, "n"), (tl, "tl"))]
    order = np.lexsort((np.arange(ages.size), ages, items))
    splits = np.flatnonzero(np.diff(items[order])) + 1
    groups = np.split(order, splits)
    last = np.array([g[-1] for g in groups])
    if columns[0] is not None:
        status = columns[0]
        for g in groups:
            early = status[g[:-1]]
            tied = ages[g[:-1]] == ages[g[-1]]
            if np.any(tied & (early != status[g[-1]]) & ~np.isnan(early)):
                raise ValueError(
                    f"Item {named[items[g[0]]]!r} has two rows at its last "
                    f"age, {ages[g[-1]]:g}, with different c: leave out the "
                    "service that came at its end."
                )
            if np.any((early != 1) & ~np.isnan(early) & ~tied):
                raise ValueError(
                    f"Item {named[items[g[0]]]!r} has c = "
                    f"{early[(early != 1) & ~tied][0]:g} on a row before its "
                    "last: a service's row has c = 1 (the item was running) "
                    "or none. An item that failed and was replaced is two "
                    "items: give the new one its own label, and ages from "
                    "its own start."
                )
    services = [ages[g[:-1]][ages[g[:-1]] < ages[g[-1]]] for g in groups]
    return (
        ages[last],
        services,
        tuple(None if v is None else v[last] for v in columns),
    )


# -- predictions --
def _shaped(values: Any, shape: tuple, two_sided: bool = False) -> Any:
    out = np.asarray(values, dtype=float)
    out = out.reshape(shape + ((2,) if two_sided else ()))
    return out[()] if out.ndim == 0 else out


def _intervals(interval: Any) -> npt.NDArray:
    try:
        out = np.asarray(interval, dtype=float)
    except (TypeError, ValueError):
        out = np.array(np.nan)
    if not (out > 0).all():
        raise ValueError(
            "interval, the time between services, must be above 0 (inf for "
            f"an item never serviced); got {interval!r}."
        )
    return out


def _one_interval(interval: Any) -> float:
    out = _intervals(interval)
    if out.size != 1:
        raise ValueError(
            "This takes one interval between services; got "
            f"{out.size}. Call it once per interval."
        )
    return float(out.ravel()[0])


class ServicedLife:
    """
    The life of an item under a plan of services: a fitted
    service-ageing model (:func:`ServiceAgeing`) with the plan bound, as a
    plain life model in time. ``model.at_interval(interval)`` gives one for
    a service every ``interval``, ``model.with_services(times)`` one for
    services at given ages.

    Its functions take ages (or probabilities) and answer in time:
    ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf``, ``mean``, ``rmst`` and
    ``random``, with the bounds ``cb`` and ``quantile_cb``, which carry the
    uncertainty of the rate and of the life together.

    It is a view: it holds the model and the plan, and has no ``to_dict``
    of its own. Save the model and the plan.

    Attributes
    ----------
    model : ServiceAgeingModel
        The fitted model.
    interval : float or None
        The time between services, ``None`` for services at given ages.
    services : numpy array or None
        The ages at which it is serviced, ``None`` for a regular interval.

    Examples
    --------
    >>> from surpyval import WeibullServiceAgeing
    >>> model = WeibullServiceAgeing.from_params(
    ...     [3000, 2.5, 130, 2], rate="power")
    >>> life = model.at_interval(100)
    >>> life
    ServicedLife(WeibullServiceAgeing, every 100)
    >>> round(life.mean())
    2227
    >>> float(life.qf(0.1).round())
    1022.0
    """

    def __init__(
        self,
        model: ServiceAgeingModel,
        interval: float | None = None,
        services: npt.NDArray | None = None,
    ) -> None:
        self.model = model
        self.interval = interval
        self.services = services
        self._plan = Schedule(interval, services)

    @property
    def unit(self) -> str | None:
        """The model's unit label, as typed, or ``None``."""
        return getattr(self.model, "unit", None)

    def effective_age(self, x: npt.ArrayLike) -> Any:
        """The effective age at ages ``x``: the age at which an item
        serviced without a pause would be as worn.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.with_services([2, 7]).effective_age([2, 7, 8]).round(2)
        array([ 2.74, 14.35, 15.52])
        """
        t = np.asarray(x, dtype=float)
        return _shaped(self.model._v(t.ravel(), self._plan), t.shape)

    def sf(self, x: npt.ArrayLike) -> Any:
        """The survival at ages ``x``."""
        return self.model._planned("sf", x, self._plan)

    def ff(self, x: npt.ArrayLike) -> Any:
        """The failure probability at ages ``x``."""
        return self.model._planned("ff", x, self._plan)

    def df(self, x: npt.ArrayLike) -> Any:
        """The density at ages ``x``, per unit of time."""
        return self.model._planned("df", x, self._plan)

    def hf(self, x: npt.ArrayLike) -> Any:
        """The hazard at ages ``x``, per unit of time: at a service, the
        one just before it."""
        return self.model._planned("hf", x, self._plan)

    def Hf(self, x: npt.ArrayLike) -> Any:
        """The cumulative hazard at ages ``x``."""
        return self.model._planned("Hf", x, self._plan)

    def qf(self, p: npt.ArrayLike) -> Any:
        """The age by which a fraction ``p`` have failed."""
        return self.model._planned("qf", p, self._plan)

    def random(self, size: int, random_state: Any = None) -> npt.NDArray:
        """
        Draw ``size`` lives under the plan: ``qf(u)`` for uniform ``u``,
        drawn as ``Parametric.random`` draws them. ``random_state`` is
        ``None`` (numpy's global generator), an int or a ``Generator``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.at_interval(5).random(3, random_state=7).round(1)
        array([ 9.2, 11.1,  9.7])
        """
        return self.model._draw(size, self._plan, random_state)

    def mean(self, tau: float | None = None) -> float:
        """
        The mean life; with ``tau``, the mean up to the age ``tau`` (the
        area under :meth:`sf` to ``tau``).

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> round(model.at_interval(5).mean(), 2)
        8.41
        >>> round(model.at_interval(5).mean(tau=6), 2)
        5.81
        """
        if tau is not None:
            tau = _bounds.check_tau(tau)
        self.model._warn_beyond(self._plan, tau)
        return self.model._mean(self._plan, tau)

    @wald_needs_a_maximum
    def rmst(self, tau: float, alpha_ci: float = 0.05) -> dict:
        """
        The mean life up to the age ``tau`` with its Wald interval, by the
        delta method over every parameter on the logit of its fraction of
        ``tau``, as ``Parametric.rmst``: ``{"rmst", "se", "lower",
        "upper", "tau"}``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> res = model.at_interval(3).rmst(10)
        >>> res["lower"] < res["rmst"] < res["upper"]
        True
        """
        check_alpha_ci(alpha_ci)
        tau = _bounds.check_tau(tau)
        self.model._warn_beyond(self._plan, tau)
        return _bounds.rmst(self.model, self._plan, tau, alpha_ci)

    @wald_needs_a_maximum
    def cb(self, x: npt.ArrayLike, **kwargs: Any) -> Any:
        """
        Confidence bounds on ``sf``, ``ff`` or ``Hf`` at ages ``x``, with
        the options of ``model.cb_at_interval`` (``on``, ``alpha_ci``,
        ``bound``, ``method``, ``n_boot``, ``random_state``).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> lower, upper = model.at_interval(3).cb(10)
        >>> bool(lower < model.at_interval(3).sf(10) < upper)
        True
        """
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        return self.model._cb(x, self._plan, "cb", **kwargs)

    @wald_needs_a_maximum
    def quantile_cb(self, p: npt.ArrayLike, **kwargs: Any) -> Any:
        """Confidence bounds on the life ``qf(p)``, with the options of
        ``model.quantile_cb_at_interval``."""
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        return self.model._quantile_cb(p, self._plan, **kwargs)

    @wald_needs_a_maximum
    def mean_cb(self, **kwargs: Any) -> Any:
        """Confidence bounds on the mean life :meth:`mean`, with the
        options of ``model.mean_cb_at_interval``; :meth:`rmst` gives those
        of the mean up to an age."""
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        return self.model._mean_cb([self._plan], (), **kwargs)

    def __repr__(self) -> str:
        if self.services is not None:
            plan = f"{self.services.size} services"
        elif self.interval is None or np.isinf(self.interval):
            plan = "never serviced"
        else:
            plan = f"every {self.interval:g}"
        return f"ServicedLife({self.model._name}, {plan})"


@names_its_missing_bounds
class ServiceAgeingModel(InformationCriteriaMixin, SerialisableMixin):
    r"""
    A fitted life that ages faster the longer since its last service
    (:func:`ServiceAgeing`).

    ``params`` are the distribution's parameters, then the rate's: ``b``
    of :math:`e^{b s}`, or ``theta`` and ``p`` of :math:`1 + (s /
    \theta)^p`, ``s`` the time since a service. :meth:`ageing_rate` is that
    rate, how many times as fast an item ages as just after a service.

    ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf``, ``mean`` and ``cb`` are
    of the effective age: the life of an item serviced without a pause, the
    longest there is where the rate rises. For a planned interval between
    services use the ``*_at_interval`` methods, or :meth:`at_interval` for
    a life model of its own, and :meth:`with_services` for services at
    given ages. :meth:`interval_effect` compares two intervals.

    Attributes
    ----------
    params : numpy array
        The parameters, in the order of ``parameter_names``.
    rate_shape : str
        ``"exponential"`` or ``"power"``.
    rate_share : float or None
        How much of what the fit knows of the rate would be left if the
        life could have any smooth shape, from 0 to 1: the part that comes
        from how the items were serviced and not from the family assumed.
        A fit below 0.8 warns.
        ``None`` for a model that wasn't fitted.
    longest_gap : float or None
        The longest time since a service in the data. The rate beyond it is
        the shape's extrapolation, and a prediction that uses it warns.
    fixed : dict
        The parameters of the rate held in the fit.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullServiceAgeing
    >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
    >>> every = np.repeat([1, 2, 3, 5], 25)
    >>> days = true.random(100, every, random_state=1)
    >>> model = WeibullServiceAgeing.fit(
    ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
    >>> model.parameter_names
    ['alpha', 'beta', 'b']
    >>> bool(model.param_cb("b")[0] > 0)
    True
    """

    _repr_title = "Service Ageing SurPyval Model"

    dist: Any
    params: np.ndarray
    rate_shape: str
    fixed: dict
    maximum: str
    #: The most the log-likelihood can be below its highest value, where
    #: that is proven (``maximum`` is then ``"verified"``)
    maximum_gap: float | None = None
    rate_share: float | None = None
    longest_gap: float | None = None
    data: Any = None
    _ref: float = 1.0
    _no_highest_point: bool = False
    _covariance: Any = None
    _neg_ll: Any = None
    _null_neg_ll: Any = None
    _ic_n: Any = None
    _data: Any = None

    # -- what it is ----------
    @property
    def _name(self) -> str:
        return canonical_name(self.dist) + "ServiceAgeing"

    @property
    def parameter_names(self) -> list[str]:
        """The distribution's parameter names, then the rate's."""
        return [*self.dist.parameter_names, *SHAPES[self.rate_shape]]

    @property
    def covariance_names(self) -> list[str]:
        """The names of :meth:`covariance`'s rows: ``parameter_names``."""
        return self.parameter_names

    @property
    def dist_params(self) -> np.ndarray:
        """The distribution's parameters, on the effective age."""
        return np.asarray(self.params[: self._k_dist], dtype=float)

    @property
    def rate_params(self) -> np.ndarray:
        """The rate's parameters."""
        return np.asarray(self.params[self._k_dist :], dtype=float)

    @property
    def _k_dist(self) -> int:
        return len(self.dist.parameter_names)

    @property
    def _core(self) -> tuple:
        core = to_core(self.rate_shape, list(self.rate_params), self._ref)
        return tuple(float(q) for q in core)

    @property
    def _base(self) -> Any:
        """The distribution on the effective age, as a univariate model."""
        cached = self.__dict__.get("_base_model")
        if cached is None or not np.array_equal(
            cached.params, self.dist_params
        ):
            cached = self.dist.from_params(list(self.dist_params))
            self.__dict__["_base_model"] = cached
        return cached

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        # Kept searches and refits hold closures over the model.
        for name in ("_base_model", "_lr_search", "_refit_bounds"):
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def _held(self) -> list[int]:
        """The positions in ``params`` of the parameters held in the
        fit."""
        return [
            j for j, q in enumerate(self.parameter_names) if q in self.fixed
        ]

    def _parameter_bounds(self) -> list[tuple]:
        """The support of each of ``params``."""
        own = [SUPPORT[q] for q in SHAPES[self.rate_shape]]
        return [*self.dist.bounds, *own]

    def _ic_k(self) -> float:
        # The number of parameters estimated.
        return float(len(self.params) - len(self.fixed))

    # -- the rate of ageing ----------
    def ageing_rate(self, s: npt.ArrayLike) -> Any:
        r"""
        How many times as fast as just after a service an item ages, a time
        ``s`` after it: :math:`r(s)`.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.ageing_rate([0, 1, 5]).round(2)
        array([1.  , 1.35, 4.48])
        """
        at = np.asarray(s, dtype=float)
        if (at < 0).any():
            raise ValueError("s, the time since a service, is 0 or more.")
        with np.errstate(over="ignore"):
            return _shaped(np.exp(self._log_rate(at.ravel())), at.shape)

    def _log_rate(self, s: npt.NDArray) -> npt.NDArray:
        return np.asarray(
            log_rate(self.rate_shape, s, self._core, self._ref), dtype=float
        )

    @wald_needs_a_maximum
    def ageing_rate_cb(
        self,
        s: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`ageing_rate` at the times ``s`` since a
        service, on its log. ``method`` is ``"wald"`` (the default, by the
        delta method), ``"lr"`` (the likelihood ratio), ``"bootstrap"`` or
        ``"bca"`` (the items resampled ``n_boot`` times).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> lower, upper = model.ageing_rate_cb(3)
        >>> bool(1 < lower < model.ageing_rate(3) < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        method = self._checked("ageing_rate_cb", method, bound)
        at = np.asarray(s, dtype=float)
        if (at < 0).any():
            raise ValueError("s, the time since a service, is 0 or more.")
        warn_past_tested(alpha_ci, method)
        out = _bounds.on_log(
            self,
            _bounds.LogRate(at.ravel()),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )
        return _shaped(out, at.shape, bound == "two-sided")

    # -- of the effective age ----------
    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> Any:
        """
        The survival function at effective ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> float(model.sf(20).round(4))
        0.3679
        """
        return self._base.sf(x)

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> Any:
        """
        The failure probability at effective ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> float(model.ff(20).round(4))
        0.6321
        """
        return self._base.ff(x)

    @keeps_query_shape
    def df(self, x: npt.ArrayLike) -> Any:
        """
        The density at effective ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> float(model.df(20).round(4))
        0.0736
        """
        return self._base.df(x)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike) -> Any:
        """
        The hazard rate at effective ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> float(model.hf(20).round(4))
        0.2
        """
        return self._base.hf(x)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike) -> Any:
        """
        The cumulative hazard at effective ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> float(model.Hf(20))
        1.0
        """
        return self._base.Hf(x)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> Any:
        """
        The effective age by which a fraction ``p`` have failed.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> float(model.qf(0.5).round(1))
        18.2
        """
        return self._base.qf(p)

    def mean(self) -> float:
        """
        The mean effective age at failure: the mean life of an item
        serviced without a pause.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> round(model.mean(), 1)
        18.1
        """
        return float(self._base.mean())

    # -- under a plan of services ----------
    def _v(
        self, t: npt.NDArray, plan: Schedule, core: tuple | None = None
    ) -> npt.NDArray:
        """The effective age at the ages ``t`` under ``plan``."""
        inside = np.isfinite(t) & (t > 0)
        # (what a plan with no end comes to: 1e300 stands for infinity)
        at = np.where(inside, t, np.where(t == np.inf, 1e300, 0.0))
        with np.errstate(all="ignore"):
            v = np.asarray(
                plan.effective(
                    self.rate_shape,
                    at,
                    self._core if core is None else core,
                    self._ref,
                ),
                dtype=float,
            )
        v = np.where((t == np.inf) & (v > 1e299), np.inf, v)
        return np.where(np.isnan(t), np.nan, np.where(t <= 0, t, v))

    def _query(
        self, x: Any, interval: Any
    ) -> tuple[npt.NDArray, Schedule, tuple]:
        """Ages (or probabilities) and intervals, broadcast together."""
        t, tau = np.broadcast_arrays(
            np.asarray(x, dtype=float), _intervals(interval)
        )
        return t.ravel(), Schedule(tau.ravel()), t.shape

    def _planned(
        self, name: str, x: Any, plan: Schedule, shape: tuple | None = None
    ) -> Any:
        """One of the life's functions of ``x`` under ``plan``."""
        t = np.asarray(x, dtype=float)
        shape = t.shape if shape is None else shape
        t = t.ravel()
        base = self._base
        if name == "qf":
            v = np.asarray(base.qf(t), dtype=float)
            out = plan.age_at(self.rate_shape, v, self._core, self._ref)
            self._warn_beyond(plan, out)
            return _shaped(out, shape)
        self._warn_beyond(plan, t)
        v = self._v(t, plan)
        out = np.asarray(getattr(base, name)(v), dtype=float)
        if name in ("df", "hf"):
            _, since = plan.since(np.where(np.isfinite(t) & (t > 0), t, 0.0))
            with np.errstate(all="ignore"):
                rate = np.exp(self._log_rate(since))
                out = np.where(out == 0, 0.0, out * rate)
        return _shaped(out, shape)

    def _mean(
        self,
        plan: Schedule,
        tau: float | None = None,
        base: Any = None,
        core: tuple | None = None,
    ) -> float:
        return mean_life(
            self._base if base is None else base,
            self.rate_shape,
            self._core if core is None else core,
            self._ref,
            plan,
            tau,
        )

    def _draw(
        self, size: int, plan: Schedule, random_state: Any
    ) -> npt.NDArray:
        from surpyval.univariate.parametric.parametric import uniform_draws

        u = np.asarray(uniform_draws(int(size), random_state), dtype=float)
        v = np.asarray(self.dist.qf(u, *self.dist_params), dtype=float)
        return plan.age_at(self.rate_shape, v, self._core, self._ref)

    def _warn_beyond(self, plan: Schedule, upto: Any = None) -> None:
        """Warn where a prediction takes an item further from a service
        than any item of the data was. ``upto`` is the ages asked for; for
        a mean, all but the last 1% of lives."""
        if self.longest_gap is None:
            return
        if upto is None:
            v = np.atleast_1d(np.asarray(self._base.qf(0.99), dtype=float))
            upto = plan.age_at(self.rate_shape, v, self._core, self._ref)
        t = np.atleast_1d(np.asarray(upto, dtype=float))
        t = t[np.isfinite(t) & (t > 0)] if t.size > 1 else t
        if t.size == 0 or not np.isfinite(t).all() or t[0] <= 0:
            return
        if plan.interval is not None and np.size(plan.interval) > 1:
            return self._warn_beyond_each(plan, np.asarray(upto, dtype=float))
        self._say_beyond(plan.longest(t))

    def _warn_beyond_each(self, plan: Schedule, t: npt.NDArray) -> None:
        ok = np.isfinite(t) & (t > 0)
        if ok.any():
            at = np.where(ok, t, 0.0)
            self._say_beyond(plan.longest(at))

    def _say_beyond(self, longest: float) -> None:
        assert self.longest_gap is not None
        if longest <= self.longest_gap * (1.0 + 1e-9):
            return
        warnings.warn(
            f"This takes an item to {longest:.4g} after a service, and the "
            f"longest time since one in the data is {self.longest_gap:.4g}: "
            "the rate of ageing beyond that is the "
            f"{self.rate_shape} shape's extrapolation, which the data can't "
            "check. Compare it with the other shape's (rate=), or keep to "
            f"intervals up to {self.longest_gap:.4g}.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def at_interval(self, interval: float) -> ServicedLife:
        """
        The life of an item serviced every ``interval`` (``inf``: never),
        as a plain life model: an object with ``sf``, ``ff``, ``df``,
        ``hf``, ``Hf``, ``qf``, ``mean``, ``rmst``, ``random``, ``cb`` and
        ``quantile_cb`` of ages in time.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> [round(model.at_interval(e).mean(), 1) for e in (1, 3, 5)]
        [15.6, 11.4, 8.4]
        """
        return ServicedLife(self, interval=_one_interval(interval))

    def with_services(self, services: npt.ArrayLike) -> ServicedLife:
        """
        The life of an item serviced at the ages ``services`` and not after
        the last, as :meth:`at_interval` gives it for a regular interval.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.with_services([2, 4, 6]).sf([5, 10]).round(3)
        array([0.988, 0.667])
        """
        from surpyval.univariate._service_data import service_times

        return ServicedLife(self, services=service_times([services], 1)[0])

    def sf_at_interval(self, x: npt.ArrayLike, interval: npt.ArrayLike) -> Any:
        """
        The survival at age ``x`` of an item serviced every ``interval``
        (``inf``: never). ``x`` and ``interval`` broadcast together, here
        and in the other ``*_at_interval`` methods.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.sf_at_interval(10, [1, 5]).round(3)
        array([0.891, 0.163])
        """
        t, plan, shape = self._query(x, interval)
        return self._planned("sf", t, plan, shape)

    def ff_at_interval(self, x: npt.ArrayLike, interval: npt.ArrayLike) -> Any:
        """
        The failure probability at age ``x`` of an item serviced every
        ``interval``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.ff_at_interval(10, [1, 5]).round(3)
        array([0.109, 0.837])
        """
        t, plan, shape = self._query(x, interval)
        return self._planned("ff", t, plan, shape)

    def hf_at_interval(self, x: npt.ArrayLike, interval: npt.ArrayLike) -> Any:
        """
        The hazard per unit of time at age ``x`` of an item serviced every
        ``interval``: at a service, the one just before it.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.hf_at_interval([4.9, 5.1], 5).round(3)
        array([0.151, 0.041])
        """
        t, plan, shape = self._query(x, interval)
        return self._planned("hf", t, plan, shape)

    def qf_at_interval(self, p: npt.ArrayLike, interval: npt.ArrayLike) -> Any:
        """
        The age by which a fraction ``p`` of items serviced every
        ``interval`` have failed.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.qf_at_interval(0.1, [1, 5]).round(1)
        array([9.8, 5. ])
        """
        t, plan, shape = self._query(p, interval)
        return self._planned("qf", t, plan, shape)

    def mean_at_interval(self, interval: npt.ArrayLike) -> Any:
        """
        The mean life of items serviced every ``interval``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.mean_at_interval([1, 5]).round(1)
        array([15.6,  8.4])
        """
        tau = _intervals(interval)
        out = []
        for one in tau.ravel():
            plan = Schedule(float(one))
            self._warn_beyond(plan)
            out.append(self._mean(plan))
        return _shaped(np.array(out), tau.shape)

    def interval_effect(
        self,
        interval: npt.ArrayLike,
        than: float,
        p: float | None = None,
    ) -> Any:
        """
        How many times as long items serviced every ``interval`` last as
        those serviced every ``than``: the ratio of the mean lives, or with
        ``p`` of the ages by which a fraction ``p`` have failed.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> float(model.interval_effect(1, than=5).round(2))
        1.85
        >>> float(model.interval_effect(1, than=5, p=0.1).round(2))
        1.98
        """
        tau = _intervals(interval)
        life = _bounds.LogLifeRatio(tau.ravel(), _one_interval(than), p)
        for one in np.unique(np.append(tau.ravel(), life.than)):
            self._warn_beyond(Schedule(float(one)))
        with np.errstate(all="ignore"):
            return _shaped(np.exp(life.of(self)), tau.shape)

    @wald_needs_a_maximum
    def interval_effect_cb(
        self,
        interval: npt.ArrayLike,
        than: float,
        p: float | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`interval_effect`, on its log, with the
        ``method`` of :meth:`ageing_rate_cb`. Bounds on either side of 1
        say that the data don't show which interval lasts longer. With
        ``p`` prefer ``method="lr"``, as for
        :meth:`quantile_cb_at_interval`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> lower, upper = model.interval_effect_cb(1, than=5)
        >>> bool(1 < lower < model.interval_effect(1, than=5) < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        method = self._checked("interval_effect_cb", method, bound)
        tau = _intervals(interval)
        ratio = _bounds.LogLifeRatio(tau.ravel(), _one_interval(than), p)
        warn_past_tested(alpha_ci, method)
        out = _bounds.on_log(
            self,
            ratio,
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )
        return _shaped(out, tau.shape, bound == "two-sided")

    def random(
        self,
        size: int,
        interval: npt.ArrayLike,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Draw ``size`` lives of items serviced every ``interval`` (one for
        all, or one per item). ``random_state`` is ``None`` (numpy's global
        generator), an int or a ``Generator``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.random(3, [1, 3, 5], random_state=7).round(1)
        array([17.1, 15.2,  9.7])
        """
        tau = np.broadcast_to(_intervals(interval), (int(size),))
        return self._draw(size, Schedule(tau), random_state)

    # -- uncertainty ----------
    @says_its_state
    def covariance(self) -> np.ndarray:
        """
        The covariance of ``params``: the inverse observed information at
        the maximum, with zeros for a parameter held in the fit. Raises a
        ``ValueError`` where there is none.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> model.covariance().shape
        (3, 3)
        """
        if self._covariance is not None:
            return np.asarray(self._covariance)
        if self._neg_ll is None:
            why = "it was built from given parameters (from_params)"
            do = "Fit it to data for bounds"
        elif self._at_no_effect:
            why = (
                "the best rate of ageing is constant, the edge of what "
                "theta can be, where standard errors don't hold"
            )
            do = "Use method='lr', the likelihood-ratio bounds"
        else:
            why = "the information matrix at the fit isn't positive definite"
            do = "Use method='lr', or check the fit"
        raise ValueError(f"This model has no covariance: {why}. {do}.")

    @property
    def _at_no_effect(self) -> bool:
        """Whether the power rate was fitted at no effect."""
        return self.rate_shape == "power" and np.isinf(self.rate_params[0])

    @says_its_state
    def standard_errors(self) -> np.ndarray:
        """
        The standard errors of ``params``, the square roots of the diagonal
        of :meth:`covariance`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> model.standard_errors().shape
        (3,)
        """
        return standard_errors_of(self.covariance())

    def _checked(self, name: str, method: Any, bound: str) -> str:
        """The options every bound takes, checked; the method as it is
        spelt."""
        check_option("bound", bound, BOUNDS)
        return check_bound_method(self, name, method, _METHODS)

    def _wald_that_stays(self, name: str, given: dict) -> bool:
        """Of a fit with no finite maximum, a parameter held at the fit
        (``utils.wald_maximum``)."""
        return name == "param_cb" and given["name"] in self.fixed

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        The confidence bound on a parameter, by name.

        ``method="wald"`` (the default) is from the standard error, on the
        log of a positive parameter. ``method="lr"`` is the
        profile-likelihood bound: that of ``theta`` ends at ``inf`` where
        the data don't rule out a constant rate of ageing.
        ``method="bootstrap"`` and ``"bca"`` are the percentile and BCa
        intervals of ``n_boot`` refits to items drawn with replacement,
        each with its services (seeded by ``random_state``). A parameter
        held in the fit is its own bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> lower, upper = model.param_cb("b", method="lr")
        >>> bool(lower < 0.3 < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        method = self._checked("param_cb", method, bound)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                f"Unknown parameter {name!r}; the model's parameters are "
                f"{names}."
            )
        warn_past_tested(alpha_ci, method)
        two = bound == "two-sided"
        i = names.index(name)
        value = float(self.params[i])
        if name in self.fixed:
            return np.full(2, value) if two else value
        if method == "wald":
            lower, upper = self._parameter_bounds()[i]
            out = wald_bound_on_support(
                value,
                float(self.covariance()[i, i]),
                None if lower is None else float(lower),
                None if upper is None else float(upper),
                alpha_ci,
                bound,
                name,
                "use method='lr', the profile-likelihood bound",
            )
        elif method == "lr":
            out = _bounds.lr_param(self, name, alpha_ci, bound)
        else:
            out = _bounds.boot_param(
                self, i, method, alpha_ci, bound, n_boot, random_state
            )
        out = np.asarray(out, dtype=float)
        return out if two else out[0]

    def rate_lr_test(self) -> dict:
        """
        The likelihood-ratio test that the time since a service doesn't
        matter (a constant rate of ageing): twice the gain in
        log-likelihood from fitting the rate, and its p-value.

        The exponential rate's ``b`` can be of either sign, so the
        statistic is a chi-square's with 1 degree of freedom. The power
        rate with ``p`` held can only rise, so no effect is on the edge of
        its range and the p-value is half the chi-square's (Self and Liang,
        1987). With ``p`` fitted too the test is refused: at no effect
        there is no ``p``, and the statistic follows neither.

        The test takes the family of the life as right. Where it is wrong
        a rate can seem to change because that mends the life's shape, the
        more so the lower the ``rate_share``, which the result repeats:
        well below 1, a small p-value can be the wrong family's doing.
        :meth:`rate_score_test` asks the same whatever the shape.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> model.rate_lr_test()["p_value"] < 1e-10
        True
        """
        if self._neg_ll is None:
            raise ValueError(
                "The test needs a fitted model; this one was built from "
                "given parameters."
            )
        power = self.rate_shape == "power"
        effect = "theta" if power else "b"
        if effect in self.fixed:
            raise ValueError(
                f"{effect} was held in the fit (fixed), so there is nothing "
                "to test: fit it to test it."
            )
        if power and "p" not in self.fixed:
            raise ValueError(
                "With p fitted the test of a constant rate has no known "
                "reference: at no effect there is no p. Hold it, "
                "fit(..., rate='power', fixed={'p': 1}), or use "
                "rate='exponential', and test that fit."
            )
        if self._null_neg_ll is None:
            raise ValueError(
                "The life alone, with a constant rate of ageing, could not "
                "be fitted to these data, so there is nothing to compare "
                "with."
            )
        stat = max(2.0 * (self._null_neg_ll - self._neg_ll), 0.0)
        tail = float(chi2.sf(stat, 1))
        if power:
            tail = 0.5 * tail if stat > 0 else 1.0
        return {
            "statistic": float(stat),
            "p_value": tail,
            "rate_share": self.rate_share,
            "null": "theta = inf" if power else "b = 0",
            "reference": "0.5 chi2(0) + 0.5 chi2(1)" if power else "chi2(1)",
        }

    def rate_score_test(self) -> dict:
        r"""
        A test that the time since a service doesn't matter, whatever the
        shape of the life: at each failure, was the item that failed longer
        past its service than the others of its age? It is the score test
        of a Cox model with the time since a service (to the power ``p``
        where that was held) as a covariate that changes with time, and
        needs no distribution. ``z`` above 0 says that items fail longer
        after a service than chance has it.

        Use it beside :meth:`rate_lr_test`, which has more to go on but
        takes the distribution as right. It needs exact failure ages, and
        the data of the fit.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> test = model.rate_score_test()
        >>> bool(test["z"] > 0 and test["p_value"] < 1e-4)
        True
        """
        d = self._data
        if d is None:
            raise ValueError(
                "The test needs the data the model was fitted to, which a "
                "model restored from a dictionary or built from parameters "
                "does not have: refit it."
            )
        vague = int(np.sum(d.n[(d.c == 2) | (d.c == -1)]))
        if vague:
            raise ValueError(
                f"The test needs exact failure ages, and {vague} item(s) "
                "failed between two inspections or before they were seen "
                "(c = 2 or -1). rate_lr_test takes them, with the "
                "distribution as right."
            )
        score, var = free_shape_score(d, float(self.fixed.get("p", 1.0)))
        if not var > 1e-12 * d.i_obs.size:
            raise ValueError(
                "At every failure all the items at risk were as long past a "
                "service, so nothing but the assumed shape of the life says "
                "whether that matters: the test has nothing to compare. "
                f"{_TELL_APART}."
            )
        z = score / np.sqrt(var)
        return {
            "statistic": float(z * z),
            "z": float(z),
            "p_value": float(chi2.sf(z * z, 1)),
            "null": "a constant rate of ageing, any life",
            "reference": "chi2(1)",
        }

    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on ``sf``, ``ff`` or ``Hf`` at effective ages
        ``x``. A two-sided bound puts ``[lower, upper]`` on the last axis.
        Each carries the uncertainty of the rate and the life together.

        ``method="wald"`` (the default) is the delta method.
        ``method="lr"`` is the likelihood-ratio bound, the extreme of the
        function over the parameters the data don't rule out.
        ``method="bootstrap"`` and ``"bca"`` are the percentile and BCa
        intervals of ``n_boot`` refits, seeded by ``random_state``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> model.cb([10, 20]).shape
        (2, 2)
        """
        check_alpha_ci(alpha_ci)
        return self._cb(
            x,
            None,
            "cb",
            on=on,
            alpha_ci=alpha_ci,
            bound=bound,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )

    @wald_needs_a_maximum
    def cb_at_interval(
        self,
        x: npt.ArrayLike,
        interval: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on ``sf``, ``ff`` or ``Hf`` at age ``x`` of an
        item serviced every ``interval``, by the methods of :meth:`cb`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> lower, upper = model.cb_at_interval(10, 3)
        >>> bool(lower < model.sf_at_interval(10, 3) < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        t, plan, shape = self._query(x, interval)
        return self._cb(
            t,
            plan,
            "cb_at_interval",
            shape,
            on=on,
            alpha_ci=alpha_ci,
            bound=bound,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )

    def _cb(
        self,
        x: Any,
        plan: Schedule | None,
        name: str,
        shape: tuple | None = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        method = self._checked(name, method, bound)
        if on not in _CB_ON:
            raise option_error("on", on, _CB_ON)
        warn_past_tested(alpha_ci, method, depth=1)
        t = np.asarray(x, dtype=float)
        shape = t.shape if shape is None else shape
        two = bound == "two-sided"
        if t.size == 0:
            return np.empty(shape + ((2,) if two else ()))
        if plan is not None:
            self._warn_beyond(plan, t.ravel())
        out = _bounds.survival(
            self,
            t.ravel(),
            plan,
            {"R": "sf", "F": "ff"}.get(on, on),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )
        return _shaped(out, shape, two)

    @wald_needs_a_maximum
    def quantile_cb_at_interval(
        self,
        p: npt.ArrayLike,
        interval: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`qf_at_interval`, the age by which a
        fraction ``p`` of items serviced every ``interval`` have failed, on
        its log and by the methods of :meth:`cb`.

        The rate of ageing drops at each service, so a life near one moves
        with the parameters at one speed up and at another down, which the
        Wald bound takes as one: it is rough there, and ``method="lr"`` is
        not. (In a simulation of 400 samples the 95% Wald interval of the
        ratio of two such lives held the truth in 90.8%, the
        likelihood-ratio one in 94.3%.)

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> lower, upper = model.quantile_cb_at_interval(0.1, 3)
        >>> bool(lower < model.qf_at_interval(0.1, 3) < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        q, plan, shape = self._query(p, interval)
        return self._quantile_cb(
            q,
            plan,
            shape,
            alpha_ci=alpha_ci,
            bound=bound,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )

    def _quantile_cb(
        self,
        p: Any,
        plan: Schedule,
        shape: tuple | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        method = self._checked("quantile_cb_at_interval", method, bound)
        warn_past_tested(alpha_ci, method, depth=1)
        q = np.asarray(p, dtype=float)
        shape = q.shape if shape is None else shape
        two = bound == "two-sided"
        if q.size == 0:
            return np.empty(shape + ((2,) if two else ()))
        life = _bounds.LogLife(q.ravel(), plan)
        self._warn_beyond(plan, np.exp(life.of(self)))
        out = _bounds.on_log(
            self, life, method, alpha_ci, bound, n_boot, random_state
        )
        return _shaped(out, shape, two)

    @wald_needs_a_maximum
    def mean_cb_at_interval(
        self,
        interval: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`mean_at_interval`, the mean life of
        items serviced every ``interval``, on its log and by the methods of
        :meth:`cb`: ``"wald"`` (the default), ``"lr"``, ``"bootstrap"`` or
        ``"bca"``.

        A mean can be infinite: a log-logistic life of a shape of 1 or
        less, or an item never serviced (``interval=numpy.inf``) whose
        ageing slows with the time since a service. One that is so at the
        estimates has no Wald bound (``nan``, with a warning), and the
        upper bound by another method is ``inf`` where the data do not
        rule it out.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullServiceAgeing
        >>> true = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> every = np.repeat([1, 2, 3, 5], 25)
        >>> days = true.random(100, every, random_state=1)
        >>> model = WeibullServiceAgeing.fit(
        ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
        >>> lower, upper = model.mean_cb_at_interval(3)
        >>> bool(lower < model.mean_at_interval(3) < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        tau = _intervals(interval)
        return self._mean_cb(
            [Schedule(float(one)) for one in tau.ravel()],
            tau.shape,
            alpha_ci=alpha_ci,
            bound=bound,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )

    def _mean_cb(
        self,
        plans: list[Schedule],
        shape: tuple,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        method = self._checked("mean_cb_at_interval", method, bound)
        warn_past_tested(alpha_ci, method, depth=1)
        for plan in plans:
            self._warn_beyond(plan)
        out = _bounds.means(
            self, plans, method, alpha_ci, bound, n_boot, random_state
        )
        return _shaped(out, shape, bound == "two-sided")

    # -- information criteria ----------
    def _ic_sample_size_from_data(self) -> float:
        if self.data is None:
            raise ValueError("Must have been fit with data")
        return ic_sample_size(self.data["c"], self.data["n"])

    # -- saving ----------
    def to_dict(self) -> dict:
        """
        The model as a plain, JSON-ready ``dict`` (not the data).
        ``surpyval.from_dict`` rebuilds it.

        Examples
        --------
        >>> import surpyval
        >>> model = surpyval.WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool((restored.params == model.params).all())
        True
        """

        def number(value: Any) -> float | None:
            return None if value is None else float(value)

        out: dict[str, Any] = {
            "model": "ServiceAgeingModel",
            "distribution": self.dist.name,
            "rate": self.rate_shape,
            "params": np.asarray(self.params, dtype=float).tolist(),
            "parameter_names": self.parameter_names,
            "fixed": dict(self.fixed),
            "reference_time": float(self._ref),
            "rate_share": number(self.rate_share),
            "longest_gap": number(self.longest_gap),
            "_neg_ll": number(self._neg_ll),
            "_null_neg_ll": number(self._null_neg_ll),
            "ic_n": self._ic_sample_size_or_none(),
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self._no_highest_point:
            out["no_highest_point"] = True
        if self._covariance is not None:
            out["covariance"] = np.asarray(self._covariance).tolist()
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> ServiceAgeingModel:
        """
        Rebuild a model from :meth:`to_dict`'s dictionary.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> from surpyval.univariate.service_ageing import (
        ...     ServiceAgeingModel)
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> ServiceAgeingModel.from_dict(model.to_dict()).rate_shape
        'exponential'
        """
        import surpyval

        require_model_tag(
            model_dict, "ServiceAgeingModel", "a service-ageing model"
        )
        name = str(model_dict["distribution"])
        if canonical_name(name) not in DISTRIBUTIONS:
            raise ValueError(
                f"Unknown distribution {name!r}; a service-ageing model "
                f"takes one of {', '.join(DISTRIBUTIONS)}."
            )
        check_option("rate", model_dict["rate"], tuple(SHAPES))

        def number(key: str) -> float | None:
            value = model_dict.get(key)
            return None if value is None else float(value)

        out = cls()
        out.dist = getattr(surpyval, canonical_name(name))
        out.rate_shape = model_dict["rate"]
        out.params = np.asarray(model_dict["params"], dtype=float)
        out.fixed = {
            k: float(v) for k, v in (model_dict.get("fixed") or {}).items()
        }
        out._ref = float(model_dict["reference_time"])
        out.rate_share = number("rate_share")
        out.longest_gap = number("longest_gap")
        out._neg_ll = number("_neg_ll")
        out._null_neg_ll = number("_null_neg_ll")
        cov = model_dict.get("covariance")
        out._covariance = None if cov is None else np.asarray(cov, float)
        out._ic_n = cls._restored_ic_n(model_dict)
        out._no_highest_point = bool(model_dict.get("no_highest_point"))
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        return out

    # -- reading it ----------
    def reading(self, s: float | None = None, alpha_ci: float = 0.05) -> str:
        """
        The rate of ageing in plain words, a time ``s`` after a service (by
        default the typical time since one in the data), with its
        confidence interval at ``alpha_ci``.

        Examples
        --------
        >>> from surpyval import WeibullServiceAgeing
        >>> model = WeibullServiceAgeing.from_params([20, 4, 0.3])
        >>> model.reading(5)
        '5 after a service an item ages 4.48 times as fast as just after it'
        """
        check_alpha_ci(alpha_ci)
        at = float(self._ref if s is None else s)
        if self._at_no_effect:
            return "an item ages no faster the longer since a service"
        text = (
            f"{at:.3g} after a service an item ages "
            f"{float(self.ageing_rate(at)):.3g} times as fast as just after "
            "it"
        )
        if self._covariance is None:
            return text
        with ignoring_warnings():
            lo, hi = self.ageing_rate_cb(at, alpha_ci)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return text
        warn_past_tested(alpha_ci, "wald", instead=ask_for_99_percent)
        level = f"{100 * (1 - alpha_ci):.4g}%"
        return f"{text} ({level} CI {lo:.3g} to {hi:.3g})"

    def __repr__(self) -> str:
        shape = {"exponential": "exp(b s)", "power": "1 + (s / theta)^p"}
        fitted = self._neg_ll is not None
        lines = [
            self._repr_title,
            "=" * len(self._repr_title),
            f"Distribution        : {self.dist.name} of the effective age",
            f"Rate of ageing      : {shape[self.rate_shape]}, s since a "
            "service",
            f"Fitted by           : {'MLE' if fitted else 'given parameters'}",
        ]
        if self.maximum in ("unverified", "no finite maximum"):
            lines.append(f"Maximum             : {self.maximum}")
        elif self._no_highest_point:
            lines.append(
                f"Maximum             : {self.maximum} (the likelihood has "
                "no upper limit)"
            )
        lines.append(f"Reading             : {self.reading()}")
        if self.rate_share is not None:
            rest = ""
            if not self.rate_share >= ENOUGH:
                rest = f" (the rest: a life taken to be {self.dist.name})"
            lines.append(
                f"From the servicing  : {100 * self.rate_share:.0f}% of what "
                f"is known of the rate{rest}"
            )
        if fitted and self._tested:
            test = self.rate_lr_test()
            lines.append(
                f"Test of no effect   : LR {test['statistic']:.4g}, "
                f"p = {test['p_value']:.3g}, if the life is "
                f"{self.dist.name}"
            )
        lines.append("Parameters          :")
        for name, value in zip(self.parameter_names, self.params):
            held = " (fixed)" if name in self.fixed else ""
            lines.append(f"{name:>10}: {value:.6g}{held}")
        return "\n".join(lines)

    @property
    def _tested(self) -> bool:
        """Whether :meth:`rate_lr_test` has a test for this fit."""
        if self._null_neg_ll is None:
            return False
        return self.rate_shape == "exponential" or "p" in self.fixed


def ServiceAgeing(dist: Any) -> ServiceAgeingFitter:
    r"""
    A fitter of a life that ages faster the longer since its last service,
    for a lifetime distribution: an item ages at the rate :math:`r(s)` a
    time :math:`s` after a service, :math:`r(0) = 1`, and a service sets
    the rate back to 1 and not the age to 0. The life is ``dist`` on the
    effective age :math:`\int r`.

    ``dist`` is one of ``Weibull``, ``LogNormal``, ``LogLogistic``,
    ``Gamma`` and ``Exponential``; ``WeibullServiceAgeing`` and the others
    are prebuilt.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import LogNormal, ServiceAgeing
    >>> fitter = ServiceAgeing(LogNormal)
    >>> true = fitter.from_params([3, 0.3, 0.2])
    >>> every = np.repeat([1, 3, 6], 40)
    >>> days = true.random(120, every, random_state=2)
    >>> model = fitter.fit(
    ...     days, [np.arange(e, d, e) for e, d in zip(every, days)])
    >>> model.parameter_names
    ['mu', 'sigma', 'b']
    """
    return ServiceAgeingFitter(dist)


def _prebuilt(name: str) -> ServiceAgeingFitter:
    import surpyval

    return ServiceAgeingFitter(getattr(surpyval, name))


WeibullServiceAgeing = _prebuilt("Weibull")
LogNormalServiceAgeing = _prebuilt("LogNormal")
LogLogisticServiceAgeing = _prebuilt("LogLogistic")
GammaServiceAgeing = _prebuilt("Gamma")
ExponentialServiceAgeing = _prebuilt("Exponential")
