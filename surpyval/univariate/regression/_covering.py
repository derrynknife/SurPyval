"""Whether a parametric regression on truncated data has a maximum, and
whether the fit is it, looked at over every parameter value there is
(:mod:`surpyval.utils.covering_proof`).

This takes from a tenth of a second to minutes, so no fit runs it by itself.
:func:`maximum_of` is given a fitted model. It covers the families whose ``z``
is linear in every number fitted:

- ``WeibullPH``, ``WeibullAFT``, ``GumbelPH``, ``ExponentialPH``,
  ``ExponentialAFT``;
- ``LogNormalAFT``;
- ``AFT(LogLogistic)``, ``LogisticPO``, ``PO(LogLogistic)``;
- ``AcceleratedLife`` of the same laws, and of a Normal, Logistic or Gumbel,
  with a life model whose log life, or life for the last three, is a sum of
  terms;
- ``Distributional`` of the same laws, with covariates on the life alone;
- ``ZeroInflated`` of a Weibull, an Exponential, a LogNormal or a LogLogistic
  with covariates on the life and on the share, where every row says whether
  its unit failed at 0 (or entered later, and so did not);

with any mix of failures, running units, units found failed and ranges, seen
through any windows; and without windows too, though a proof is had more
cheaply there. Nothing may be held (``fixed``), but for coefficients that the
data cannot determine, whose columns are left out.

More covariates than three are too many for cells. For a Weibull or Gumbel
with a log-linear hazard and no window that ends, or as many groups as
coefficients, a ceiling along one curve is then tried
(:mod:`._curve_ceiling`), whatever their number.

The log-likelihood of the zero-inflated ones is a binomial regression's of the
zeros plus the life's on the units that worked, with no parameter in common.
So it has a maximum exactly where both have one, and a fit is short of it by
the sum of what each is. The first is concave, and is proven as such
(:mod:`surpyval.utils.maximum_proof`); the second is covered. A unit that
entered after 0 is only in the second, as its share cancels.

What is proven is so of the numbers in memory: a log of an age or a stress is
rounded, and its last place is not asked about.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares
from scipy.special import expit, log_expit, log_ndtr

from surpyval.utils.aliases import canonical_name
from surpyval.utils.covering_laws import LAWS, Law, natural, standard
from surpyval.utils.covering_proof import cover
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_check import (
    OPTIONS,
    MaximumCheck,
    options_of,
)
from surpyval.utils.maximum_proof import concave_state
from surpyval.utils.no_maximum_proof import Model, prove
from surpyval.utils.theorems import is_read
from surpyval.utils.windowed_maximum_proof import no_flat_way, windowed_proof

from ._no_maximum import (
    _LIFE_LINKS,
    _LINEAR,
    _ON_THE_AGE,
    LIFE_MODELS_HERE,
    read_rows,
)
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    ACCELERATED_LIFE,
    DISTRIBUTIONAL,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

Array = npt.NDArray

#: How much is looked at before the search gives up: cells times rows.
WORK = 3_000_000
#: The most covariates: a cell more has a corner more, and as many as there
#: are parameters come of each.
_COVARIATES = 3
#: The most for which cells are tried before a ceiling along the one curve.
_CELLS_FIRST = 2


class Maximum(NamedTuple):
    """What is proven of a fit (:func:`maximum_of`)."""

    #: Whether the likelihood has a maximum; ``None`` where that is not known.
    exists: "bool | None"
    #: Whether the fit is it: nowhere is the log-likelihood more than ``gap``,
    #: at most 1e-6, above the fit's. ``None`` where that is not known, and
    #: ``False`` where a higher one is, or where there is no maximum.
    verified: "bool | None"
    #: (Also where it is not known that there is a maximum: a log-likelihood
    #: may be no more than this above the fit's anywhere, and come as near to
    #: it far out.)
    gap: "float | None" = None
    #: Parameters with a higher log-likelihood than the fit's, in the order of
    #: the model's, and by how much (``None`` where there are none, or where
    #: they are not worked out).
    params: "Array | None" = None
    higher_by: float = 0.0
    #: Why there is none, or why nothing more is said.
    why: str = ""
    #: The theorem of the ceiling, where it is not that of the cells.
    theorem: "str | None" = None


class _Share(NamedTuple):
    """The binomial regression of the zeros of a zero-inflated fit."""

    value: float
    #: How far it can be below its highest, or ``None`` where that is not
    #: proven.
    gap: "float | None"


class _Terms(NamedTuple):
    """``z = a + b y + g'Z`` of a fitted model."""

    link: str
    #: Whether ``y`` is the log age, and whether ``b`` was fitted.
    log: bool
    spread: bool
    Z: Array
    a: float
    b: float
    g: Array
    #: The parameters of such a ``z``, where that is known.
    back: "Callable[[float, float, Array], Array] | None"
    #: The rows, where they are not all of the model's, and the zeros'.
    data: Any = None
    share: "_Share | None" = None


def _unknown(why: str) -> Maximum:
    return Maximum(None, None, why=why)


#: The sign with which a coefficient enters ``z``, and whether ``b`` times it.
_ENTERS = {
    PROPORTIONAL_HAZARD: (1.0, False),
    PROPORTIONAL_ODDS: (-1.0, False),
    ACCELERATED_FAILURE_TIME: (1.0, True),
}


def _log_linear(model: Any) -> "_Terms | None":
    """The terms of a proportional hazards or odds or an accelerated failure
    time regression."""
    name = canonical_name(model.distribution) or ""
    link = _LINEAR.get((model.kind, name))
    constant_rate = name == "Exponential" and model.kind != PROPORTIONAL_ODDS
    if link is None and not constant_rate:
        return None
    k = model.k_dist
    params = np.asarray(model.params, dtype=float)
    Z = np.asarray(model.data.Z, dtype=float)
    keep = np.setdiff1d(np.arange(params.size - k), model.aliased)
    if params.size - k != Z.shape[1]:
        return None
    sign, scaled = _ENTERS[model.kind]
    center = np.broadcast_to(np.asarray(model.center, float), Z.shape[1])
    Z = (Z - center)[:, keep]
    c = sign * params[k:][keep]
    if constant_rate:

        def rate(a: float, b: float, g: Array) -> Array:
            out = np.array(params)
            out[0], out[k + keep] = np.exp(a), g
            return out

        return _Terms(
            "cloglog", False, False, Z, float(np.log(params[0])), 0.0, c, rate
        )
    shaped = name in ("Weibull", "LogLogistic")
    b = params[1] if shaped else 1 / params[1]
    a = -b * (np.log(params[0]) if shaped else params[0])

    def back(a: float, b: float, g: Array) -> Array:
        out = np.array(params)
        out[0] = np.exp(-a / b) if shaped else -a / b
        out[1] = b if shaped else 1 / b
        out[k + keep] = sign * (g / b if scaled else g)
        return out

    g = b * c if scaled else c
    log = name not in _ON_THE_AGE
    return _Terms(link or "", log, True, Z, float(a), float(b), g, back)


def _with_life(
    model: Any, form: Any, stress: Array, life: Array, spread: "float | None"
) -> Array:
    """The parameters of an accelerated life model whose (log) life at each
    unit's stress is ``life``, less the power of the stress that goes with the
    age; its own coefficients are found from the fit's. (They are only told of
    where the likelihood itself is higher at them.)"""
    fitter = model.model
    phi = np.asarray(model.phi_params, dtype=float)
    if form.power:
        life = life + form.power * np.log(stress[:, 0])
    if not np.all(np.isfinite(life)):
        # (next to a spread without end: too far out to be named)
        return np.full(np.size(model.params), np.nan)

    def off(p: Array) -> Array:
        at = np.asarray(fitter.life_model.phi(stress, *(p * unit)), float)
        at = np.log(at.ravel()) if form.of_log else at.ravel()
        return np.where(np.isfinite(at), at - life, 1e6)

    unit = np.where(phi != 0, np.abs(phi), 1.0)
    found = least_squares(
        off, phi / unit, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=500
    )
    out = np.array(model.params, dtype=float)
    out[model.k_dist :] = found.x * unit
    if spread is not None:
        for key, at in fitter.dist.param_map.items():
            if key != fitter.life_parameter:
                out[at] = spread
    return out


def _life(model: Any) -> "_Terms | None":
    """The terms of an accelerated life model, its life read off at each unit's
    stress: a sum of terms, it gives their coefficients back."""
    fitter = model.model
    life = fitter.life_model
    form = life._linear_form()
    name = canonical_name(model.distribution) or ""
    if form is None or not type(life).__module__.startswith(LIFE_MODELS_HERE):
        return None
    link = _LIFE_LINKS[form.of_log].get(name)
    constant_rate = form.of_log and name == "Exponential"
    if (link is None and not constant_rate) or model.aliased.size:
        return None
    stress = np.asarray(model.data.Z, dtype=float)
    phi = np.asarray(model.phi_params, dtype=float)
    at = np.asarray(life.phi(stress, *phi), dtype=float).ravel()
    columns: dict[str, Callable[[Array], Array]] = {
        "as it is": lambda s: s,
        "log": np.log,
        "inverse": np.reciprocal,
    }
    Z = np.column_stack(
        [columns[how](stress[:, j]) for j, (_, how) in enumerate(form.terms)]
    )
    m = np.log(at) if form.of_log else at
    if form.power:
        # (a power of the stress beside the terms goes with the age)
        m = m - form.power * np.log(stress[:, 0])
    ones = np.column_stack([np.ones(len(Z)), Z])
    unit = np.max(np.abs(ones), axis=0)
    try:
        theta = finite_lstsq(ones / unit, m, rcond=None)[0] / unit
    except np.linalg.LinAlgError:
        # (a life or a term that is not finite: nothing is said)
        return None
    if constant_rate:

        def rate(a: float, b: float, g: Array) -> Array:
            return _with_life(model, form, stress, -(a + Z @ g), None)

        return _Terms(
            "cloglog", False, False, Z, -theta[0], 0.0, -theta[1:], rate
        )
    own = [
        float(value)
        for key, value in zip(fitter.dist.param_map, model.dist_params)
        if key != fitter.life_parameter
    ]
    b = own[0] if name == "Weibull" else 1 / own[0]

    def back(a: float, b: float, g: Array) -> Array:
        spread = b if name == "Weibull" else 1 / b
        return _with_life(model, form, stress, -(a + Z @ g) / b, spread)

    return _Terms(
        link or "",
        form.of_log,
        True,
        Z,
        -b * theta[0],
        b,
        -b * theta[1:],
        back,
    )


def _share_slopes(link: str, eta: Array) -> tuple[Array, Array, Array, Array]:
    """``log p``, ``log(1 - p)`` and the slope of each in ``eta``: both are
    concave, for each link."""
    if link == "logit":
        p = expit(eta)
        return log_expit(eta), log_expit(-eta), expit(-eta), -p
    if link == "probit":
        log_p, log_q = log_ndtr(eta), log_ndtr(-eta)
        log_f = -0.5 * (eta**2 + np.log(2 * np.pi))
        return log_p, log_q, np.exp(log_f - log_p), -np.exp(log_f - log_q)
    H = np.exp(eta)
    # (H / (e^H - 1), without the overflow)
    slope = H * np.exp(-H) / -np.expm1(-H)
    return np.log(-np.expm1(-H)), -H, slope, -H


def _share(link: str, A: Array, zero: Array, n: Array, at: Array) -> _Share:
    """The binomial regression of ``zero`` on the columns ``A`` at the
    coefficients ``at``."""

    def slope(t: Array) -> Array:
        up, down = _share_slopes(link, A @ t)[2:]
        return A.T @ (n * np.where(zero, up, down))

    log_p, log_q = _share_slopes(link, A @ at)[:2]
    value = float(n @ np.where(zero, log_p, log_q))
    # (the second derivative only places the points of the proof)
    steps = 1e-5 * np.eye(at.size) / np.max(np.abs(A), axis=0)
    sizes = np.sum(steps, axis=0)
    H = np.array([slope(at + h) - slope(at - h) for h in steps])
    H = H / (2 * sizes[:, None])
    gap = concave_state(slope, at, -(H + H.T) / 2)[1]
    return _Share(value, gap)


def _on_the_life(model: Any) -> "_Terms | None":
    """The terms of a distributional regression with covariates on the life
    alone, or of a zero-inflated one with others on the share."""
    from .distributional._links import default_link
    from .distributional._links import link as link_of
    from .distributional.zero_inflated import ZeroInflatedFitter, row_kinds

    zeros = isinstance(model.model, ZeroInflatedFitter)
    dist = model.model.latency if zeros else model.distribution
    if type(model.model).__name__ not in _PLAIN or model.aliased.size:
        return None
    name = canonical_name(dist) or ""
    log = name in ("Weibull", "LogNormal", "LogLogistic", "Exponential")
    link = {**_LIFE_LINKS[log], "LogLogistic": "logit"}.get(name)
    spread = name != "Exponential"
    k = model.k_dist
    others = [
        len(cols)
        for i, cols in enumerate(model.covariate_positions)
        if i != 0 and not (zeros and i == k - 1)
    ]
    if (link is None and spread) or any(others):
        return None
    if model.links[0] != default_link(model.distribution.bounds[0]):
        return None
    params, data = np.asarray(model.params, dtype=float), model.data
    Z = np.asarray(data.Z, dtype=float)
    center = np.broadcast_to(np.asarray(model.center, float), Z.shape[1])
    Z = Z - center
    columns = np.asarray(model.covariate_positions[0], dtype=int)
    p = columns.size
    signs = model._coefficient_signs
    c = signs[0] * params[k : k + p]
    share = None
    counted = np.asarray(data._likelihood_counts(), dtype=float) > 0
    if zeros:
        kinds = row_kinds(data.x, data.c, data.t)
        if np.any(kinds.coupled & counted):
            return None
        asked = counted & (kinds.doa | kinds.worked)
        if not asked.any():
            return None
        of_f0 = np.asarray(model.covariate_positions[k - 1], dtype=int)
        first = float(link_of(model.links[-1], params[k - 1]))
        share = _share(
            model.links[-1],
            np.column_stack([np.ones(int(asked.sum())), Z[asked][:, of_f0]]),
            kinds.doa[asked],
            np.asarray(data._likelihood_counts(), dtype=float)[asked],
            np.r_[first, signs[-1] * params[k + p :]],
        )
        x = np.asarray(data.x, dtype=float)
        low = x[:, 0] if x.ndim == 2 else x
        counted &= ~kinds.doa & (low > 0)
    if not counted.any():
        return None
    Z = Z[:, columns]
    if not counted.all():
        data, Z = data[counted], Z[counted]
    if not spread:

        def rate(a: float, b: float, g: Array) -> Array:
            out = np.array(params)
            out[0], out[k : k + p] = np.exp(a), signs[0] * g
            return out

        a = float(np.log(params[0]))
        return _Terms("cloglog", False, False, Z, a, 0.0, c, rate, data, share)
    shaped = name in ("Weibull", "LogLogistic")
    b = float(params[1] if shaped else 1 / params[1])
    a = -b * float(np.log(params[0]) if shaped else params[0])

    def back(a: float, b: float, g: Array) -> Array:
        out = np.array(params)
        out[0] = np.exp(-a / b) if shaped else -a / b
        out[1] = b if shaped else 1 / b
        out[k : k + p] = -signs[0] * g / b
        return out

    return _Terms(link or "", log, True, Z, a, b, -b * c, back, data, share)


#: The regressions of :func:`_on_the_life`, by the class of their fitter: a
#: cure model's is one of its own.
_PLAIN = ("DistributionalFitter", "ZeroInflatedFitter")


def _times(model: Any) -> "Array | None":
    """What multiplies each unit's age: one over the power of its stress that
    multiplies the life."""
    if model.kind != ACCELERATED_LIFE:
        return None
    form = model.model.life_model._linear_form()
    if not form.power:
        return None
    return np.asarray(model.data.Z, float)[:, 0] ** -form.power


class _Scaled(NamedTuple):
    """The rows of a model in the coordinates of a law."""

    law: Law
    exact: Array
    at: Array
    #: What the log-likelihood of the ages is above the law's.
    shift: float
    #: From the law's coordinates to ``(a, b, g)``.
    back: Callable[[Array], tuple[float, float, Array]]


def _scaled(model: Any, terms: _Terms) -> "_Scaled | str":
    """The rows, their ages on [0, 1] and their covariates about 0 and of the
    size of 1; or why not."""
    data = model.data if terms.data is None else terms.data
    support = model.distribution.support
    rows = read_rows(data, terms.Z, support, times=_times(model))
    log = terms.log
    factor = np.ones(len(rows.n)) if rows.times is None else rows.times

    def y(x: Array, known: Array, none: float) -> Array:
        x = np.where(known, x * factor, 1.0)
        return np.where(known, np.log(x) if log else x, none)

    late = rows.opens > rows.start
    if not terms.spread:
        late = np.ones_like(late)
    ends = rows.closes < np.inf
    l = y(rows.opens, late, -np.inf)  # noqa: E741
    r = y(rows.closes, ends, np.inf)
    s = np.where(rows.has_low, y(rows.low, rows.has_low, 0.0), l)
    e = np.where(rows.has_high, y(rows.high, rows.has_high, 0.0), r)
    e = np.where(rows.exact, s, e)
    every = np.concatenate([l, s, e, r])
    every = every[np.isfinite(every)]
    if not every.size or not np.ptp(every) > 0:
        return "every age is the same"
    low, width = float(every.min()), float(np.ptp(every))
    l, s, e, r = ((v - low) / width for v in (l, s, e, r))  # noqa: E741
    if np.any((s > e) | (l > s) | (e > r) | (l >= r)):
        return "an age is outside its window"
    # the covariates about a number near their middle, in units of a power of
    # 2; as fractions beside, for what has to be exact
    p = rows.Z.shape[1]
    middle, unit = [], []
    for j in range(p):
        column = rows.Z[:, j]
        middle.append(Fraction(float(np.float32(np.median(column)))))
        size = max(float(np.max(np.abs(column - float(middle[-1])))), 1e-300)
        unit.append(Fraction(2) ** int(np.round(np.log2(size))))
    exact = np.empty((len(rows.n), p + 1), dtype=object)
    exact[:, 0] = Fraction(1)
    for j in range(p):
        exact[:, j + 1] = [
            (Fraction(z) - middle[j]) / unit[j] for z in rows.Z[:, j].tolist()
        ]
    X = exact.astype(float)
    law = LAWS[terms.link](X, l, s, e, r, rows.n)
    known = {tuple(x): row for x, row in zip(X.tolist(), exact.tolist())}
    if len({tuple(row) for row in exact.tolist()}) != len(known):
        return "two values of a covariate are the same to rounding"
    G = np.empty(law.G.shape, dtype=object)
    G[:] = [known[tuple(x)] for x in law.G.tolist()]
    m, u = np.array(middle, dtype=float), np.array(unit, dtype=float)
    # the log hazard is that per unit of the ages on [0, 1]
    hazard = terms.link == "cloglog"
    more = np.log(width) if hazard else 0.0
    more_of_b = hazard and terms.spread
    a, b, g = terms.a, terms.b, np.asarray(terms.g, dtype=float)
    lead = a + b * low + float(m @ g) + more
    lead += np.log(b) if more_of_b else 0.0
    at = np.r_[lead, g * u, b * width]
    if terms.link == "probit":
        at = natural(at)

    def back(at: Array) -> tuple[float, float, Array]:
        if terms.link == "probit":
            at = standard(at)
        b, g = float(at[-1]) / width, at[1:-1] / u
        a = float(at[0]) - more - float(m @ g) - b * low
        return a - (np.log(b) if more_of_b else 0.0), b, g

    failures = rows.n[rows.exact]
    ages = rows.high[rows.exact]
    shift = -float(failures.sum()) * np.log(width)
    if log:
        shift -= float(failures @ np.log(ages))
    return _Scaled(law, G, at, shift, back)


def _bounded(model: Any) -> bool:
    """Whether a proportional hazards fitter of the user's own bounds the
    coefficients: the highest point may then lie beyond a bound."""
    if model.kind != PROPORTIONAL_HAZARD:
        return False
    bounds = getattr(model.model, "phi_bounds", ())
    if callable(bounds):
        bounds = bounds(np.asarray(model.data.Z, dtype=float))
    return any(end is not None for pair in bounds for end in pair)


def _in_cells(
    model: Any, terms: _Terms, share: _Share, work: float
) -> Maximum:
    """What a cover of every parameter value by cells shows."""
    with np.errstate(all="ignore"):
        scaled = _scaled(model, terms)
        if isinstance(scaled, str):
            return _unknown(scaled)
        law = scaled.law
        shift = scaled.shift + share.value
        here = float(law.value(scaled.at)[0]) + shift
    neg_ll, share_gap = float(model.neg_ll()), share.gap or 0.0
    if not abs(here + neg_ll) < 1e-6 * (1 + abs(neg_ll)):
        # (the two likelihoods are one, or nothing here is about the model)
        return _unknown("the likelihood could not be worked out again")
    found = cover(
        law,
        scaled.at,
        terms.spread,
        int(work / max(law.n.size, 10)),
        scaled.exact,
    )
    higher = found.value + shift - here
    params = None
    # (at the edge, a spread without end, there are no parameters to name)
    inside = found.at[-1] > 0 or not terms.spread
    if found.higher and terms.back is not None and inside:
        with np.errstate(all="ignore"):
            params = terms.back(*scaled.back(found.at))
    if found.none:
        # (what there is is only come near to, far out)
        why = "it only comes near its highest value, far out"
        return Maximum(False, False, why=why)
    if not found.proven:
        verified = False if found.higher else None
        by, gap = float(max(higher, 0.0)), found.gap
        why = "the work ran out"
        if gap is not None:
            why = "it comes as near to the fit's value far out"
            gap = float(gap + by + share_gap)
        return Maximum(None, verified, gap, params, by, why)
    gap = float((found.gap or 0.0) + max(higher, 0.0) + share_gap)
    if found.higher or gap > 1e-6:
        return Maximum(True, False, gap, params, float(max(higher, 0.0)))
    return Maximum(True, True, gap)


def _under_a_ceiling(
    model: Any, terms: _Terms, share: _Share, work: float
) -> "Maximum | None":
    """What a ceiling along the one curve of a truncated Weibull or Gumbel
    regression shows (:mod:`._curve_ceiling`), whatever the number of
    covariates; ``None`` where it shows nothing, or cells, still to come, say
    more."""
    from ._curve_ceiling import ceiling_above

    found = ceiling_above(model.kind, model, terms, work)
    neg_ll, share_gap = float(model.neg_ll()), share.gap or 0.0
    if not abs(found.level + share.value + neg_ll) < 1e-6 * (1 + abs(neg_ll)):
        # (the two likelihoods are one, or nothing here is about the model)
        return None
    many = terms.Z.shape[1]
    if found.gap is not None:
        gap = float(found.gap + share_gap)
        if gap <= 1e-6 and (found.exists or many != _COVARIATES):
            named = found.theorem if is_read(found.theorem) else ""
            sure = found.exists or None
            return Maximum(sure, True, gap, theorem=named)
        return None
    if found.params is None or many == _COVARIATES:
        return None
    by = float(found.value - found.level)
    return Maximum(None, False, None, found.params, by, found.why)


def maximum_of(model: Any, work: float = WORK) -> Maximum:
    """Whether the likelihood that ``model`` was fitted by has a maximum, and
    whether the fit is it.

    A fit with a penalty, or a distribution or a covariate link of the user's
    own, is of another likelihood than the one that is looked at: not known.

    ``work`` is the most cells times rows to look at: about a minute for the
    default, and two to four for a LogNormal or a Normal, which can run out of
    it all the same. Where it does, or where the model is none of those above,
    nothing is said, and ``why`` has the reason.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullPH
    >>> from surpyval.univariate.regression._covering import maximum_of
    >>> x = [12, 15, 21, 25, 32, 38, 41, 55]
    >>> Z = np.array([0, 1, 0, 1, 0, 1, 0, 1.0])
    >>> model = WeibullPH.fit(x, Z=Z, tl=[5, 5, 10, 10, 5, 5, 10, 10], tr=60)
    >>> found = maximum_of(model)
    >>> found.exists, found.verified, found.gap < 1e-6
    (True, True, True)
    """
    held = set(model._held()) - {
        model.parameter_names[model.k_dist + j] for j in model.aliased.tolist()
    }
    if model.kind == ACCELERATED_LIFE:
        # (the place of the life among the law's parameters)
        held.discard(model.model.life_parameter)
    if _bounded(model):
        return _unknown("the coefficients have bounds of the user's own")
    options = options_of(model) - {"fixed"}
    if options:
        # (the theorems are about the likelihood of the rows alone)
        with_it = " and ".join(OPTIONS[key] for key in sorted(options))
        return _unknown(f"it was fitted with {with_it}")
    if held or getattr(model.data, "w", None) is not None:
        return _unknown("a parameter is held, or the rows have weights")
    if model.kind == ACCELERATED_LIFE:
        terms = _life(model)
    elif model.kind in _ENTERS:
        terms = _log_linear(model)
    elif model.kind == DISTRIBUTIONAL:
        with np.errstate(all="ignore"):
            terms = _on_the_life(model)
    else:
        terms = None
    if terms is None:
        return _unknown("the model's z is not linear in what was fitted")
    share = terms.share or _Share(0.0, 0.0)
    if share.gap is None:
        return _unknown("the share that fails at 0 is not proven")
    many = terms.Z.shape[1]
    # (cells are as quick for few covariates, and say more)
    if many > _CELLS_FIRST:
        found = _under_a_ceiling(model, terms, share, work)
        if found is not None:
            return found
    if many > _COVARIATES:
        return _unknown(f"there are more than {_COVARIATES} covariates")
    covered = _in_cells(model, terms, share, work)
    if many <= _CELLS_FIRST and covered.verified is None:
        return _under_a_ceiling(model, terms, share, work) or covered
    return covered


#: The page of the proofs that :func:`check` rests on.
_PAGE = "proofs/truncated_regressions"


def _named(theorem: str) -> str:
    """The name of a theorem of that page, once somebody has read it: until
    then an answer says that it is argued."""
    name = f"{_PAGE}: {theorem}"
    return name if is_read(name) else ""


def _full_rank(Z: Array) -> bool:
    """Whether no mix of the columns of ``Z`` and a constant is 0 on every
    row, in fractions."""
    held: "list[tuple[int, list[Fraction]]]" = []
    for z in sorted({tuple(z) for z in Z.tolist()}):
        row = [Fraction(1), *map(Fraction, z)]
        for j, pivot in held:
            if row[j]:
                share = row[j] / pivot[j]
                row = [p - share * q for p, q in zip(row, pivot)]
        j = next((j for j, p in enumerate(row) if p), -1)
        if j >= 0:
            held.append((j, row))
            # (a few rows show it: none after them is asked)
            if len(held) > Z.shape[1]:
                return True
    return False


_ALL_ROWS = "the ages and windows of the units show it"


def _by_two_alike(link: "str | None", rows: Any) -> str:
    """The theorem that shows it where two units with the same covariates do
    (or one), and nobody is in the data only because they failed by some age;
    none is named for the package's other tests."""
    ends = np.any(rows.closes < np.inf)
    if link == "cloglog" and not ends and rows.exact.any():
        if no_flat_way(rows):
            return _named("Theorem 14")
    return ""


def _life_exists(model: Any) -> "tuple[bool | None, str, str] | None":
    """:func:`exists` of an accelerated life model of a Weibull, a Gumbel, a
    Normal or a LogNormal, with one of the package's life models whose (log)
    life is a sum: what its fit proved of the rows, with the terms in exact
    arithmetic."""
    data = model.data
    held = set(model._held()) - {model.model.life_parameter}
    if held or model.aliased.size or data.w is not None or options_of(model):
        return None
    answer = getattr(data, "_answer", None)
    if answer is None or not answer.exists:
        return None
    terms = _life(model)
    if terms is None or terms.link not in ("cloglog", "probit"):
        return None
    Z = np.asarray(data.Z, dtype=float)
    rows = read_rows(data, Z, model.distribution.support)
    if not rows.windows or not terms.spread:
        return None
    return True, _ALL_ROWS, _by_two_alike(terms.link, rows)


def exists(model: Any) -> "tuple[bool | None, str, str] | None":
    """Whether the rows alone show that there is a best answer: where that is
    proven of all of them together
    (:func:`~surpyval.utils.windowed_maximum_proof.windowed_proof`), or by
    Theorem 7 of ``docs/proofs/truncated_regressions.rst``, as its Corollary 1:
    where the units without a window that failed at known ages, or between two,
    have one by themselves. No rule explains every one of those then, and their
    covariates have full rank; the other rows cannot take it away. An
    accelerated life model was asked as it was fitted.

    Examples
    --------
    >>> from surpyval import WeibullPH
    >>> from surpyval.univariate.regression._covering import exists
    >>> Z, inf = [0, 0, 1, 1], float("inf")
    >>> exists(WeibullPH.fit([2, 3, 4, 5], Z=Z, tr=[inf, inf, inf, 6]))[0]
    True
    >>> exists(WeibullPH.fit([2, 3, 4, 5], Z=Z, tr=6)) is None
    True
    """
    data = model.data
    if model.kind == ACCELERATED_LIFE:
        return _life_exists(model)
    if model.kind not in _ENTERS or model.aliased.size or model._held():
        return None
    terms = _log_linear(model)
    if terms is None or data.w is not None:
        return None
    if options_of(model) or _bounded(model):
        return None
    return _rows_show(terms, data, model.distribution)


def shown_to_exist(
    kind: str, fitter: Any, data: Any, params: Array, fixed: Any
) -> bool:
    """:func:`exists`, asked by a fit before there is a model: whether the
    rows of ``data``, as given, show that there is a best answer. ``params``
    are some of the ``fitter``'s."""
    if kind not in _ENTERS or fixed or data.w is not None:
        return False
    view = SimpleNamespace(
        distribution=fitter.dist,
        model=fitter,
        kind=kind,
        data=data,
        params=np.asarray(params, dtype=float),
        k_dist=fitter.k_dist,
        aliased=np.array([], dtype=int),
        center=0.0,
    )
    try:
        with np.errstate(all="ignore"):
            terms = None if _bounded(view) else _log_linear(view)
        if terms is None:
            return False
        found = _rows_show(terms, data, fitter.dist)
    except (ArithmeticError, ValueError):
        return False
    return found is not None and bool(found[0])


def _rows_show(
    terms: _Terms, data: Any, dist: Any
) -> "tuple[bool | None, str, str] | None":
    """What the rows of a proportional hazards or odds or an accelerated
    failure time regression show (:func:`exists`)."""
    Z = np.asarray(data.Z, dtype=float)
    rows = read_rows(data, Z, dist.support)
    law = Model(
        True, terms.spread, terms.log, True, concave=True, link=terms.link
    )
    every = rows
    whole = (rows.opens <= rows.start) & (rows.closes == np.inf)
    rows = rows.kept(whole & rows.has_low & rows.has_high)
    alone = rows.exact.any() and _full_rank(rows.Z)
    if not (alone and prove(rows, law).exists):
        if not terms.spread or not every.windows or not _full_rank(every.Z):
            return None
        proof = windowed_proof(law, every)
        if proof is None or not proof.exists:
            return None
        return True, _ALL_ROWS, _by_two_alike(law.link, every)
    why = "the units without truncation that failed at known ages are enough"
    return True, why, _named("Theorem 7" if terms.spread else "Theorem 8")


def check(model: Any) -> MaximumCheck:
    """:func:`maximum_of`, as an answer of ``model.maximum_check()``.

    Examples
    --------
    >>> from surpyval import WeibullPH
    >>> from surpyval.univariate.regression._covering import check
    >>> x = [12, 15, 21, 25, 32, 38, 41, 55]
    >>> Z = [0, 1, 0, 1, 0, 1, 0, 1]
    >>> model = WeibullPH.fit(x, Z=Z, tl=[5, 5, 10, 10, 5, 5, 10, 10], tr=60)
    >>> check(model).status
    'proven'
    """
    found = maximum_of(model)
    if found.verified and found.gap is not None:
        answer = MaximumCheck.proven(found.gap, exists=found.exists)
        # (a ceiling along one curve that rests on what nobody has read yet
        # names nothing)
        named = _named("Theorem 4") if found.theorem is None else found.theorem
        return replace(answer, theorem=named)
    if found.exists is False:
        answer = MaximumCheck.none(found.why)
        return replace(answer, theorem=_named("Theorem 5"))
    if found.verified is False:
        better = _better(model, found.params)
        if better > 0:
            # (a value worked out at two points: no theorem is needed, but for
            # there being a best one)
            named = _named("Theorem 4") if found.exists else ""
            answer = MaximumCheck.beaten(
                found.params,
                better,
                "fit again with them as init= to reach them",
                exists=found.exists,
            )
            return replace(answer, theorem=named)
        why = "other parameters are better, too far out for the likelihood "
        why += "here to be worked out at them"
        if found.params is not None and np.all(np.isfinite(found.params)):
            why = "other parameters are better, by "
            why += f"{found.higher_by:.3g} in the log-likelihood, and could "
            why += "not be worked out for this model"
        if found.exists:
            answer = MaximumCheck.exists(why)
            return replace(answer, theorem=_named("Theorem 4"))
        return MaximumCheck.not_known(why)
    if found.exists is None and found.gap is not None:
        answer = MaximumCheck.proven(found.gap, found.why, exists=None)
        return replace(answer, theorem=_named("Theorem 4"))
    return MaximumCheck.not_known(found.why)


def _better(model: Any, params: "Array | None") -> float:
    """By how much the model's own likelihood is higher at ``params`` than at
    the fit; 0 where it is not, or cannot be worked out."""
    if params is None or not np.all(
        np.isfinite(np.delete(params, model.aliased.tolist()))
    ):
        return 0.0
    with np.errstate(all="ignore"):
        there = -float(model.model.neg_ll(model.data, *params))
    by = there + float(model.neg_ll())
    return by if np.isfinite(by) else 0.0
