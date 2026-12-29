"""The data that leave a regression with a share of units that never fail, or
fail at 0, without a maximum, each told with a proof.

- The latency's covariates reproduce every failure age exactly, so that it can
  tighten around them without end (:func:`refuse_tightening`). In a cure model
  this is so whatever units were still running: they count as ones that never
  fail. So one failure age in each group is enough.
- No unit was still running (:func:`refuse_all_failed`): the share that can
  fail runs to 1.
- The follow-up is too short to show units that never fail
  (:func:`refuse_short_follow_up`): the likelihood keeps rising towards the
  model without a cured share. That is proven where the log-likelihood is
  concave (:mod:`._concave`). Let ``t`` be the best fit without a cured share,
  a limit of the model's own members. If its slopes in the coordinates are a
  sum of those of the conditions that hold there with no slack (a share at
  most 1), each times a number not below 0 and one above, the likelihood is
  below its value at ``t`` at every member of the model: it is below its
  tangent plane at ``t``, and that falls all over the convex set that the
  members fill. The number for a group is its failures less the sum of ``F /
  S`` of the latency over its running units.

Covariates that separate the units are refused where the others are
(``fitter.DistributionalFitter._refuse_no_maximum``).
"""

from __future__ import annotations

from typing import Any, NamedTuple, NoReturn

import numpy as onp
import numpy.typing as npt
from autograd import hessian, value_and_grad

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    kinds_of_data,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.no_maximum_proof import Model, rows_of, tightens

from .._aliasing import fit_columns
from .._no_maximum import COVARIATES, refuse_no_maximum, refuse_one_age
from ..kinds import ACCELERATED_FAILURE_TIME
from . import _links, _one_shape
from ._concave import groups_of, layout_of

#: A multiplier has to be this much above 0, per unit, to refuse the data:
#: well above the rounding of the search it comes from. Nearer 0 the fit with
#: no cured share and the best with one are a tie, and nothing is said.
_CLEAR = 1e-6
_START = "No finite maximum: "


def _ages_known(data: Any) -> bool:
    """Whether every age is a number: the fit itself refuses one that is
    infinite, naming it."""
    ages = (data.x_o, data.x_r, data.x_l, data.x_il)
    return all(onp.all(onp.isfinite(x)) for x in ages)


# -- a latency that tightens without end --------------------------------------


def refuse_tightening(bound: Any, data: Any, held: dict, free: str) -> None:
    """Refuse data whose every exact failure age is one life of the latency,
    linear in the covariates. ``free`` says which rows such a latency cannot
    make impossible, whatever its life: units still ``"running"``, which may
    never fail (the cure models), or those found ``"failed"`` by an age, which
    may have failed at 0 (zero-inflated)."""
    family = family_of(bound.latency)
    names = list(bound.parameter_names)
    life = {"Gamma_": 1}.get(family, 0)
    if (
        family not in ("Weibull_", "Gamma_", "LogNormal_", "LogLogistic_")
        or any(name in held for name in names[:-1])
        or any(value != 0 for name, value in held.items() if name not in names)
        or bound.links[life]
        != ("identity" if family == "LogNormal_" else "log")
        or not _ages_known(data)
    ):
        return
    Z = onp.asarray(data.Z, dtype=float)
    coefs = bound._coefficient_names(None)
    at, columns = 0, []
    for i, cols in enumerate(bound._require_positions()):
        for col in cols:
            if i == life and coefs[at] not in held:
                columns.append(Z[:, col])
            at += 1
    size = len(data.c)
    low, high = onp.full(size, -onp.inf), onp.full(size, onp.inf)
    low[data.mask_o] = high[data.mask_o] = data.x_o
    low[data.mask_r], high[data.mask_l] = data.x_r, data.x_l
    low[data.mask_i], high[data.mask_i] = data.x_il, data.x_ir
    t = onp.asarray(data.t, dtype=float)
    # What the row itself says; the window's own probability, which divides
    # it, is at most 1 and only helps
    exact = onp.asarray(data.mask_o, dtype=bool)
    low = onp.where(exact, low, onp.maximum(low, t[:, 0]))
    high = onp.where(exact, high, onp.minimum(high, t[:, 1]))
    if free == "running":
        bound_to = high < onp.inf
    else:
        bound_to = low > 0
    n = onp.asarray(data._likelihood_counts(), dtype=float)
    chosen = onp.zeros((size, 0)) if not columns else onp.column_stack(columns)
    rows = rows_of(
        low[bound_to], high[bound_to], chosen[bound_to], n[bound_to]
    )
    if not tightens(rows, Model()):
        return
    _in_the_common_words(bound, data, held, free == "running")
    raise NoFiniteMaximumError(_tightening(bound, bool(columns), free))


def _in_the_common_words(
    bound: Any, data: Any, held: dict, cured: bool
) -> None:
    """Refuse data proven to have no maximum in the words that every
    regression uses, where one age explains them."""
    if any(name in held for name in bound.latency.parameter_names):
        return
    failures = "every failure"
    if not cured:
        x = onp.asarray(data.x, dtype=float)
        zero = (x[:, 0] if x.ndim == 2 else x) == 0
        data = data[~(zero & (onp.asarray(data.c) == 0))]
        failures += " after 0"
    refuse_one_age(bound.latency, data, COVARIATES, failures, cured)


def _tightening(bound: Any, covariates: bool, free: str) -> str:
    law = bound.latency.name
    shape = [n for n in bound.latency.parameter_names if n in _SPREADS][0]
    what = (
        "the covariates of the latency reproduce every failure age exactly "
        "(as with one failure age in each group)"
        if covariates
        else "every failure has the same age"
    )
    rest = (
        "Units still running do not stop it: the model takes them for ones "
        "that never fail. "
        if free == "running"
        else ""
    )
    fewer = "leave covariates off the latency, " if covariates else ""
    return (
        f"{_START}{what}, so the likelihood keeps increasing as the {law} "
        f"latency tightens around those ages without end. {rest}Give more "
        f"failures at different ages, {fewer}or fix the latency's "
        f"{shape} (fixed={{{shape!r}: ...}})."
    )


_SPREADS = ("sigma", "beta", "alpha")


def refuse_steep(bound: Any, data: Any, held: dict) -> None:
    """Refuse a promotion-time cure regression, of a Weibull or LogLogistic
    without covariates, whose covariates on ``theta`` reproduce every failure
    age, with no unit still running past the age its own covariates give, or
    past the last failure of all. Let the shape grow, with ``F0`` gathering at
    that last failure: before it ``theta F0`` is a power of the age, as in a
    proportional hazards model, and past it no more than at it. The density at
    every failure then grows without end."""
    if (
        family_of(bound.latency) not in ("Weibull_", "LogLogistic_")
        or bound.links[-1] != "log"
        or not kinds_of_data(data, bound.latency.support) <= {"exact", "right"}
        or not onp.any(data.mask_o)
        or not _ages_known(data)
    ):
        return
    layout = layout_of(bound, onp.asarray(data.Z, dtype=float), held)
    if layout is None or layout.life.size or not layout.share.size:
        return
    x = onp.asarray(data.x, dtype=float)
    failed = onp.asarray(data.mask_o, dtype=bool)
    low = onp.where(failed, x, onp.minimum(x, x[failed].max()))
    high = onp.where(failed, x, onp.inf)
    n = onp.asarray(data._likelihood_counts(), dtype=float)
    if tightens(rows_of(low, high, layout.Z_share[:, 1:], n), Model()):
        law = bound.latency.name
        raise NoFiniteMaximumError(
            f"{_START}the covariates on theta reproduce every failure age "
            "exactly (as with one failure age in each group, and no unit of "
            "the group watched for longer), so the likelihood keeps "
            f"increasing as the {law} gathers without end. Give more failures "
            "at different ages, leave covariates out, or fix the shape "
            "(fixed={'beta': ...})."
        )


def refuse_all_failed(bound: Any, data: Any) -> None:
    """Refuse data of a cure model in which every unit failed."""
    n = onp.asarray(data._likelihood_counts(), dtype=float) > 0
    ends = onp.isfinite(onp.asarray(data.t, dtype=float)[:, 1])
    # (of a unit known of only if it failed by an age, the share that can
    # fail says nothing)
    says = n & ~ends
    if says.any() and not onp.any(onp.asarray(data.mask_r) & says):
        raise NoFiniteMaximumError(
            f"{_START}every unit failed, so the likelihood keeps increasing "
            "as the share that never fails runs to 0. " + _instead(bound)
        )


def _alone(bound: Any) -> str:
    """The latency's own model, by name: a regression where the life has
    covariates."""
    law = str(bound.latency.name)
    if not any(cols.size for cols in bound._require_positions()[:-1]):
        return law
    if law == "LogLogistic":
        return "AFT(LogLogistic)"
    return "WeibullAFT, or WeibullPH" if law == "Weibull" else law + "AFT"


def _instead(bound: Any) -> str:
    """What to fit in place of a cure model, and what one needs."""
    return (
        f"Fit the life alone, without a cured share ({_alone(bound)}). "
        "A cured share needs a longer follow-up, until failures have stopped "
        "with units still running, or knowledge from elsewhere: a prior on "
        "lfp_p, fit_bayes(..., priors={'lfp_p': "
        "surpyval.prior.between(0.6, 0.95)})."
    )


# -- a follow-up too short to show units that never fail ----------------------


def refuse_short_follow_up(
    bound: Any,
    data: Any,
    held: dict,
    params: npt.NDArray,
    Z: "npt.NDArray | None",
) -> bool:
    """Refuse data of a cure model proven to fit best without a cured share,
    in every group or in some. ``params`` are the free parameters where the
    search ended: only a start. ``Z`` are the covariates of a mixture as given,
    to name the groups by; ``None`` for promotion time. Where nothing is
    refused, whether a rise that the search saw says nothing: at a tie, where
    whether the likelihood rises towards no cured share is a matter of
    rounding, and for a promotion time proven to have a best fit."""
    layout = layout_of(bound, onp.asarray(data.Z, dtype=float), held)
    kinds = kinds_of_data(data, bound.latency.support)
    if layout is None or not kinds <= {"exact", "right"}:
        return False
    shapes = _one_shape.shapes_of(bound, data, held, Z is not None)
    if shapes is not None:
        lives = _one_shape.no_maximum(shapes.problem)
        if lives is None:
            return _one_shape.tied(shapes.problem)
        if Z is None:
            _raise_short_theta(bound.latency.name, "a Weibull")
        else:
            _raise_short(bound, Z, shapes.of, lives[shapes.life])
    if Z is not None:
        return _short_mixture(bound, data, layout, params, Z)
    if not layout.life.size and bound.links[-1] == "log":
        return _short_promotion_time(bound, data, layout)
    return False


def _newton(neg_ll: Any, at: npt.NDArray, size: float) -> "npt.NDArray | None":
    """The stationary point of ``neg_ll`` that Newton's method reaches from
    ``at``, one where it curves up; ``None`` for none."""
    both, second = value_and_grad(neg_ll), hessian(neg_ll)
    value, g = both(at)
    for _ in range(100):
        if not (onp.isfinite(value) and onp.all(onp.isfinite(g))):
            return None
        H = onp.atleast_2d(second(at))
        if not onp.all(onp.isfinite(H)):
            return None
        w, V = onp.linalg.eigh(0.5 * (H + H.T))
        if not w[-1] > 0:
            return None
        curved = w[0] > 1e-12 * w[-1]
        step = -V @ ((V.T @ g) / onp.maximum(onp.abs(w), 1e-8 * w[-1]))
        decrement = float(-g @ step)
        if curved and decrement < 1e-20 * size:
            return at
        for _ in range(40):
            new = at + step
            value_new, g_new = both(new)
            if onp.isfinite(value_new) and value_new <= value + 1e-13 * abs(
                value
            ):
                break
            step = 0.5 * step
        else:
            return at if curved and decrement < 1e-16 * size else None
        at, value, g = new, value_new, g_new
    return None


def _short_mixture(
    bound: Any,
    data: Any,
    layout: Any,
    params: npt.NDArray,
    Z: npt.NDArray,
) -> bool:
    family = family_of(bound.latency)
    share = groups_of(layout.Z_share)
    if family not in ("Exponential_", "Gamma_", "LogNormal_") or share is None:
        return False
    lives = layout.Z_life
    if family != "LogNormal_":
        if groups_of(lives) is None:
            return False
    # each group of the share has one life
    for g in range(len(share.rows)):
        if onp.ptp(lives[share.of == g], axis=0).any():
            return False
    x = onp.asarray(data.x, dtype=float)
    n = onp.asarray(data._likelihood_counts(), dtype=float)
    failed, of, G = onp.asarray(data.mask_o), share.of, len(share.rows)
    k, m = layout.k, lives.shape[1]
    scale = 1 if family == "Gamma_" else 0
    log_life = family != "LogNormal_"
    with onp.errstate(all="ignore"):
        eta = _links.link(bound.links[-1], params[k])
        coefs = onp.r_[eta, params[layout.share]]
        p = onp.asarray(_links.inverse(bound.links[-1], share.rows @ coefs))
    if not onp.all(onp.isfinite(p)):
        return False
    lead = onp.log(params[scale]) if log_life else params[scale]
    life = onp.r_[lead, params[layout.life]]
    shape = onp.log(onp.delete(params[:k], scale))
    at_one = p > 0.99

    def latency(v: Any) -> list:
        lead = np.dot(lives, v[:m])
        lead = np.exp(lead) if log_life else lead
        rest = [np.exp(s) for s in v[m : m + shape.size]]
        return [*rest, lead] if scale else [lead, *rest]

    for _ in range(G + 1):
        if not at_one.any():
            return False
        free = onp.flatnonzero(~at_one)
        inside = onp.isin(of, free)
        place = onp.searchsorted(free, onp.where(inside, of, 0))
        place = onp.minimum(place, max(free.size - 1, 0))

        def neg_ll(
            v: Any, inside: Any = inside, place: Any = place, free: Any = free
        ) -> Any:
            lat = latency(v)
            log_S = bound.latency.log_sf(x, *lat)
            fail = bound.latency.log_df(x, *lat)
            run = log_S
            if free.size:
                e = v[m + shape.size :][place]
                log_p, log_q = -np.logaddexp(0, -e), -np.logaddexp(0, e)
                fail = fail + np.where(inside, log_p, 0.0)
                run = np.where(
                    inside, np.logaddexp(log_q, log_p + log_S), log_S
                )
            return -np.sum(n * np.where(failed, fail, run))

        e = onp.log(p[free]) - onp.log1p(-p[free])
        with onp.errstate(all="ignore"):
            v = _newton(neg_ll, onp.r_[life, shape, e], float(n.sum()))
            if v is None:
                return False
            odds = onp.expm1(-bound.latency.log_sf(x, *latency(v)))
        taken = onp.where(failed, n, -n * onp.where(failed, 0.0, odds))
        slopes = onp.bincount(of, weights=taken, minlength=G)
        clear = _CLEAR * onp.bincount(of, weights=n, minlength=G)
        life, shape = v[:m], v[m : m + shape.size]
        p = onp.ones(G)
        p[free] = 1.0 / (1.0 + onp.exp(-v[m + shape.size :]))
        if onp.any(p[free] > 1 - 1e-9):
            at_one = at_one | (p > 1 - 1e-9)
            continue
        down = at_one & (slopes <= clear)
        if onp.any(slopes[at_one] > clear[at_one]) and not down.any():
            _raise_short(bound, Z, share.of, at_one)
        if not onp.any(slopes[down] < -clear[down]):
            return not onp.any(slopes[at_one] > clear[at_one])
        worst = int(onp.argmin(onp.where(at_one, slopes / clear, onp.inf)))
        at_one = at_one.copy()
        at_one[worst] = False
        p[worst] = 0.9
    return False


def _raise_short(
    bound: Any, Z: npt.NDArray, of: npt.NDArray, at_one: npt.NDArray
) -> None:
    law, G = bound.latency.name, len(at_one)
    where = "the follow-up is too short to show units that never fail"
    if at_one.sum() == G:
        raise NoFiniteMaximumError(
            f"{_START}{where}: the likelihood "
            "keeps increasing as the share that never fails runs "
            f"to 0, where the plain {law} regression is the best fit. "
            f"{_instead(bound)}"
        )
    named = [
        _group(bound, Z[int(onp.argmax(of == g))])
        for g in onp.flatnonzero(at_one)
    ]
    one = "group" if len(named) == 1 else "groups"
    raise NoFiniteMaximumError(
        f"{_START}{where} in the {one} with {' or '.join(named)}: the "
        "likelihood keeps increasing as the "
        f"share that never fails there runs to 0. Follow the {one} for "
        "longer; or, if one share can hold for all groups, leave the "
        "covariates off lfp_p (covariates={...}), which has a best fit where "
        "all groups together level off; or fit the life alone "
        f"({_alone(bound)})."
    )


def _group(bound: Any, row: npt.NDArray) -> str:
    """A group by the covariates of the share, in the user's names."""
    columns = [int(j) for j in bound._require_positions()[-1]]
    values = [f"{row[j]:.6g}" for j in columns]
    names = fit_columns()
    if names is None:
        return f"Z = [{', '.join(values)}]"
    return ", ".join(f"{names[j]} = {v}" for j, v in zip(columns, values))


def _short_promotion_time(bound: Any, data: Any, layout: Any) -> bool:
    """The limit is a proportional hazards regression of a Weibull (of an
    Exponential), as ``theta`` grows and the latency's scale with it."""
    family = family_of(bound.latency)
    if family not in ("Exponential_", "Gamma_", "LogNormal_"):
        return False
    x = onp.asarray(data.x, dtype=float)
    n = onp.asarray(data._likelihood_counts(), dtype=float)
    failed, X = onp.asarray(data.mask_o), layout.Z_share
    keep = n > 0
    x, n, failed, X = x[keep], n[keep], failed[keep], X[keep]
    # in the unit of time in which the mean log age is 0
    y = onp.log(x)
    y = y - y.mean()
    R, c = float(n[failed].sum()), X.shape[1]
    fixed = family == "Exponential_"

    def neg_ll(v: Any) -> Any:
        b = 1.0 if fixed else np.exp(v[c])
        eta = np.dot(X, v[:c]) + b * y
        return np.sum(n * np.exp(eta)) - np.sum(
            (n * failed) * (eta + np.log(b))
        )

    start = onp.zeros(c + (not fixed))
    start[0] = onp.log(R / float(n @ onp.exp(y)))
    with onp.errstate(all="ignore"):
        v = _newton(neg_ll, start, float(n.sum()))
        if v is None:
            return False
        b = 1.0 if fixed else float(onp.exp(v[c]))
        H = n * onp.exp(X @ v[:c] + b * y)
    if family == "LogNormal_":
        run, fell = y**2 - 2.0 * y / b + 2.0 / b**2, y**2
    else:
        run, fell = onp.exp(y) * b / (b + 1.0), onp.exp(y)
    up, down = float(H @ run), float((n * failed) @ fell)
    # The limit is beaten where ``up`` is the larger: there is a best fit
    # then, though ``theta`` there can be too large for a search to reach. So
    # that there is none is not to be said, as at a tie.
    if not down - up > _CLEAR * (up + down):
        return True
    limit = "an Exponential" if fixed else "a Weibull"
    _raise_short_theta(bound.latency.name, limit)


def _raise_short_theta(law: str, limit: str) -> NoReturn:
    raise NoFiniteMaximumError(
        f"{_START}the follow-up is too short to show units that never "
        "fail (it has no plateau at its end): the likelihood keeps "
        "increasing as theta grows without bound and the "
        f"cure fraction exp(-theta) runs to 0, towards {limit} proportional "
        f"hazards model. Fit that ({limit.split()[-1]}PH). A cured share "
        "needs a longer follow-up, until failures have stopped with units "
        "still running, or knowledge from elsewhere: a prior on theta, "
        "fit_bayes(..., priors={'theta': surpyval.prior.between(0.5, 3)})."
    )


# -- the units that worked ----------------------------------------------------


class _Latency(NamedTuple):
    """The latency's regression, as ``refuse_no_maximum`` asks for one."""

    dist: Any
    param_map: dict


def refuse_latency(
    bound: Any, data: Any, held: dict, zeros: npt.NDArray
) -> None:
    """Refuse a zero-inflated regression whose units that worked (all but
    ``zeros``) have no maximum under the latency's accelerated failure time
    regression, where the likelihood is the product of that one's and of the
    share's."""
    latency = bound.latency
    names = list(bound.parameter_names)
    coefs = bound._coefficient_names(None)
    life = 1 if family_of(latency) == "Gamma_" else 0
    default = _links.default_link(bound.bounds[life])
    if bound.links[life] != default or not _ages_known(data):
        return
    at, columns, called = 0, [], []
    for i, cols in enumerate(bound._require_positions()):
        for col in cols:
            if i == life:
                columns.append(col)
                called.append(coefs[at])
            elif i < len(names) - 1:
                # covariates on the shape
                return
            at += 1
    x = onp.asarray(data.x, dtype=float)
    low = x[:, 0] if x.ndim == 2 else x
    worked = data[~zeros & (low > 0)]
    if not len(worked.c):
        return
    kept = {k: v for k, v in held.items() if k in names[:-1] or k in called}
    try:
        refuse_no_maximum(
            _Latency(latency, {name: i for i, name in enumerate(names[:-1])}),
            ACCELERATED_FAILURE_TIME,
            worked,
            onp.asarray(worked.Z, dtype=float)[:, columns],
            kept,
            {name: j for j, name in enumerate(called)},
            True,
            None,
        )
    except NoFiniteMaximumError:
        _in_the_common_words(bound, data, held, cured=False)
        raise
