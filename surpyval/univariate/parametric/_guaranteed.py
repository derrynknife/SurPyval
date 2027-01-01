"""The bounds that hold at least their level (``method="guaranteed"`` on
``cb``, ``quantile_cb`` and ``param_cb`` of a Weibull fitted by maximum
likelihood).

In plain words
--------------
A likelihood-ratio bound keeps every value that the data do not reject, by a
cut-off, 3.84 at 95%, that is right for many units. With few it is not, and
the bound holds the true value less often than it says. Here the cut-off is
worked out from the data at hand, so that the bound holds the true value *at
least* as often as it says, with any number of units. It is wider: for the
shape about twice the likelihood-ratio bound, and for an early quantile of few
units several times.

The units are dealt at random into five parts. Each part makes a guess at the
Weibull from its own units alone, and the units of the other parts say how
likely they are under that guess. A guess that never saw those units can beat
the true Weibull on them by a factor of 20 no more than once in 20 times, on
average over what can happen; and that is all that the argument needs. It is
the split likelihood ratio of Wasserman, Ramdas and Balakrishnan (2020),
"Universal inference", PNAS 117, 16880-16890.

The formula
-----------
With ``l`` the log-likelihood, ``B`` parts and ``q_k`` the mean likelihood of
the units outside part ``k`` over the guess of part ``k``, the values kept are
those of the Weibulls with

    2 (l_max - l(theta)) < c,
    c = 2 (l_max + B / (B - 1) (log(1 / alpha) - log of the mean over the
        deals of exp(the mean over k of log q_k))).

Each unit is outside all parts but one, so the mean over ``k`` of the
log-likelihood outside ``k`` is ``(B - 1) / B`` of the whole. A geometric mean
is no more than the mean, which makes the region a likelihood-ratio region,
and its ends are found as those are. The proof, and what it asks of the data,
is in ``docs/proofs/guaranteed_bounds.rst``.

Any guess at all keeps the promise: a poor one costs width and nothing else.
So nothing here hangs on how well the guess was worked out.

The deals
---------
The rows are kept in the order of their ages, and it is places in that order
that are dealt. The promise is then over the draw of the deals as well: one
deal of places that is used for every data set is a deal by age, which hangs on
what was seen. So a seed is not used as it is, nor is a generator. The deals
are drawn from ``random_state`` and the data together (:func:`_generator`), and
the same seed deals another data set in another way.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp, ndtr

from surpyval.utils.rng import as_generator
from surpyval.utils.validation import option_error
from surpyval.utils.warnings import caller_stacklevel

#: The parts that the units are dealt into. Fixed before any data are seen:
#: with 3 or 8 the bounds came out a few per cent wider.
PARTS = 5
#: How many times they are dealt, and for many units how many unit-deals
DEALS = 20
_UNIT_DEALS = 40_000
#: The units beyond which each is dealt by itself, and not in equal parts
_MANY = 100_000
#: A guess is a set of Weibulls about the part's own rough fit: a product of
#: two normal quadratures of so many points
_POINTS = 7
#: The pull on a guess: its log shape is Normal with this centre and spread,
#: and half a made-up failure is at its largest age
_CENTRE, _SPREAD, _MADE_UP = 0.3, 1.2, 0.5
#: The largest log of a cumulative hazard that is worked with
_MOST = 500.0


class Rows(NamedTuple):
    """The rows of a fit without truncation, by the logs of their ages:
    ``low`` and ``high`` (equal for an exact or a running unit), the kind
    ``c`` and the counts ``n``."""

    low: npt.NDArray
    high: npt.NDArray
    c: npt.NDArray
    n: npt.NDArray


def rows_of(data: dict) -> Rows:
    """The rows of ``data`` (``x``, ``c`` and ``n``).

    Examples
    --------
    >>> from surpyval.univariate.parametric._guaranteed import rows_of
    >>> rows_of({"x": [1.0, 2.0], "c": [0, 1], "n": [3, 1]}).low.round(4)
    array([0.    , 0.6931])
    """
    x = np.asarray(data["x"], dtype=float)
    ends = np.column_stack((x, x)) if x.ndim == 1 else x
    with np.errstate(divide="ignore"):
        low, high = np.log(ends).T
    c = np.asarray(data["c"], dtype=int)
    return Rows(low, high, c, np.asarray(data["n"], dtype=float))


def log_likelihoods(
    rows: Rows, u: npt.ArrayLike, w: npt.ArrayLike, ref: npt.ArrayLike
) -> npt.NDArray:
    """The log-likelihood of each row (the last axis), less what no parameter
    is in, under the Weibulls with the log shape ``u`` whose log cumulative
    hazard at the log age ``ref`` is ``w``.

    Examples
    --------
    >>> from surpyval.univariate.parametric._guaranteed import (
    ...     log_likelihoods, rows_of,
    ... )
    >>> rows = rows_of({"x": [1.0, 2.0], "c": [1, 0], "n": [1, 1]})
    >>> log_likelihoods(rows, 0.0, 0.0, 0.0).round(4)
    array([-1.    , -1.3069])
    """
    u, w, ref = (np.asarray(v, dtype=float)[..., None] for v in (u, w, ref))
    shape = np.exp(u)
    left, between = rows.c == -1, rows.c == 2
    at = np.where(left, rows.high, rows.low)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # (an interval from 0 is a failure before its end)
        z = np.clip(shape * (at - ref) + w, -1e250, _MOST)
        hazard = np.exp(z)
        out = np.where(rows.c == 0, u + z - hazard, -hazard)
        if left.any():
            out = np.where(left, _log_chance(z), out)
        if between.any():
            end = np.clip(shape * (rows.high - ref) + w, -1e250, _MOST)
            gap = np.maximum(np.exp(end) - hazard, 0.0)
            small = shape * (rows.high - rows.low) < 1e-3
            near = hazard * np.expm1(
                np.minimum(shape * (rows.high - rows.low), 1.0)
            )
            with np.errstate(divide="ignore"):
                log_gap = np.log(np.where(small, near, gap))
            found = np.where(
                np.isneginf(rows.low), _log_chance(end), -hazard
            ) + np.where(np.isneginf(rows.low), 0.0, _log_chance(log_gap))
            out = np.where(between, found, out)
    return np.maximum(out, -1e250)


def _log_chance(z: npt.NDArray) -> npt.NDArray:
    """``log(1 - exp(-exp(z)))``."""
    with np.errstate(divide="ignore"):
        return np.where(z < -35.0, z, np.log(-np.expm1(-np.exp(z))))


def _deal(rows: Rows, deals: int, rng: np.random.Generator) -> npt.NDArray:
    """The units of each row in each part of each deal: (deals * parts) by
    rows. The units are dealt with no eye on their ages."""
    units = int(rows.n.sum())
    parts = min(PARTS, units)
    if units > _MANY:
        out = rng.multinomial(rows.n.astype(int), [1 / parts] * parts, None)
        more = [out] + [
            rng.multinomial(rows.n.astype(int), [1 / parts] * parts)
            for _ in range(deals - 1)
        ]
        return np.concatenate([one.T for one in more]).astype(float)
    row = np.repeat(np.arange(len(rows.n)), rows.n.astype(int))
    hands = []
    for _ in range(deals):
        part = rng.permutation(units) % parts
        flat = np.bincount(part * len(rows.n) + row, None, parts * len(rows.n))
        hands.append(flat.reshape(parts, -1))
    return np.concatenate(hands).astype(float)


def _guesses(rows: Rows, held: npt.NDArray) -> tuple:
    """For each line of ``held`` (the units of a part), the points of its
    guess, ``(u, w, ref)``, each parts by points; from those units alone."""
    age = np.where(rows.c == 1, rows.low, rows.high)
    ref = np.where(held > 0, age, -np.inf).max(axis=1)
    ref = np.where(np.isfinite(ref), ref, 0.0)

    def height(u: npt.NDArray, w: npt.NDArray) -> npt.NDArray:
        # u, w: points by parts
        each = log_likelihoods(rows, u, w, ref)
        pull = -0.5 * ((u - _CENTRE) / _SPREAD) ** 2
        made_up = _MADE_UP * (w - np.exp(np.minimum(w, _MOST)))
        return np.einsum("...kr,kr->...k", each, held) + pull + made_up

    step = 1e-3
    du = step * np.array([0, 1, -1, 0, 0, 1, -1])[:, None]
    dw = step * np.array([0, 0, 0, 1, -1, 1, -1])[:, None]

    def slopes(u: npt.NDArray, w: npt.NDArray) -> tuple:
        h = height(u + du, w + dw)
        gu, gw = (h[1] - h[2]) / (2 * step), (h[3] - h[4]) / (2 * step)
        uu = (h[1] + h[2] - 2 * h[0]) / step**2
        ww = (h[3] + h[4] - 2 * h[0]) / step**2
        uw = (h[5] + h[6] - 2 * h[0]) / step**2
        uw = 0.5 * (uw - uu - ww)
        # (where it does not bend down every way, it is made to)
        top = 0.5 * (uu + ww) + np.hypot(0.5 * (uu - ww), uw)
        less = np.maximum(top + 1e-3 * (np.abs(uu) + np.abs(ww)) + 1e-9, 0.0)
        uu, ww = uu - less, ww - less
        det = uu * ww - uw**2
        return h[0], gu, gw, uu, uw, ww, det

    u, w = np.full(len(held), _CENTRE), np.zeros(len(held))
    halves = 0.5 ** np.arange(0, 24, 2)[:, None]
    # (each part stops by itself: when it does may not hang on the others,
    # which are its judges)
    going = np.ones(len(held), dtype=bool)
    for _ in range(40):
        now, gu, gw, uu, uw, ww, det = slopes(u, w)
        mu, mw = -(ww * gu - uw * gw) / det, -(uu * gw - uw * gu) / det
        size = np.minimum(1.0, 3.0 / np.maximum(np.hypot(mu, mw), 1e-300))
        tried = height(u + halves * size * mu, w + halves * size * mw)
        best = np.argmax(tried, axis=0)
        gain = tried[best, np.arange(len(u))] > now
        move = np.where(going & gain, halves[best, 0] * size, 0.0)
        u, w = u + move * mu, w + move * mw
        going &= move * np.hypot(mu, mw) >= 1e-6
        if not going.any():
            break
    _, _, _, uu, uw, ww, det = slopes(u, w)
    # The spread: the inverse of the bend, and its root
    a, b, d = -ww / det, uw / det, -uu / det
    first = np.sqrt(a)
    second, third = b / first, np.sqrt(np.maximum(d - b**2 / a, 0.0))
    nodes, _ = np.polynomial.hermite_e.hermegauss(_POINTS)
    p, q = (v.ravel() for v in np.meshgrid(nodes, nodes, indexing="ij"))
    return (
        u[:, None] + first[:, None] * p,
        w[:, None] + second[:, None] * p + third[:, None] * q,
        np.broadcast_to(ref[:, None], (len(ref), len(p))),
    )


def _log_weights() -> npt.NDArray:
    """The logs of the weights of a guess's points, which add to 1."""
    _, weight = np.polynomial.hermite_e.hermegauss(_POINTS)
    both = np.multiply.outer(weight, weight).ravel()
    return np.log(both / both.sum())


def _generator(rows: Rows, random_state: Any) -> np.random.Generator:
    """The generator of the deals of ``rows``: what ``random_state`` gives,
    mixed with the data. Of the data it takes the logs of the ages from the
    last one on, to six places, so that the unit of time changes nothing."""
    drawn = as_generator(random_state).integers(0, 2**32, 4)
    ages = np.concatenate((rows.low, rows.high))
    last = ages[np.isfinite(ages)].max(initial=-np.inf)
    parts = np.round(ages - (last if np.isfinite(last) else 0.0), 6) + 0.0
    told = hashlib.sha256(parts.astype("<f8").tobytes())
    told.update(rows.c.astype("<i8").tobytes())
    told.update(rows.n.astype("<f8").tobytes())
    words = np.frombuffer(told.digest(), dtype="<u4")
    return np.random.default_rng([*drawn.tolist(), *words.tolist()])


def log_evidence(rows: Rows, random_state: Any = None) -> float:
    """``log mean_r exp(mean_k log q_rk)``: how likely the units are under
    guesses that never saw them.

    Examples
    --------
    >>> from surpyval.univariate.parametric._guaranteed import (
    ...     log_evidence, rows_of,
    ... )
    >>> rows = rows_of({"x": [3, 5, 6, 8.0], "c": [0] * 4, "n": [1] * 4})
    >>> log_evidence(rows, 1) < 0
    True
    """
    units = int(rows.n.sum())
    deals = int(np.clip(_UNIT_DEALS // units, 2, DEALS))
    held = _deal(rows, deals, _generator(rows, random_state))
    u, w, ref = _guesses(rows, held)
    judged = rows.n - held
    weights = _log_weights()
    q = np.empty(len(held))
    # (a few guesses at a time: many rows take much room)
    for k in range(len(held)):
        each = log_likelihoods(rows, u[k], w[k], ref[k])
        q[k] = logsumexp(weights + each @ judged[k])
    means = q.reshape(deals, -1).mean(axis=1)
    return float(logsumexp(means) - np.log(deals))


def cut_off(
    rows: Rows,
    alpha: float,
    params: npt.ArrayLike,
    random_state: Any = None,
    evidence: "float | None" = None,
) -> float:
    """The ``c`` of the region ``2 (l_max - l(theta)) < c`` that holds the
    true Weibull with a chance of at least ``1 - alpha``; ``l_max`` is the
    log-likelihood at ``params``, the scale and the shape of the fit, and
    ``evidence`` that of ``log_evidence`` where it is known already.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.univariate.parametric._guaranteed import (
    ...     cut_off, rows_of,
    ... )
    >>> model = Weibull.fit([3, 5, 6, 8, 9, 12])
    >>> c = cut_off(rows_of(model.data), 0.05, model.params, 1)
    >>> 10 < c < 30
    True
    """
    scale, shape = np.asarray(params, dtype=float)
    top = log_likelihoods(rows, np.log(shape), 0.0, np.log(scale)) @ rows.n
    parts = min(PARTS, int(rows.n.sum()))
    lift = parts / (parts - 1)
    if evidence is None:
        evidence = log_evidence(rows, random_state)
    return 2.0 * float(top + lift * (-np.log(alpha) - evidence))


def level_for(cut: float, bound: str) -> float:
    """The ``alpha_ci`` at which a likelihood-ratio bound has the cut-off
    ``cut``.

    Examples
    --------
    >>> from surpyval.univariate.parametric._guaranteed import level_for
    >>> round(level_for(3.841458820694124, "two-sided"), 6)
    0.05
    """
    one = float(ndtr(-np.sqrt(cut)))
    return 2.0 * one if bound == "two-sided" else one


#: What it is offered of: what the data's likelihood-ratio region is worked
#: out for with no search
ON = ("sf", "ff", "Hf")

_STOPPED_AT_A_FAILURE = (
    "Nothing was seen after the last failure, at {last:g}, and a unit was "
    "still running then. If the test was stopped because that unit failed, "
    "the promise of method='guaranteed' (at least its level) has not been "
    "worked out for it: use method='exact', which holds its level on a test "
    "that was stopped at a failure with no unit taken out before. If it was "
    "stopped at an age that was set beforehand, this bound is right as it is."
)


def refusal(model: Any) -> "tuple[str, str] | None":
    """Why ``model`` has no guaranteed bound and what to use instead, or
    ``None`` where it has one."""
    instead = "method='lr', which holds about its level"
    if model.dist.name != "Weibull":
        return "it is built for a Weibull alone so far", "another method"
    if model.method == "MPP":
        return (
            "it is built on the likelihood, which a probability-plotting fit "
            "(how='MPP') does not use",
            "how='MLE', or method='pivotal' on this fit",
        )
    if model.data is None or model.method != "MLE":
        return (
            "it is worked out from the data of a maximum-likelihood fit",
            "a fit with how='MLE' (and to save it, to_dict(with_data=True))",
        )
    if not model._plain():
        return (
            "an offset, limited-failure proportion, zero-inflation fraction "
            "or hazard ratio is one more unknown, and it is not built with "
            "one",
            instead,
        )
    if model._user_fixed_idx():
        return "it is not built for a fit with a parameter fixed", instead
    counts = np.asarray(model.data["n"], dtype=float)
    if model.weighted or (counts != np.round(counts)).any():
        return (
            "it deals whole units into parts, and these rows have weights",
            "method='wald' (the robust covariance)",
        )
    if np.isfinite(np.asarray(model.data["t"], dtype=float)).any():
        return "it is not built for truncated data yet", instead
    if counts.sum() < 2:
        return "it needs two units or more, and there is one", instead
    return None


def refused(model: Any, what: str) -> ValueError:
    """The error of the bound method ``what`` of ``model`` where it has no
    guaranteed bound."""
    why, use = refusal(model) or (
        "it is built for the parameters, the quantiles and on='sf', 'ff' "
        "and 'Hf' of cb",
        "one of those, or method='lr', which holds about its level",
    )
    return ValueError(
        f"{model.dist.name}.{what}(method='guaranteed') has no bound here: "
        f"{why}. Use {use}."
    )


def _warn_if_stopped_at_a_failure(rows: Rows) -> None:
    """Warn where nothing was seen after the last failure, and a unit was
    still running at its age."""
    if not ((rows.c == 0) | (rows.c == 1)).all():
        return
    running, failed = rows.low[rows.c == 1], rows.low[rows.c == 0]
    if not running.size or not failed.size:
        return
    last = failed.max()
    if running.max() != last:
        return
    warnings.warn(
        _STOPPED_AT_A_FAILURE.format(last=float(np.exp(last))),
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _kept_evidence(model: Any, rows: Rows, random_state: Any) -> float:
    """:func:`log_evidence`, drawn once for a model and a seed, or once with
    none: the bounds of a model are then ends of one region, and hold the
    truth together. A generator is asked anew at each call."""
    if random_state is not None and not isinstance(
        random_state, (int, np.integer)
    ):
        return log_evidence(rows, random_state)
    kept = model._guaranteed_draws
    if kept is None:
        kept = model._guaranteed_draws = {}
    key = None if random_state is None else int(random_state)
    if key not in kept:
        kept[key] = log_evidence(rows, random_state)
    return kept[key]


def _level(
    model: Any, what: str, alpha_ci: float, bound: str, random_state: Any
) -> float:
    """The ``alpha_ci`` at which the likelihood-ratio bound of ``model`` is
    the guaranteed one at ``alpha_ci``; or the refusal."""
    if refusal(model) is not None:
        raise refused(model, what)
    rows = rows_of(model.data)
    _warn_if_stopped_at_a_failure(rows)
    order = [model.param_map["alpha"], model.param_map["beta"]]
    params = np.asarray(model.params, dtype=float)[order]
    evidence = _kept_evidence(model, rows, random_state)
    cut = cut_off(rows, alpha_ci, params, evidence=evidence)
    # (never within the region of the ordinary bound, which a region that
    # the data leave empty would be)
    least = float(ndtr(-np.sqrt(max(cut, 0.0))))
    one = min(least, alpha_ci / 2.0)
    return 2.0 * one if bound == "two-sided" else one


def cb(
    model: Any,
    t: npt.NDArray,
    on: str,
    alpha_ci: float,
    bound: str,
    random_state: Any = None,
) -> npt.NDArray:
    """``cb(method="guaranteed")``."""
    on = {"R": "sf", "F": "ff"}.get(on, on)
    if on not in ON:
        if on in ("hf", "df"):
            raise ValueError(
                f"Weibull.cb(on={on!r}, method='guaranteed') has no bound: "
                "it is built for on='sf', 'ff' and 'Hf', the quantiles and "
                "the parameters. Use one of those, or method='lr', which "
                "holds about its level."
            )
        raise option_error("on", on, ON)
    level = _level(model, "cb", alpha_ci, bound, random_state)
    return model._cb_lr(t, on, level, bound)


def quantile_cb(
    model: Any,
    probs: npt.NDArray,
    alpha_ci: float,
    bound: str,
    random_state: Any = None,
) -> npt.NDArray:
    """``quantile_cb(method="guaranteed")``."""
    level = _level(model, "quantile_cb", alpha_ci, bound, random_state)
    return model._lr_summary("qf", probs, level, bound)


def param_cb(
    model: Any,
    name: str,
    alpha_ci: float,
    bound: str,
    random_state: Any = None,
) -> npt.NDArray:
    """``param_cb(method="guaranteed")``."""
    level = _level(model, "param_cb", alpha_ci, bound, random_state)
    model._resolve_param_name(name)  # (an unknown name is refused)
    return model._param_cb_lr(name, level, bound)
