"""Whether the likelihood that a copula fit maximises is proven to have a
highest point.

:func:`maximum_exists` says so of a fitted model: ``True``, ``False`` with the
reason, or ``None`` where neither is proven. What is meant by the likelihood
depends on the fit: with ``how="IFM"`` that of the copula's own parameters, the
margins held as they were fitted (whether each margin's has one is the
margin's); with ``how="MLE"`` that of all the parameters together. The
arguments in full are in ``research/best_answer/copulas/more_series.md``.

*One number* (the families of two series, and the Clayton, Gumbel, Frank and
Joe of more): the log-likelihood is continuous, so it has a highest point where
some parameter is above its limit at each end that is not a copula of the
family (``_proof``, ``_proof_nd``). At such an end the series are perfectly
dependent, and one row that cannot be there is enough (:func:`rules_out`).
Without one, each row's likelihood goes there as a power of the parameter, and
the sum of the powers decides (:mod:`_powers`): above 0 there is none, below it
there is one. Where it is 0 every row may be likeliest there, and then there is
none, or the values decide.

*The Gaussian of more series*: where the scores of the rows observed in every
series are not all in one plane through the origin (``_proof_gaussian``).

*The Student-t of two series* (:func:`student_t`). Call a row observed in both
series *tied* where ``u = v``. As ``rho`` tends to 1 its density grows as ``(1
- rho^2)^(-1/2)``, whatever ``nu``, and that of a row that is not tied, nor
opposite (``u + v = 1``), falls as ``(1 - rho^2)^((nu + 1)/2)``. As ``nu``
tends to 0 the first grows as ``1/nu`` at most, and the second falls as
``e^(-d/nu)``, as the smaller of its scores is a share ``e^(-d/nu)`` of the
larger. So

- where the tied rows outnumber those that cannot hold at the comonotone
  copula, and those observed in neither series that share one point with it,
  the likelihood has no bound: take ``nu`` small;
- where the rows neither tied nor opposite outnumber the tied, and the
  opposite, it falls without bound towards ``rho = +-1`` and ``nu = 0``. What
  is left is ``nu`` without end, the Gaussian. So there is a maximum over the
  Student-t copulas *and the Gaussian*; and one at a finite ``nu`` where a
  Student-t copula is likelier than every Gaussian.

*Margins and copula together* (:func:`joint`), for margins that are each a
location and a scale on ``x`` or on ``log x``, of one kind of law, and rows
with any censoring. Of the ``N`` rows observed in both series, let ``m`` be the
most that lie on one line in those coordinates. Where ``N > 2 m`` there is a
maximum. A density that runs off gains at most ``N log(1/D)``, ``D`` the sum
over the rows of a distance between ``u`` and ``v``; margins that bring ``D``
near 0 put at most ``m`` rows on the line ``u = v`` and the rest, more than
half, where ``u`` and ``v`` are both within ``D`` of 0 or 1. There the two
margins' densities lose ``2 log(1/D)`` for each. With ``N <= 2 m`` there may be
none: of three rows, two are on one line.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils import maximum_check
from surpyval.utils.maximum_check import Existence, existence, measure_of

from . import _powers, _proof, _proof_dependence, _proof_gaussian, _proof_nd


def rules_out(dims: list, weights: Any, turned: tuple = ()) -> bool:
    """Whether some row cannot be where all series are at one probability (the
    series of ``turned`` seen from their other end): what it says of the series
    leaves none that they could share. Never where a window leaves none
    either, as its mass divides.

    The likelihood then falls without bound as a family of one number tends to
    that perfect dependence: such a row falls as ``e^(-theta d)`` (for the
    Gaussian faster), ``d`` its distance from there, while the others rise as
    powers of ``theta`` at most.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate.parametric.copula._existence import (
    ...     rules_out,
    ... )
    >>> u, v = np.array([0.2, 0.5]), np.array([0.2, 0.6])
    >>> dims = [
    ...     {"c": np.zeros(2), "u": p, "ulo": p, "uhi": p, "ul": 0 * p,
    ...      "ur": 0 * p + 1, "has_trunc": False}
    ...     for p in (u, v)
    ... ]
    >>> rules_out(dims, [1, 1]), rules_out(dims, [1, 0])
    (True, False)
    """
    n = np.asarray(weights, dtype=float)
    ends: list = [[], [], [], []]
    for d, dim in enumerate(dims):
        c, u = np.asarray(dim["c"]), np.asarray(dim["u"], dtype=float)
        low = np.where(c == -1, 0.0, np.where(c == 2, dim["ulo"], u))
        high = np.where(c == 1, 1.0, np.where(c == 2, dim["uhi"], u))
        ul, ur = np.asarray(dim["ul"], float), np.asarray(dim["ur"], float)
        if d in turned:
            low, high, ul, ur = 1.0 - high, 1.0 - low, 1.0 - ur, 1.0 - ul
        for kept, value in zip(ends, (low, high, ul, ur)):
            kept.append(value)
    low, high, ul, ur = (np.stack(e) for e in ends)
    apart = low.max(axis=0) - high.min(axis=0)
    shared = ur.min(axis=0) - ul.max(axis=0)
    counted = n > 0
    if (
        any(d["has_trunc"] for d in dims)
        and not (shared[counted] > _proof._APART).all()
    ):
        return False
    return bool((apart[counted] > _proof._APART).any())


def by(*numbers: int) -> str:
    """The theorems of ``docs/proofs/copulas.rst`` by which a claim holds."""
    named = " and ".join(str(n) for n in numbers)
    return f"proofs/copulas: Theorem{'s' * (len(numbers) > 1)} {named}"


_RULED_OUT = "some row cannot be where the dependence is perfect"
_FEWER = (
    "towards perfect dependence the rows whose likelihood falls outweigh "
    "those whose likelihood grows"
)


def falls_by_powers(dims: list, weights: Any, turned: tuple = ()) -> bool:
    """Whether the likelihood falls without bound towards perfect dependence
    though every row can be there (:mod:`_powers`)."""
    return not _powers.windowed(dims) and (
        _powers.total(dims, weights, turned) < 0
    )


def _ends(family: Any, dims: list, weights: Any, theta: float) -> Existence:
    """For a family of two series with one number."""
    way = _proof.runs_off(family, dims, weights)
    if way is not None:
        return Existence(False, f"the likelihood keeps rising: {way}", by(1))
    base = getattr(family, "base", family)
    if base.name == "AMH":
        return Existence(True, "the parameter's range is closed", by(2))
    # Each end of the family that is no copula of it, by a row that it rules
    # out, or else by values
    open_, fewer = [], False
    for sign in base.dependence_limits:
        turned = _proof.turned_of(family, sign)
        if rules_out(dims, weights, turned):
            continue
        if falls_by_powers(dims, weights, turned):
            fewer = True
            continue
        open_.append(sign)
    if not open_:
        return Existence(True, _FEWER if fewer else _RULED_OUT, by(1))
    mirrored = base.name == "Frank" and theta < 0
    problem = _proof.Problem(family, dims, weights, mirrored)
    problem.work.left = np.inf
    if not problem.known:
        return Existence(None, "a window with a right end")
    t = float(np.arctanh(theta)) if problem.gaussian else abs(float(theta))
    with np.errstate(all="ignore"):
        here, error = problem.value(t)
        level = here - error
        try:
            for sign in open_:
                if problem.gaussian:
                    _proof._far_end(problem, t, sign, level)
                elif (sign < 0) == mirrored:
                    _proof._far_end(problem, t, 1, level)
                else:
                    other = _proof.Problem(
                        family, dims, weights, not mirrored, problem.work
                    )
                    _proof._far_end(other, 0.0, 1, level)
        except _proof._Stopped:
            return Existence(None, "no value is shown to be above the limit")
    why = "the likelihood is lower towards every end"
    # (one end may be settled by a row, and the other by values)
    apart = len(open_) < len(base.dependence_limits)
    return Existence(True, why, by(1, 5) if apart else by(5))


def mostly_tied(family: Any, dims: list, weights: Any) -> str | None:
    """``"tied+"`` or ``"tied-"`` where the likelihood of a Student-t copula of
    two series is proven to have no bound as ``rho`` tends to 1, or -1, by the
    first argument of the module's docstring; else ``None``."""
    from .elliptical import StudentTCopula

    if type(family) is not StudentTCopula:
        return None
    n = np.asarray(weights, dtype=float)
    for turned, mark in (((), "+"), ((1,), "-")):
        # (a row at an end of what it says of the other series keeps a
        # chance; a window's mass is at most 1, and divides)
        p = _powers.powers(dims, turned)
        if math.fsum(np.r_[n[p > 0], -n[(n > 0) & ~(p >= 0)]]) > 0:
            return "tied" + mark
    return None


def student_t(
    family: Any, dims: list, weights: Any, params: Any = None
) -> Existence:
    """For the Student-t copula of two series (the module's docstring);
    ``params`` the fit's ``(rho, nu)``."""
    n = np.asarray(weights, dtype=float)
    counted = n > 0
    way = _proof.runs_off(family, dims, weights) or mostly_tied(
        family, dims, weights
    )
    if way is not None:
        why = f"the likelihood keeps rising: {way}"
        return Existence(False, why, by(15 if way[:5] == "limit" else 9))
    if any(d["has_trunc"] for d in dims):
        return Existence(None, "a truncation window")
    both = counted & (dims[0]["c"] == 0) & (dims[1]["c"] == 0)
    u, v = (np.asarray(d["u"], dtype=float)[both] for d in dims)
    tied = float(n[both][np.abs(u - v) <= _proof._APART].sum())
    opposite = float(n[both][np.abs(u + v - 1.0) <= _proof._APART].sum())
    plain = float(n[both].sum()) - tied - opposite
    if not plain > max(tied, opposite) * (1.0 + _APART):
        return Existence(None, "too few rows observed in both series")
    if params is None or not np.isfinite(params).all():
        return Existence(
            None, "one exists over the t copulas and the Gaussian"
        )
    from .elliptical import Gaussian

    zero = [{**d, "logf": np.zeros_like(d["logf"])} for d in dims]
    with np.errstate(all="ignore"):
        start = float(np.clip(params[0], -0.999, 0.999))
        limit = _proof.prove(Gaussian, dims, weights, start)
        here = -float(family.neg_ll(params, zero, n))
    if limit is not None and limit.short_by is not None:
        top = -float(Gaussian.neg_ll([limit.theta], zero, n))
        if here > top + limit.short_by + _DIGITS * (1.0 + abs(top)):
            return Existence(
                True,
                "a Student-t copula is likelier than every Gaussian, and the "
                "likelihood is lower towards every other end",
                by(9, 5),
            )
    return Existence(
        None,
        "one exists over the t copulas and the Gaussian, their limit; no t "
        "copula is shown to be likelier than every Gaussian",
    )


#: The rounding of the Student-t's log-likelihood, as a share of its size.
_DIGITS = 1e-8


# -- margins and copula together --------------------------------------------
#: The margins that are a location and a scale: the kind of law, and whether
#: that is on ``log x``
_KINDS = {
    "Weibull": ("least", True),
    "Gumbel": ("least", False),
    "GumbelLEV": ("greatest", False),
    "LogNormal": ("normal", True),
    "Normal": ("normal", False),
    "LogLogistic": ("logistic", True),
    "Logistic": ("logistic", False),
}
#: Points this near to a line, as a share of their spread, count as on it
_ON_A_LINE = 1e-9
#: By what share one sum of weights has to be above another
_APART = 1e-12
_BLOCK = 400


def most_on_a_line(points: npt.NDArray, n: npt.NDArray) -> float:
    """A number that the count of ``points`` (weights ``n``) on any one line is
    not above. A large set is taken in blocks, whose counts add up.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate.parametric.copula._existence import (
    ...     most_on_a_line,
    ... )
    >>> points = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [5, 2.0]])
    >>> float(most_on_a_line(points, np.ones(5)))
    3.0
    """
    if len(points) > _BLOCK:
        half = len(points) // 2
        return most_on_a_line(points[:half], n[:half]) + most_on_a_line(
            points[half:], n[half:]
        )
    spread = np.ptp(points, axis=0)
    z = (points - points[0]) / np.where(spread > 0, spread, 1.0)
    best = 0.0
    for i in range(len(z)):
        d = z - z[i]
        size = np.hypot(d[:, 0], d[:, 1])
        same = size <= _ON_A_LINE
        here = float(n[same].sum())
        way = np.arctan2(d[~same, 1], d[~same, 0]) % np.pi
        near = 2.0 * _ON_A_LINE / size[~same]
        if not way.size:
            best = max(best, here)
            continue
        # How many of the ranges of directions share one: they begin and end
        lo, hi = way - near, way + near
        lo, hi = (np.r_[e, e + np.pi, e - np.pi] for e in (lo, hi))
        w = np.tile(n[~same], 3)
        at = np.r_[lo, hi]
        order = np.lexsort((np.r_[np.zeros(lo.size), np.ones(hi.size)], at))
        total = np.cumsum(np.r_[w, -w][order])
        best = max(best, here + float(total.max()))
    return best


def joint(family: Any, margins: list, data: Any) -> Existence:
    """For margins and copula fitted together (the module's docstring)."""
    if len(margins) != 2:
        return Existence(None, "three or more series: not known")
    if np.isfinite(data.t).any():
        return Existence(None, "truncated rows: not known")
    kinds = []
    for m in margins:
        name = getattr(getattr(m, "dist", None), "name", None)
        kind = _KINDS.get(str(name))
        plain = not (m.offset or m.lfp or m.zi or m._user_fixed_idx())
        if kind is None or not plain:
            return Existence(None, "a margin that is not a location and scale")
        kinds.append(kind)
    base = getattr(family, "base", family)
    if not _proof.covers(base):
        return Existence(None, f"the {family.name} copula: not known")
    # Which way the family reaches perfect dependence. Towards u = v, the
    # margins put on it what is on a line where they are of one kind, and
    # towards u + v = 1 where that kind is symmetric too.
    turned = family.rotation in (90, 270)
    signs = {(-s if turned else s) for s in base.dependence_limits}
    one_kind = kinds[0][0] == kinds[1][0]
    even = one_kind and kinds[0][0] in ("normal", "logistic")
    if (1 in signs and not one_kind) or (-1 in signs and not even):
        return Existence(
            None,
            "margins that put more than a line's rows on u = v, or u + v = 1",
        )
    both = (data.c == 0).all(axis=1) & (data.n > 0)
    y = np.array(data.x[both], dtype=float)
    for d, (_, logs) in enumerate(kinds):
        if logs:
            y[:, d] = np.log(y[:, d])
    n = np.asarray(data.n, dtype=float)[both]
    if not len(y) or not np.isfinite(y).all():
        return Existence(None, "no rows observed in both series")
    most = most_on_a_line(y, n)
    if n.sum() > 2.0 * most * (1.0 + _APART):
        return Existence(
            True,
            "fewer than half of the rows observed in both series are on any "
            "one line",
            by(14),
        )
    return Existence(
        None, "half or more of the rows observed in both are on one line"
    )


# -- a fitted model ----------------------------------------------------------
def own_margins(model: Any) -> list:
    """``(which, margin)`` for the margins that ``model``'s fit estimated by
    a criterion of theirs. One that was given to it, fitted or not, is known
    to it, and a non-parametric one has no such criterion."""
    margins = list(model.margins)
    here = getattr(model, "_margins_estimated", None) or [True] * len(margins)
    return [
        (d, m)
        for d, (m, estimated) in enumerate(zip(margins, here))
        if estimated and hasattr(m, "maximum") and measure_of(m) is not None
    ]


def exists(model: Any) -> Existence:
    """``maximum_exists`` of a copula model or a ``CopulaRegression``, for
    ``surpyval.utils.maximum_check``: of a two-step fit, whether each step has
    a best answer, the copula's given the fitted margins."""
    if model.maximum == "no finite maximum":
        found = _stage(model)
        if found.exists:
            # (two series at one probability but for the accuracy of a fit)
            return Existence(
                None, "the fit ran off, and its rows are too near to say why"
            )
        return found
    theorems = {}
    if model.method == "IFM":
        for d, margin in own_margins(model):
            own = existence(margin)
            if own.exists is not True:
                return own._replace(why=f"of a margin: {own.why}")
            # (a fit that was found to be the best names none itself)
            theorems[f"margin {d + 1}"] = (
                own.theorem or maximum_check.asked(margin).theorem
            )
    found = _stage(model)
    if model.method != "IFM" or found.exists is None:
        return found
    why = f"given the fitted margins, {found.why}"
    if found.exists is False:
        return found._replace(why=why)
    if np.size(model.params):  # (else the copula has nothing to prove)
        theorems["the copula"] = found.theorem
    named = maximum_check._of_every_part(theorems) if theorems else ""
    return Existence(True, why, named)


def _stage(model: Any) -> Existence:
    if not hasattr(model, "_dependence"):
        return maximum_exists(model)
    if model.data is None or model.method != "IFM":
        return Existence(
            None, "regressions and dependence together: not known"
        )
    family, dims, params, W = regression_rows(model)
    if W is None:
        return copula_stage(family, dims, model.data.n, params)
    if _proof_dependence.far_out(family, dims, model.data.n, W, params):
        return Existence(
            True, "the likelihood falls without bound far out", by(12)
        )
    return Existence(None, "coefficients without end are not ruled out")


def regression_rows(model: Any) -> tuple:
    """``(family, dims, params, W)`` of a ``CopulaRegression``'s dependence:
    its rows at the fitted margins, without their densities."""
    layout, data = model._parameter_layout(), model.data
    parts = layout.build(layout.values)
    params = np.asarray(model.params, dtype=float)[: layout.n_cop]
    dep = model._dependence
    if parts is None:
        return dep.family, [], np.full(params.shape, np.nan), dep.W
    dims = [m.prepare(*data.dimension(d)) for d, m in enumerate(parts[1])]
    for d in dims:
        d["logf"] = np.zeros_like(d["logf"])
    return dep.family, dims, params, dep.W


def maximum_exists(model: Any) -> Existence:
    """Whether the likelihood that ``model``'s fit maximised is proven to have
    a maximum, or to have none (the module's docstring).

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Clayton
    >>> from surpyval.multivariate.parametric.copula._existence import (
    ...     maximum_exists,
    ... )
    >>> margins = [Weibull.from_params([10, 2]), Weibull.from_params([20, 3])]
    >>> x = Clayton.from_params([2.0], margins).random(50, random_state=1)
    >>> maximum_exists(Clayton.fit(x, margins=[Weibull, Weibull])).exists
    True
    """
    family, data = model.copula, model.data
    if data is None or model.method not in ("IFM", "MLE"):
        return Existence(None, "the model was not fitted")
    if model.method == "MLE":
        return joint(family, model.margins, data)
    params = np.asarray(model.params, dtype=float)
    dims = family._prepared(model.margins, data)
    return copula_stage(family, dims, data.n, params)


def copula_stage(
    family: Any, dims: list, weights: Any, params: npt.NDArray
) -> Existence:
    """The same for the copula's parameters, the margins held."""
    from .elliptical import StudentTCopula
    from .elliptical_nd import EllipticalCopulaND

    if not params.size:
        return Existence(True, "the copula has no parameter")
    if not np.isfinite(params).all():
        return Existence(None, "the fit has no parameters")
    if _proof.covers(family):
        return _ends(family, dims, weights, float(params[0]))
    if _proof_nd.covers(family):
        if not _proof_nd.groups_of(dims, weights):
            return Existence(True, "every parameter is as likely")
        if rules_out(dims, weights):
            return Existence(True, _RULED_OUT, by(1))
        if falls_by_powers(dims, weights):
            return Existence(True, _FEWER, by(1))
        found = _proof_nd.exists(family, dims, weights, float(params[0]))
        if found is None:
            return Existence(None, "no value is shown to be above the limit")
        if found:
            why = "the likelihood is lower as theta grows"
            return Existence(True, why, by(5))
        why = "the likelihood keeps rising as theta grows"
        return Existence(False, why, by(1))
    if type(family) is StudentTCopula:
        return student_t(family, dims, weights, params)
    if type(family) is EllipticalCopulaND and not family.student:
        if _proof_gaussian.exists(dims, weights):
            return Existence(
                True,
                "the scores of the rows observed in every series are in no "
                "one plane",
                by(6),
            )
        return Existence(None, "too few rows observed in every series")
    return Existence(None, f"the {family.name} copula: not known")
