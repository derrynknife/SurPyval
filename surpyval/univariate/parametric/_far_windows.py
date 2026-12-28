"""The likelihood of rows given their windows, by formulas.

``_since_entry`` takes the rows of a window that has next to no chance as what
the unit did given the window, from the rate at which its chance falls, which
it adds up. That works for any family, and with autograd's slopes. Where only
the value is asked for, and the family is one of these, nothing has to be added
up: the log of the window's chance is below -10,000 (``_since_entry.STEEP``),
and that far out the log of the survival, or of the chance to have failed, is

- a Weibull's and a Gumbel's survival: ``-exp(z)``, whatever ``z`` is, and
  their chance to have failed ``exp(z)``, to the last digit of a double;
- a GumbelLEV's the other way round;
- a Logistic's and a LogLogistic's ``-z`` and ``z``;
- a Normal's and a LogNormal's, the square of ``z`` and Mills' ratio
  (``utils.normal.log_ndtr_apart``).

``z`` is ``(x - mu) / sigma``, or ``beta log(x / alpha)`` and the like. How
much the logs at two ages differ is worked out from the difference of the
ages, and not from two huge numbers.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils import normal

from ._since_entry import ALIVE, FAILED, places_of, ways_of_rows

Array = npt.NDArray

#: Of each family: whether ``z`` is a line in the log of the age, and the form
#: of the log of the survival and of the chance to have failed
_FORMS = {
    "Weibull_": (True, "power", "line"),
    "Gumbel_": (False, "power", "line"),
    "GumbelLEV_": (False, "line", "power"),
    "Logistic_": (False, "line", "line"),
    "LogLogistic_": (True, "line", "line"),
    "Normal_": (False, "normal", "normal"),
    "LogNormal_": (True, "normal", "normal"),
}


class FarOut(NamedTuple):
    """A family far out on one side: ``z = (v - place) / size`` with ``v`` the
    age or its log, counted so that it falls away from the middle of the law;
    and the form of the log of the chance beyond."""

    logs: bool
    place: float
    size: float
    form: str
    sign: float

    def z(self, x: Array) -> Array:
        """How far out the ages ``x`` are."""
        v = np.log(x) if self.logs else x
        return self.sign * (v - self.place) / self.size

    def apart(self, near: Array, far: Array) -> Array:
        """``log G(near) - log G(far)``, ``G`` the chance beyond an age."""
        by = np.log1p((near - far) / far) if self.logs else near - far
        by = self.sign * by / self.size
        if self.form == "normal":
            out = normal.log_ndtr_apart(self.z(near), by)
        elif self.form == "power":
            out = np.exp(-self.z(near)) * np.expm1(by)
        else:
            out = by
        return np.where(near == far, 0.0, out)

    def log_rate(self, x: Array) -> Array:
        """The log of the density over the chance beyond the age."""
        rate = -np.log(self.size)
        if self.form == "normal":
            rate = rate + normal.log_ratio(self.z(x))
        elif self.form == "power":
            rate = rate - self.z(x)
        return (
            rate - np.log(x)
            if self.logs
            else np.broadcast_to(rate, np.shape(x))
        )


def far_out(name: str, params: tuple, way: int) -> "FarOut | None":
    """The family of the class ``name`` (``fitters.concave.family_of``) at
    ``params``, far out where the survival is next to 0 (``ALIVE``) or where
    the chance to have failed is (``FAILED``); ``None`` for other families."""
    if name not in _FORMS:
        return None
    logs, alive, failed = _FORMS[name]
    first, second = params
    if name in ("Weibull_", "LogLogistic_"):
        first, second = np.log(first), 1.0 / second
    if way == ALIVE:
        return FarOut(logs, first, second, alive, -1.0)
    return FarOut(logs, first, second, failed, 1.0)


def _log1mexp(d: Array) -> Array:
    """``log(1 - exp(-d))``, as ``parametric_fitter``'s."""
    return np.where(
        d < np.log(2.0), np.log(-np.expm1(-d)), np.log1p(-np.exp(-d))
    )


def _is_a_law(name: str, own: tuple) -> bool:
    """Whether the parameters are inside their ranges."""
    first, second = (float(v) for v in own)
    inside = first > 0 if name in ("Weibull_", "LogLogistic_") else True
    return inside and second > 0 and np.isfinite(first) and second < np.inf


def ll_far_out(
    data: Any, ways: Array, name: str, own: tuple, gamma: float, hr: float
) -> "float | None":
    """``_since_entry.ll_given_windows`` for a family that has formulas, at
    parameters that are numbers: ``own``, the offset ``gamma`` and the hazard
    ratio ``hr``. ``None`` for another family, and at parameters that are no
    law, which a search can overshoot to: the likelihood is not defined there,
    and that is what the search has to see.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Gumbel, SurpyvalData
    >>> from surpyval.univariate.parametric._far_windows import ll_far_out
    >>> data = SurpyvalData([100.0, 101.0], c=[-1, 1], tl=[99.0, 100.0])
    >>> ways = np.array([1, 1])
    >>> ll_far_out(data, ways, "Gumbel_", (10.0, 3.0), 0.0, 1.0) < -1e12
    True
    """
    if name not in _FORMS or not _is_a_law(name, own):
        return None
    taken = ways_of_rows(places_of(data), ways)
    places = places_of(data)
    total = 0.0
    with np.errstate(all="ignore"):
        for mask, first, last, n in (
            (data.mask_o, data.x_o, data.x_o, data.n_o),
            (data.mask_r, data.x_r, None, data.n_r),
            (data.mask_l, None, data.x_l, data.n_l),
            (data.mask_i, data.x_il, data.x_ir, data.n_i),
        ):
            for way in (ALIVE, FAILED):
                rows = np.flatnonzero(taken[mask] == way)
                if not rows.size:
                    continue
                of = places[mask][rows]
                least, most = np.full(rows.size, -np.inf), np.full(
                    rows.size, np.inf
                )
                window = (data.x_tl[of] - gamma, data.x_tr[of] - gamma)
                opens = least if first is None else first[rows] - gamma
                closes = most if last is None else last[rows] - gamma
                law = far_out(name, own, way)
                assert law is not None
                start = 0.0 if law.logs else -np.inf
                times = hr if way == ALIVE else 1.0
                value = _given(
                    law,
                    window,
                    (opens, closes),
                    first is last,
                    way,
                    start,
                    times,
                )
                total += float(np.sum(n[rows] * value))
    return total


def _given(
    law: FarOut,
    window: tuple[Array, Array],
    known: tuple[Array, Array],
    exact: bool,
    way: int,
    start: float,
    times: float,
) -> Array:
    """The log chance of what is ``known`` of units, that they failed between
    two ages or at one, over that of their ``window``, both over the chance
    beyond the window's end that is nearer to the middle of the law. A hazard
    ratio is as many ``times`` the log of the survival."""
    (entry, end), (opens, closes) = window, known
    if way == ALIVE:
        edge, other, bounded = entry, end, end < np.inf
        near, far, beyond = opens, closes, closes < np.inf
        apart = opens > entry
    else:
        edge, other, bounded = end, entry, entry > start
        near, far, beyond = closes, opens, opens > start
        apart = closes < end
    if exact:
        value = law.log_rate(near) + np.log(times)
        value = value - times * law.apart(edge, near)
    else:
        value = np.zeros(len(edge))
        some = np.flatnonzero(beyond)
        value[some] += _log1mexp(times * law.apart(near[some], far[some]))
        some = np.flatnonzero(apart)
        value[some] -= times * law.apart(edge[some], near[some])
    some = np.flatnonzero(bounded)
    value[some] -= _log1mexp(times * law.apart(edge[some], other[some]))
    return value
