r"""Equivalent time scales: one life measured on two clocks.

Many units age on more than one clock at once. A gas turbine runs for
hours and is started and stopped; a pump runs for hours and is cycled; a
vehicle is driven for kilometres and for engine hours. Each start (cycle,
landing, ...) wears the unit as some number of hours of running would, so
the age that predicts failure is a combination of the two,

.. math::
    T = h + k\,s ,

``h`` the first clock (hours, say), ``s`` the second (starts) and
:math:`k \ge 0` what one unit of the second clock is worth in units of
the first: "one start is worth :math:`k` hours". This is the
*equivalent operating hours* of gas-turbine practice, and the *ideal
time scale* of the statistics literature (Kordonsky and Gertsbakh, 1993;
Duchesne and Lawless, 2000). ``Equivalence(Weibull)`` estimates
:math:`k` from the data, together with the lifetime distribution's
parameters on :math:`T`, by maximum likelihood.

The likelihood
--------------
Each unit is observed at one point :math:`(h_i, s_i)`: at its failure, or
still running. Between installation and that point it is assumed to have
used its two clocks at a constant ratio, :math:`\rho_i = s_i / h_i` starts
per hour, so its combined clock runs at :math:`1 + k \rho_i` per hour.
That makes the model an accelerated-failure-time model on the hours
scale, with acceleration factor :math:`1 + k\rho_i`: the unit's life in
hours has survival :math:`S(h(1 + k\rho_i); \theta)`, and so

- a failure contributes the density *in hours*,
  :math:`f(T_i; \theta)\,(1 + k\rho_i)`, :math:`T_i = h_i + k s_i`;
- a unit still running contributes :math:`S(T_i; \theta)`; one that had
  failed before it was inspected (left-censored), :math:`F(T_i; \theta)`;
- a unit that failed between two inspections, at
  :math:`(h_{a,i}, s_{a,i})` and :math:`(h_{b,i}, s_{b,i})` (interval
  censored), :math:`S(h_{a,i} + k s_{a,i}; \theta) - S(h_{b,i} + k
  s_{b,i}; \theta)`: its combined clock passed the failure age between
  the two, whatever the path between them, so no rate is assumed;
- a unit that entered observation late, at :math:`(h_{l,i}, s_{l,i})`, is
  divided by :math:`S(h_{l,i} + k s_{l,i}; \theta)`; one of them that was
  found failed was alive then, so it is an interval that starts there.

The data are univariate: one row per unit on the main clock ``x`` (with
``c``, ``n`` and ``tl`` as for any univariate fit), and the subordinate
clock's readings at the same moments, ``x2`` (a :class:`SecondaryClock`,
or an array). Censoring is the unit's, so the second clock has none.

The factor :math:`1 + k\rho_i` is the Jacobian of the change of clock.
Leaving it out -- fitting the distribution to the :math:`T_i` as if they
were ordinary failure times -- gives a likelihood whose maximum in
:math:`k` is badly biased. A larger :math:`k` stretches every unit's
:math:`T`, and a density on a stretched clock is lower by the stretch,
so without the factor the likelihood falls with :math:`k` for a reason
that has nothing to do with the data, and the estimate is pulled
towards 0 however large the sample. The factor is exactly that stretch
for each failure, so it cannot be dropped.

A unit that failed with no hours on its first clock (:math:`h_i = 0`,
:math:`s_i > 0`) used only the second: its combined clock is
:math:`T = k s`, and its density is taken on the starts scale,
:math:`f(k s_i; \theta)\,k`. Such a failure is impossible at
:math:`k = 0`, so it bounds :math:`k` away from 0.

:math:`k` is identifiable only when units differ in how they use the two
clocks: if every unit has the same ratio :math:`\rho`, then
:math:`T = h(1 + k\rho)` for every unit, and :math:`1 + k\rho` is
absorbed by the distribution's scale. The fit refuses such data.

Units can differ in more than how they use their clocks: another make,
another site, a hotter duty. ``fit(..., Z=)`` takes such covariates, which
multiply the combined age as those of an accelerated failure time model
do, :math:`T = (h + k s)\,e^{\beta'z}`, and the density of a failure by the
same factor: a unit with :math:`\beta'z = \log 2` ages twice as fast on
both clocks. :math:`k` is then learned from units of the same covariates
that use the clocks at different rates, so the fit refuses covariates that
tell every rate from the others (a column for each duty, where a duty is a
rate).

The minimum-CV shortcut of Kordonsky and Gertsbakh (choose :math:`k` to
make the coefficient of variation of the failures' :math:`T` smallest)
is not used: it ignores censoring and truncation and has no likelihood,
so it gives no intervals or tests.

References
----------
Duchesne, T. and Lawless, J. (2000). Alternative time scales and
failure time models. *Lifetime Data Analysis* 6, 157-179.

Kordonsky, K. B. and Gertsbakh, I. B. (1993). Choice of the best time
scale for system reliability analysis. *European Journal of Operational
Research* 65, 235-246.

Self, S. G. and Liang, K.-Y. (1987). Asymptotic properties of maximum
likelihood estimators and likelihood ratio tests under nonstandard
conditions. *Journal of the American Statistical Association* 82,
605-610.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad, hessian, jacobian
from scipy.special import expit
from scipy.stats import chi2, norm

import surpyval.utils.boxed_numpy as anp
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate import _equivalence_bounds, _equivalence_proof
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.utils.aliases import canonical_name, family_name
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.linalg import (
    cb_link,
    finite_lstsq,
    sf_link_bound,
    standard_errors_of,
    wald_bound_on_support,
)
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    estimates_only_active,
    fit_anyway,
    fitted_anyway,
    maximum_entry,
    quiet_maximum_warnings,
    reached,
    restored_gap,
    restored_maximum,
    warn_local_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.removed_names import removed_arguments, removed_message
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
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds, who_takes

#: The lifetime distributions an equivalent-scale model takes: those on
#: the positive half-line that are closed under a change of scale, so that
#: swapping the clocks' roles is a reparameterisation.
DISTRIBUTIONS = ("Weibull", "LogNormal", "LogLogistic", "Gamma", "Exponential")

#: The functions on the combined scale whose Wald bounds ``cb`` gives.
_CB_ON = ("sf", "R", "ff", "F", "Hf")

#: How far ``log(k / k_ref)`` may run before the fit says ``k`` has no
#: finite maximum (e^25: the first clock no longer matters at all).
_RUNAWAY = 25.0

#: Below this multiple of the reference ``k`` a fitted ``k`` is the
#: boundary value 0.
_ZERO = 1e-9


def _check_distribution(dist: Any) -> None:
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    if not isinstance(dist, ParametricFitter):
        raise ValueError(
            "Equivalence takes a lifetime distribution (Weibull, "
            "LogNormal, LogLogistic, Gamma or Exponential); got "
            f"{dist!r}."
        )
    # (one of the user's own that is built on one of them is taken too)
    if family_name(dist) not in DISTRIBUTIONS:
        raise ValueError(
            f"An equivalent time scale is not available with the "
            f"{dist.name} distribution: it takes one of "
            f"{', '.join(DISTRIBUTIONS)} (lifetimes on the positive "
            "half-line, whose scale the combined clock can stretch)."
        )


def _as_1d(values: Any, name: str) -> np.ndarray:
    try:
        out = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be numbers, one per unit; got {values!r}."
        ) from None
    if out.ndim == 0:
        out = out[None]
    if out.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional, one value per unit; got an "
            f"array of shape {out.shape}."
        )
    return out


def _as_window(values: Any, name: str) -> np.ndarray:
    """``values`` as an ``N x 2`` array of each row's window: a 1-D array
    (one reading per row) as equal columns, an ``N x 2`` one as it is."""
    try:
        out = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be numbers, one per row (or a [lower, upper] "
            f"pair per row for intervals); got {values!r}."
        ) from None
    if out.ndim == 0:
        out = out[None]
    if out.ndim == 1:
        return np.column_stack([out, out])
    if out.ndim == 2 and out.shape[1] == 2:
        return out
    raise ValueError(
        f"{name} is one value per row, or an N x 2 array of each row's "
        f"[lower, upper] for interval rows (equal columns elsewhere); got "
        f"an array of shape {out.shape}."
    )


def _entry(values: Any, size: int, name: str) -> np.ndarray:
    """An entry reading (``tl``): one number for every row, or one per
    row; 0 or more, finite."""
    try:
        out = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be numbers, one per row; got {values!r}."
        ) from None
    if out.ndim == 0:
        out = np.full(size, float(out))
    if out.ndim != 1 or out.size != size:
        raise ValueError(
            f"{name}, the reading at entry, is one number per row: {size} "
            f"values; got shape {out.shape}."
        )
    out = np.where(np.isneginf(out), 0.0, out)
    if not np.isfinite(out).all() or (out < 0).any():
        rows = np.flatnonzero(~np.isfinite(out) | (out < 0))[:5].tolist()
        raise ValueError(
            f"{name} must hold readings of 0 or more with no missing "
            f"values; rows {rows} do not."
        )
    return out


class SecondaryClock:
    r"""
    The second clock of a two-clock fit (:func:`Equivalence`): a
    **subordinate** clock (starts, cycles, landings) read at the same
    moments as the main clock ``x``.

    The data stay univariate: one event per unit, on the main clock, with
    its censoring ``c``, counts ``n`` and late entry ``tl``. This object
    adds the second clock's readings at those same moments. A bare array
    given as ``x2`` means ``SecondaryClock(array)``.

    Parameters
    ----------
    values : array_like
        The second clock's reading at each row's ``x``: one per row, or,
        like ``x``, an ``N x 2`` array of each row's window for interval
        rows (``c = 2``), with equal columns where the row is not an
        interval.
    tl : array_like or float, optional
        Its reading when each unit entered observation (late entry),
        aligned with the main clock's ``tl``; one number for every row,
        or one per row.
    name : str, optional
        The clock's name ("starts", "landings"), used in messages and as
        the model's name for the second clock (``model.clocks[1]``).

    There is no censoring here: a unit is failed or still running as a
    whole, so ``c`` belongs to the main clock alone.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import SecondaryClock, WeibullEquivalence
    >>> rng = np.random.default_rng(1)
    >>> rate = rng.choice([0.02, 0.1, 0.5], 300)   # starts per hour
    >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
    >>> starts = SecondaryClock(rate * hours, name="starts")
    >>> model = WeibullEquivalence.fit(hours, starts)
    >>> model.clocks, round(model.k, 1)
    (('x1', 'starts'), 9.8)
    >>> SecondaryClock.from_dict(starts.to_dict()).name
    'starts'
    """

    def __init__(
        self,
        values: npt.ArrayLike,
        tl: npt.ArrayLike | None = None,
        name: str | None = None,
    ) -> None:
        if isinstance(values, SecondaryClock):
            raise ValueError(
                "values is already a SecondaryClock: pass it as x2 itself."
            )
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "name names the second clock, e.g. 'starts' or "
                    f"'landings'; got {name!r}."
                )
            name = name.strip()
        self.name = name
        label = "The secondary clock" + (f" ({name})" if name else "")
        window = _as_window(values, f"{label}'s values")
        self._two_d = np.ndim(values) == 2
        bad = ~np.isfinite(window).all(axis=1)
        if bad.any():
            rows = np.flatnonzero(bad)[:5].tolist()
            raise ValueError(
                f"{label} has {int(bad.sum())} missing or infinite "
                f"reading(s), at rows {rows}: a unit's age on each clock is "
                "needed; drop those rows or fill them."
            )
        if (window < 0).any():
            rows = np.flatnonzero((window < 0).any(axis=1))[:5].tolist()
            raise ValueError(
                f"{label} has negative readings, at rows {rows}: an age on "
                "a clock is 0 or more."
            )
        if (window[:, 0] > window[:, 1]).any():
            rows = np.flatnonzero(window[:, 0] > window[:, 1])[:5].tolist()
            raise ValueError(
                f"{label}'s windows at rows {rows} end before they start: "
                "each interval row is [lower, upper] with lower <= upper."
            )
        self.values = window if self._two_d else window[:, 0].copy()
        self._window = window
        self.tl = (
            None if tl is None else _entry(tl, len(window), f"{label}'s tl")
        )

    def __len__(self) -> int:
        return int(self._window.shape[0])

    def __repr__(self) -> str:
        parts = [f"{len(self)} rows"]
        if self._two_d:
            parts.append("with windows")
        if self.tl is not None:
            parts.append("with entry readings")
        name = "" if self.name is None else f"{self.name!r}, "
        return f"SecondaryClock({name}{', '.join(parts)})"

    @classmethod
    def _of(cls, x2: Any) -> SecondaryClock:
        """``x2`` as a SecondaryClock: itself, or a bare array wrapped."""
        return x2 if isinstance(x2, cls) else cls(x2)

    def _label(self) -> str:
        return "the secondary clock" + (f" ({self.name})" if self.name else "")

    def _check_rows(self, size: int, main: str = "x") -> None:
        """Refuse a clock whose rows do not line up with ``size`` rows of
        the main clock, saying what is off."""
        if len(self) != size:
            raise ValueError(
                f"{main} has {size} rows but {self._label()}, x2, has "
                f"{len(self)} readings: give one reading per row of {main}, "
                "taken at the same moment."
            )

    # -- saving ----------
    def to_dict(self) -> dict:
        """
        The clock as a plain, JSON-ready ``dict``: its ``"class"``, its
        ``values`` (as given: one per row, or the ``N x 2`` windows), its
        entry readings ``tl`` and its ``name``. ``surpyval.from_dict``
        reads it too.

        Examples
        --------
        >>> from surpyval import SecondaryClock
        >>> clock = SecondaryClock([3.0, 5.0], tl=[0.0, 1.0], name="starts")
        >>> clock.to_dict()["values"], clock.to_dict()["tl"]
        ([3.0, 5.0], [0.0, 1.0])
        """
        return stamp_schema(
            {
                "class": "SecondaryClock",
                "values": np.asarray(self.values, dtype=float).tolist(),
                "tl": None if self.tl is None else self.tl.tolist(),
                "name": self.name,
            }
        )

    @classmethod
    def from_dict(cls, data_dict: dict) -> SecondaryClock:
        """The clock back from its :meth:`to_dict` dictionary (checked
        again, as when it was built)."""
        from surpyval.serialisation import check_schema

        if not isinstance(data_dict, dict):
            raise ValueError(
                "Expected a serialised SecondaryClock dict, got "
                f"{type(data_dict).__name__}."
            )
        tag = data_dict.get("class")
        if tag is not None and tag != "SecondaryClock":
            raise ValueError(
                f"This dictionary was written by {tag}, not SecondaryClock: "
                f"read it with {tag}.from_dict, or surpyval.from_dict."
            )
        if "values" not in data_dict:
            raise ValueError(
                "A serialised SecondaryClock needs 'values'; this "
                "dictionary has no such entry."
            )
        check_schema(data_dict)
        tl = data_dict.get("tl")
        return cls(
            np.asarray(data_dict["values"], dtype=float),
            tl=None if tl is None else np.asarray(tl, dtype=float),
            name=data_dict.get("name"),
        )

    def to_json(self, filepath: Any = None) -> str | None:
        """The clock as strict JSON text (:meth:`to_dict` dumped), or
        written to the file ``filepath`` (then None is returned)."""
        from surpyval.utils.data_json import dump

        return dump(self.to_dict(), filepath)

    @classmethod
    def from_json(cls, source: Any) -> SecondaryClock:
        """The clock back from JSON text, or from the file holding it
        (``surpyval.from_json`` reads it too)."""
        from surpyval.utils.data_json import load

        return cls.from_dict(load(source))


class _Data:
    """The validated data of a fit: each row's main clock ``h`` and
    secondary clock ``s`` (the window's upper ends; ``h_lo``, ``s_lo`` its
    lower ends, equal but for interval rows), censoring ``c``, counts
    ``n`` and entry point ``(hl, sl)``."""

    def __init__(
        self,
        x: Any,
        x2: Any,
        c: Any = None,
        n: Any = None,
        tl: Any = None,
        clocks: tuple[str, str] = ("x1", "x2"),
        Z: Any = None,
        names: list[str] | None = None,
    ) -> None:
        a, b = clocks
        clock = SecondaryClock._of(x2)
        xw = _as_window(x, "x")
        size = xw.shape[0]
        if size == 0:
            raise ValueError("x and x2 are empty: there is nothing to fit.")
        clock._check_rows(size)
        sw = clock._window
        label_x = "x" if a in ("x", "x1") else f"x ({a})"
        bad = ~np.isfinite(xw).all(axis=1)
        if bad.any():
            rows = np.flatnonzero(bad)[:5].tolist()
            raise ValueError(
                f"{label_x} has {int(bad.sum())} missing or infinite "
                f"value(s), at rows {rows}: a unit's age on each clock is "
                "needed; drop those rows or fill them."
            )
        if (xw < 0).any():
            rows = np.flatnonzero((xw < 0).any(axis=1))[:5].tolist()
            raise ValueError(
                f"{label_x} has negative values, at rows {rows}: an age on "
                "a clock is 0 or more."
            )
        if c is None:
            c = np.where(xw[:, 0] < xw[:, 1], 2, 0)
        c = _as_1d(c, "c")
        n = np.ones(size) if n is None else _as_1d(n, "n")
        if c.size == 1 and size > 1:
            c = np.full(size, c[0])
        if n.size == 1 and size > 1:
            n = np.full(size, n[0])
        if c.size != size or n.size != size:
            raise ValueError(
                "c and n must have one value per row, as x does; got "
                f"{c.size} and {n.size} for {size} rows."
            )
        if not np.isin(c, (0, 1, -1, 2)).all():
            # (np.unique: sorted, one NaN, last; a set orders a NaN by
            # its identity, so the message changed from run to run)
            raise ValueError(
                "c must be 0 (failed), 1 (still running), -1 (failed "
                "before it was seen) or 2 (failed between two "
                f"inspections); got {np.unique(c).tolist()}."
            )
        if not np.isfinite(n).all() or (n <= 0).any():
            raise ValueError(
                "n, the count of each row, must be positive; got "
                f"{n[~np.isfinite(n) | (n <= 0)][:5].tolist()}."
            )
        if (n != np.floor(n)).any():
            # (Conventions: a count, not a weight. A fractional count
            # ended "could not be fitted to the combined ages at any k".)
            raise ValueError(
                "n, the count of each row, must be whole numbers (a count "
                "is the number of identical rows, not a weight); got "
                f"{n[n != np.floor(n)][:5].tolist()}."
            )
        if (xw[:, 0] > xw[:, 1]).any():
            rows = np.flatnonzero(xw[:, 0] > xw[:, 1])[:5].tolist()
            raise ValueError(
                f"{label_x}'s windows at rows {rows} end before they "
                "start: each interval row is [lower, upper] with "
                "lower <= upper."
            )
        interval = c == 2
        wide = (xw[:, 0] != xw[:, 1]) | (sw[:, 0] != sw[:, 1])
        if (wide & ~interval).any():
            rows = np.flatnonzero(wide & ~interval)[:5].tolist()
            raise ValueError(
                f"Rows {rows} have a window ([lower, upper] that differ) on "
                f"{label_x} or {clock._label()}, but are not intervals "
                "(c = 2): give equal columns where a row is not an "
                "interval, or set its c to 2."
            )
        if interval.any():
            narrow = interval & ~wide
            if narrow.any():
                rows = np.flatnonzero(narrow)[:5].tolist()
                if not clock._two_d and np.ndim(x) == 2:
                    raise ValueError(
                        f"Rows {rows} are intervals (c = 2), but "
                        f"{clock._label()} has one reading per row: an "
                        "interval needs its reading at both inspections. "
                        "Give the secondary clock as an N x 2 array, "
                        "SecondaryClock([[lower, upper], ...]), as x is."
                    )
                raise ValueError(
                    f"Rows {rows} are intervals (c = 2) of no width on "
                    "either clock: give each interval row's [lower, upper] "
                    "on x and on the secondary clock (N x 2 arrays), or "
                    "set c to 0 for a failure seen at that age."
                )
            if not clock._two_d and (xw[interval, 0] < xw[interval, 1]).any():
                rows = np.flatnonzero(interval)[:5].tolist()
                raise ValueError(
                    f"Rows {rows} are intervals (c = 2), but "
                    f"{clock._label()} has one reading per row: an interval "
                    "needs its reading at both inspections. Give the "
                    "secondary clock as an N x 2 array, "
                    "SecondaryClock([[lower, upper], ...]), as x is."
                )
        h, s = xw[:, 1], sw[:, 1]
        h_lo, s_lo = xw[:, 0], sw[:, 0]
        zero = (h == 0) & (s == 0)
        if (zero & (c != 1)).any():
            rows = np.flatnonzero(zero & (c != 1))[:5].tolist()
            raise ValueError(
                f"Rows {rows} failed at 0 on both clocks ({a} = {b} = 0): "
                "a failure needs some age on one of them. Check those "
                "rows, or drop them."
            )
        # Late entry, on each clock
        hl = np.zeros(size) if tl is None else _entry(tl, size, "tl")
        sl = np.zeros(size) if clock.tl is None else clock.tl
        if tl is not None and clock.tl is None and (hl > 0).any():
            raise ValueError(
                f"tl was given for {int((hl > 0).sum())} units but "
                f"{clock._label()} has no entry reading: set "
                "SecondaryClock(..., tl=...), each unit's reading on it "
                "when it entered observation."
            )
        if clock.tl is not None and tl is None and (sl > 0).any():
            raise ValueError(
                f"{clock._label().capitalize()} has entry readings (tl) for "
                f"{int((sl > 0).sum())} units but tl, the main clock's "
                "reading at entry, was not given: set tl= as well (0 for a "
                "unit that entered with no age on it)."
            )
        if (hl > h_lo).any() or (sl > s_lo).any():
            rows = np.flatnonzero((hl > h_lo) | (sl > s_lo))[:5].tolist()
            raise ValueError(
                f"Rows {rows} entered observation (tl) later than they "
                "were seen on one of the clocks: each entry reading must "
                "be at or before the row's x (the lower end of an "
                "interval), on the main clock and the secondary clock."
            )
        # A unit found failed was alive when it entered: it failed between
        # then and x, on both clocks
        late = (c == -1) & ((hl > 0) | (sl > 0))
        if (late & (hl == h) & (sl == s)).any():
            rows = np.flatnonzero(late & (hl == h) & (sl == s))[:5].tolist()
            raise ValueError(
                f"Rows {rows} were found failed (c = -1) at the moment they "
                "entered observation (tl): they left no time to fail in. "
                "Give the reading at which each came under observation, or "
                "drop those rows."
            )
        c = np.where(late, 2, c)
        h_lo, s_lo = np.where(late, hl, h_lo), np.where(late, sl, s_lo)
        # A unit seen still running at 0 on both clocks says nothing.
        keep = ~(zero & (c == 1))
        self.found_late = late[keep]
        self.h, self.s, self.c, self.n = h[keep], s[keep], c[keep], n[keep]
        self.h_lo, self.s_lo = h_lo[keep], s_lo[keep]
        self.hl, self.sl = hl[keep], sl[keep]
        self.clocks = (a, b)
        self.Z, self.names = _covariates(Z, names, size)
        self.Z = self.Z[keep]
        if not (self.c != 1).any():
            raise ValueError(
                "There are no failures (every c is 1): with no failure "
                "there is nothing to fit a lifetime to."
            )
        self._check_identifiable()
        self._index_terms()

    def _index_terms(self) -> None:
        """The index sets of the likelihood's terms."""
        obs = self.c == 0
        self.i_obs_h = np.flatnonzero(obs & (self.h > 0))
        self.i_obs_0 = np.flatnonzero(obs & (self.h == 0))
        self.i_obs = np.flatnonzero(obs)
        self.i_right = np.flatnonzero(self.c == 1)
        self.i_left = np.flatnonzero(self.c == -1)
        self.i_int = np.flatnonzero(self.c == 2)
        self.i_tl = np.flatnonzero((self.hl > 0) | (self.sl > 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.rho = np.where(self.h > 0, self.s / self.h, np.inf)

    def resample(self, counts: np.ndarray) -> _Data:
        """The rows drawn ``counts`` times each (those drawn none left
        out), as data of their own: a bootstrap resample. Raises the
        ``ValueError`` of the checks of a fit where the resample cannot
        identify ``k`` (every unit at one rate, say)."""
        keep = np.asarray(counts) > 0
        out = object.__new__(_Data)
        rows = ("h", "s", "c", "h_lo", "s_lo", "hl", "sl", "Z", "found_late")
        for name in rows:
            setattr(out, name, getattr(self, name)[keep])
        out.n = np.asarray(counts, dtype=float)[keep]
        out.clocks, out.names = self.clocks, self.names
        if not (out.c != 1).any():
            raise ValueError("The resample has no failures.")
        out._check_identifiable()
        out._index_terms()
        return out

    def with_covariates(self, kept: np.ndarray) -> _Data:
        """These rows with the columns ``kept`` of their covariates."""
        if len(kept) == len(self.names):
            return self
        out = object.__new__(_Data)
        out.__dict__.update(self.__dict__)
        out.Z = self.Z[:, kept]
        out.names = [self.names[j] for j in kept]
        return out

    def _check_identifiable(self) -> None:
        a, b = self.clocks
        h, s = self.h, self.s
        if (s == 0).all():
            raise ValueError(
                f"Every unit has {b} = 0, so the data say nothing about "
                f"what one unit of {b} is worth: k cannot be estimated. "
                f"Fit the distribution to {a} alone (e.g. Weibull.fit)."
            )
        if (h == 0).all():
            raise ValueError(
                f"Every unit has {a} = 0, so the data say nothing about "
                f"what {a} is worth beside {b}: k cannot be estimated. "
                f"Fit the distribution to {b} alone."
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = np.where(h > 0, s / h, np.inf)
        finite = rho[np.isfinite(rho)]
        same = (
            np.isfinite(rho).all()
            and finite.size > 0
            and np.allclose(finite, finite[0], rtol=1e-9, atol=0)
        )
        if same:
            raise ValueError(
                f"Every unit used the clocks at the same rate ({b} per "
                f"{a} = {finite[0]:.6g}), so k cannot be estimated: "
                f"then {a} + k {b} = {a} (1 + k * {finite[0]:.6g}) for "
                "every unit, and the factor (1 + k * rate) is absorbed by "
                "the distribution's scale, whatever k is. k is learned "
                "from units that use the clocks at different rates; with "
                f"one rate, fit the distribution to {a} alone."
            )
        if self.Z.shape[1]:
            self._check_rates_within_covariates(rho)

    def _check_rates_within_covariates(self, rho: np.ndarray) -> None:
        """Refuse covariates that tell every rate of use from the others:
        ``log(1 + k rho)`` is then a combination of them and a constant
        whatever ``k`` is, so ``k`` moves the likelihood no more than their
        coefficients and the scale already do."""
        a, b = self.clocks
        # Rates alike to rounding (starts over hours) are one
        order = np.argsort(rho, kind="stable")
        low, high = rho[order][:-1], rho[order][1:]
        new = (low < high) & ~(high <= low * (1.0 + 1e-9))
        which = np.empty(rho.size, dtype=int)
        which[order] = np.concatenate([[0], np.cumsum(new)])
        count = int(which.max()) + 1
        X = np.column_stack([np.ones(rho.size), self.Z])
        if count > X.shape[1]:
            return
        each = np.eye(count)[which]
        size = np.maximum(np.max(np.abs(X), axis=0), 1e-300)
        left = each - (X / size) @ finite_lstsq(X / size, each, None)[0]
        if np.max(np.abs(left)) > 1e-8:
            return
        raise ValueError(
            f"The covariates tell each of the {count} rates at which "
            f"units used {b} per {a} from the others, so k cannot be told "
            "from their own coefficients: whatever k is, they and the scale "
            "of the life make up for it. k is learned from units with the "
            "same covariates that use the clocks at different rates. Leave "
            "out the covariates that stand for the rate of use."
        )

    @property
    def size(self) -> float:
        return float(self.n.sum())

    @property
    def zero_width_at_k0(self) -> bool:
        """Whether an interval row has no width on the main clock, so
        that it is impossible at ``k = 0``."""
        i = self.i_int
        return bool(i.size and (self.h_lo[i] == self.h[i]).any())

    def to_arrays(self) -> dict:
        """The rows as they were given."""
        late = self.found_late
        out = dict(
            h=self.h,
            s=self.s,
            c=np.where(late, -1, self.c),
            n=self.n,
            hl=self.hl,
            sl=self.sl,
        )
        if self.i_int.size > late.sum():
            out.update(
                h_lo=np.where(late, self.h, self.h_lo),
                s_lo=np.where(late, self.s, self.s_lo),
            )
        if self.names:
            out["Z"] = self.Z
        return out

    def combined(self, k: float) -> tuple[np.ndarray, Any]:
        """The combined ages at ``k`` as a univariate fit takes them: one
        column, or each row's window where some row is an interval; and
        the ages at entry (or None)."""
        T = self.h + k * self.s
        if self.i_int.size:
            T = np.column_stack([self.h_lo + k * self.s_lo, T])
        tl = None
        if self.i_tl.size:
            tl = self.hl + k * self.sl
        return T, tl

    def k_ref(self) -> float:
        """A natural unit for ``k``: the typical hours per start, so the
        search is the same whatever units the clocks are in."""
        both = (self.h > 0) & (self.s > 0)
        if both.any():
            return float(np.median(self.h[both]) / np.median(self.s[both]))
        return float(
            np.median(self.h[self.h > 0]) / np.median(self.s[self.s > 0])
        )


def _covariates(
    Z: Any, names: list[str] | None, size: int
) -> tuple[np.ndarray, list[str]]:
    """``Z`` as an ``N x p`` array (a 1-D one is one covariate) with none
    missing, and its columns' names; no columns where it is ``None``."""
    if Z is None:
        return np.empty((size, 0)), []
    try:
        out = np.asarray(Z, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "Z must be numbers, a row of covariates per unit (code a "
            "category with fit_from_df's formula)."
        ) from None
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or out.shape[0] != size or out.shape[1] == 0:
        raise ValueError(
            f"Z has a row of covariates per row of x, {size} of them; got "
            f"an array of shape {np.shape(Z)}."
        )
    bad = ~np.isfinite(out).all(axis=1)
    if bad.any():
        rows = np.flatnonzero(bad)[:5].tolist()
        raise ValueError(
            f"Z has missing or infinite values in {int(bad.sum())} row(s), "
            f"at rows {rows}: drop those rows or fill them."
        )
    if names is None:
        names = [f"coef_{j}" for j in range(out.shape[1])]
    return out, list(names)


def _aliased(d: _Data) -> np.ndarray:
    """The columns of ``Z`` that the data cannot tell from a constant or
    from the others before them."""
    from surpyval.univariate.regression._aliasing import (
        aliased_columns,
        constant_columns,
    )

    if not d.names:
        return np.empty(0, dtype=int)
    centred = d.Z - np.average(d.Z, axis=0, weights=d.n)
    gram = (centred * d.n[:, None]).T @ centred
    return aliased_columns(gram, d.Z, constant_columns(d.Z))


def _log_lik(dist: Any, d: _Data, theta: Any, k: Any, beta: Any = None) -> Any:
    """The log-likelihood in the first clock's scale (see the module
    docstring), as an autograd-differentiable function of the
    distribution's parameters ``theta``, ``k`` and the coefficients
    ``beta`` of the covariates (``None`` where there are none)."""
    if beta is None or not d.names:
        return _log_lik_of(dist, d, theta, k, d.h, d.s, 1.0, 1.0)
    log_pace = anp.dot(d.Z, beta)
    pace = anp.exp(log_pace)
    ll = _log_lik_of(
        dist, d, theta, k, d.h * pace, d.s * pace, pace[d.i_int], pace[d.i_tl]
    )
    # ... and each failure's density, on the first clock, by its pace
    return ll + anp.sum(d.n[d.i_obs] * log_pace[d.i_obs])


def _log_lik_of(
    dist: Any,
    d: _Data,
    theta: Any,
    k: Any,
    h: Any,
    s: Any,
    pace_int: Any,
    pace_tl: Any,
) -> Any:
    """``_log_lik`` with the clocks ``h`` and ``s`` as they are read (or
    each times its unit's pace), less the factor of the pace."""
    T = h + k * s
    ll = 0.0
    if d.i_obs.size:
        ll = ll + anp.sum(d.n[d.i_obs] * dist.log_df(T[d.i_obs], *theta))
    if d.i_obs_h.size:
        ll = ll + anp.sum(d.n[d.i_obs_h] * anp.log1p(k * d.rho[d.i_obs_h]))
    if d.i_obs_0.size:
        ll = ll + anp.sum(d.n[d.i_obs_0]) * anp.log(k)
    if d.i_right.size:
        ll = ll + anp.sum(d.n[d.i_right] * dist.log_sf(T[d.i_right], *theta))
    if d.i_left.size:
        ll = ll + anp.sum(d.n[d.i_left] * dist.log_ff(T[d.i_left], *theta))
    if d.i_int.size:
        # S(T_lo) - S(T_hi), on the log scale: log S(T_lo) +
        # log(1 - S(T_hi) / S(T_lo)); S(0) = 1 where the window opens at 0
        i = d.i_int
        lo = (d.h_lo[i] + k * d.s_lo[i]) * pace_int
        lsf_lo = _log_sf_from_zero(dist, lo, theta)
        lsf_hi = dist.log_sf(T[i], *theta)
        ll = ll + anp.sum(
            d.n[i] * (lsf_lo + anp.log(-anp.expm1(lsf_hi - lsf_lo)))
        )
    if d.i_tl.size:
        Tl = (d.hl[d.i_tl] + k * d.sl[d.i_tl]) * pace_tl
        ll = ll - anp.sum(d.n[d.i_tl] * _log_sf_from_zero(dist, Tl, theta))
    return ll


def _log_sf_from_zero(dist: Any, T: Any, theta: Any) -> Any:
    """``dist.log_sf`` at combined ages that can be 0, where it is 0.

    At ``k = 0`` an age read as 0 on the first clock and not on the second is
    0, and moves with ``k``. An Exponential's log survival is a straight line
    from there, so that it is taken as it is: its slope counts. The others'
    derivatives there can be infinite or ``nan``, and are left out."""
    if canonical_name(dist) == "Exponential":
        return dist.log_sf(T, *theta)
    pos = T > 0
    return anp.where(pos, dist.log_sf(anp.where(pos, T, 1.0), *theta), 0.0)


def _profile(dist: Any, d: _Data, k: float) -> tuple[float, np.ndarray]:
    """The log-likelihood maximised over the distribution's parameters
    and the covariates' coefficients at a fixed ``k``, and where (the
    coefficients last): at fixed ``k`` the fit is the distribution's own
    fit to the combined ages, or its accelerated failure time regression
    (the Jacobian involves neither)."""
    T, tl = d.combined(k)
    p = len(d.names)
    with ignoring_warnings(), fit_anyway():
        if p:
            from surpyval.univariate.regression import AFT

            fitted = AFT(dist).fit(T, d.Z, c=d.c, n=d.n, tl=tl)
        else:
            fitted = dist.fit(T, d.c, d.n, tl=tl)
    theta = np.asarray(fitted.params, dtype=float)
    own, beta = theta[: theta.size - p], theta[theta.size - p :]
    return float(_log_lik(dist, d, list(own), k, beta)), theta


class _Transform:
    """The fit's search vector: ``log(k / k_ref)``, then each parameter
    relative to its start (as a log for a positive parameter), so that
    it starts at 0 whatever units the clocks are in; the coefficients of
    the covariates last, each in units of one over its covariate's
    ``spread``."""

    def __init__(
        self, dist: Any, theta0: Any, k_ref: float, spread: Any = ()
    ) -> None:
        self.positive = [b[0] == 0 for b in dist.bounds]
        self.theta0 = np.asarray(theta0, dtype=float)
        self.k_ref = float(k_ref)
        self.spread = np.asarray(spread, dtype=float)

    def to_natural(self, v: Any) -> tuple[list, Any, Any]:
        theta = []
        for j, pos in enumerate(self.positive):
            if pos:
                theta.append(self.theta0[j] * anp.exp(v[j + 1]))
            else:
                theta.append(self.theta0[j] + v[j + 1])
        return theta, self.k_ref * anp.exp(v[0]), self.beta(v[1:])

    def beta(self, u: Any) -> Any:
        """The coefficients at the coordinates ``u`` (without ``k``'s)."""
        k = len(self.positive)
        return self.theta0[k:] + u[k:] / self.spread

    @property
    def size(self) -> int:
        """The number of coordinates besides ``k``'s."""
        return len(self.positive) + self.spread.size


def _search_objective(dist: Any, d: _Data, tr: _Transform) -> Any:
    def fun(v: Any) -> Any:
        theta, k, beta = tr.to_natural(v)
        return -_log_lik(dist, d, theta, k, beta)

    return fun


def _refuse_other_data(x: Any, x2: Any) -> None:
    """Refuse a data object the two-clock fit does not take, saying what
    to give instead."""
    from surpyval.multivariate.parametric.data import (
        MultivariateSurpyvalData,
    )
    from surpyval.utils.surpyval_data import SurpyvalData

    if isinstance(x, MultivariateSurpyvalData) or isinstance(
        x2, MultivariateSurpyvalData
    ):
        raise ValueError(
            "The two-clock fit takes univariate data, not a "
            "MultivariateSurpyvalData: give x (with c, n and tl) on the "
            "main clock, and the secondary clock's readings at the same "
            "moments as x2, an array or SecondaryClock(values, tl=..., "
            "name=...). A MultivariateSurpyvalData is for models of "
            "several correlated series (the copulas)."
        )
    if isinstance(x, SurpyvalData):
        raise ValueError(
            "The two-clock fit takes x as an array, not a SurpyvalData: "
            "a SurpyvalData groups and sorts its rows, so they would no "
            "longer line up with x2. Give x, c, n and tl as arrays, and "
            "x2 as an array or SecondaryClock."
        )


def _old_pair_entry(tl: Any, size: int) -> np.ndarray | None:
    """``tl`` as 0.28's pair of entry ages per unit (main clock, second
    clock), an ``(N, 2)`` array or one pair for every unit; None where it
    is the main clock's entry alone."""
    if tl is None:
        return None
    arr = np.asarray(tl, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr
    if arr.ndim == 1 and arr.size == 2 and size != 2:
        return np.tile(arr, (size, 1))
    return None


_PAIR_ENTRY_ADVICE = (
    "give tl= the main clock's reading at entry and the second clock's "
    "in SecondaryClock(x2, tl=...)"
)


@refuses_fit_bayes(
    "A life in two scales",
    NO_TARGET,
    "Use fit and its bounds.",
)
class EquivalenceFitter:
    """A fitter of an equivalent time scale; build one with
    :func:`Equivalence`, or use a prebuilt one
    (``WeibullEquivalence``, ...).

    Examples
    --------
    >>> from surpyval import Equivalence, Weibull
    >>> Equivalence(Weibull)
    WeibullEquivalence: an equivalent time scale x1 + k x2, Weibull on it
    """

    def __init__(self, dist: Any) -> None:
        _check_distribution(dist)
        self.dist = dist
        self.name = canonical_name(dist) + "Equivalence"

    def __repr__(self) -> str:
        return (
            f"{self.name}: an equivalent time scale x1 + k x2, "
            f"{self.dist.name} on it"
        )

    def __reduce__(self) -> Any:
        return (Equivalence, (self.dist,))

    @property
    def parameter_names(self) -> list[str]:
        """The names of a fitted model's ``params``: the distribution's,
        then ``k``."""
        return [*self.dist.parameter_names, "k"]

    @removed_arguments("0.30", x1="'x'")
    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike | None = None,
        x2: npt.ArrayLike | SecondaryClock | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        clocks: tuple[str, str] | None = None,
        init: npt.ArrayLike | None = None,
        *,
        t: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        Z: npt.ArrayLike | None = None,
    ) -> EquivalenceModel:
        r"""
        Fit the combined clock ``x + k x2`` and the distribution on it by
        maximum likelihood.

        The data are univariate: one row per unit (or ``n`` alike), on
        the main clock, as any univariate fit takes them (``x``, ``c``,
        ``n``, ``t``), plus ``x2``, the second clock's reading at the same
        moments.

        Parameters
        ----------
        x : array_like
            Each unit's age on the main clock (hours, say): at its
            failure, or when last seen running; for an interval row
            (``c = 2``), its ``[lower, upper]`` window (an ``N x 2``
            array, equal columns elsewhere). ``k`` is measured in this
            clock's units.
        x2 : array_like or SecondaryClock
            The second clock's reading (starts, cycles, landings) at each
            row's ``x``: an array (one per row, or ``N x 2`` windows as
            ``x``), or a :class:`SecondaryClock` with its entry readings
            ``tl`` and its ``name``. It has no censoring of its own.
        c : array_like, optional
            Censoring, of the unit on the main clock: 0 failed at that age
            (the default), 1 still running, -1 failed before it was seen,
            2 failed between two inspections (an interval row). By
            default 2 where ``x``'s window has width, else 0.
        n : array_like, optional
            The count of units in each row.
        tl : array_like or float, optional
            Late entry: each unit's reading on the main clock when
            observation began. A unit found failed (``c = -1``) failed
            between then and ``x``. The second clock's goes in
            ``SecondaryClock(..., tl=...)``. (The 0.28 form, a pair per
            unit of shape ``(N, 2)``, is refused since v0.30.)
        clocks : tuple of two str, optional
            Names of the two clocks, used when the model describes ``k``
            (default ``("x1", "x2")``, the second the
            ``SecondaryClock``'s name where it has one; ``fit_from_df``
            uses the columns' names).
        init : array_like, optional
            A start for the search: the distribution's parameters, then
            ``k``. The default start is searched as well, and the better
            answer kept.
        t : array_like, optional
            The truncation window ``[tl, tr]`` of each row on the main
            clock (in place of ``tl`` and ``tr``). Only late entry is
            taken; a finite upper bound is refused.
        tr : array_like, optional
            Right truncation: refused where finite (it is not
            supported).
        Z : array_like, optional
            Covariates, a row per unit (a 1-D array is one covariate).
            They multiply the combined age, as an accelerated failure time
            model's do: with coefficients ``beta`` a unit ages
            ``exp(beta'z)`` times as fast on both clocks. The model's
            predictions then take ``Z`` too.

        Returns
        -------
        EquivalenceModel

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import SecondaryClock, WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)   # starts per hour
        >>> T = 2000 * rng.weibull(2.0, 300)          # equivalent hours
        >>> hours = T / (1 + 10 * rate)               # one start = 10 h
        >>> starts = rate * hours
        >>> model = WeibullEquivalence.fit(hours, starts)
        >>> round(model.k, 1)
        9.8

        The same, the second clock named:

        >>> same = WeibullEquivalence.fit(
        ...     hours, SecondaryClock(starts, name="starts"),
        ...     clocks=("hours", "starts"))
        >>> same.clocks, bool(np.allclose(same.params, model.params))
        (('hours', 'starts'), True)

        Half of the units run hot, and age 1.5 times as fast for it:

        >>> hot = np.tile([0, 1], 150)
        >>> pace = np.where(hot, 1.5, 1)
        >>> model = WeibullEquivalence.fit(hours / pace, starts / pace, Z=hot)
        >>> model.parameter_names, float(np.exp(model.params[-1]).round(1))
        (['alpha', 'beta', 'k', 'coef_0'], 1.5)
        """
        _refuse_other_data(x, x2)
        if x is None:
            raise ValueError(
                "x, each unit's age on the main clock, is needed."
            )
        if x2 is None:
            raise ValueError(
                "x2, the second clock's reading at each row's x, is needed "
                "beside x: an array, or SecondaryClock(values, tl=..., "
                "name=...)."
            )
        if t is not None:
            if tl is not None or tr is not None:
                raise ValueError(
                    "Give the truncation once: t (each row's [tl, tr]), or "
                    "tl and tr, not both."
                )
            t_arr = np.asarray(t, dtype=float)
            if t_arr.ndim == 1 and t_arr.size == 2:
                t_arr = t_arr[None, :]
            if t_arr.ndim != 2 or t_arr.shape[1] != 2:
                raise ValueError(
                    "t is each row's truncation window [tl, tr]: an N x 2 "
                    f"array (or one pair for every row); got shape "
                    f"{t_arr.shape}."
                )
            tl, tr = t_arr[:, 0], t_arr[:, 1]
            if tl.size == 1:
                tl, tr = tl[0], tr[0]
        if tr is not None:
            tr_arr = np.atleast_1d(np.asarray(tr, dtype=float))
            if np.isfinite(tr_arr).any():
                rows = np.flatnonzero(np.isfinite(tr_arr))[:5].tolist()
                raise ValueError(
                    f"Rows {rows} are right truncated (a finite tr, or a "
                    "finite upper bound in t): the two-clock fit takes late "
                    "entry only. On one clock, " + who_takes("tr")
                )
        try:
            size = len(np.atleast_1d(np.asarray(x, dtype=float)))
        except (TypeError, ValueError):
            size = -1  # refused, saying why, as the data are read
        if _old_pair_entry(tl, size) is not None:
            raise ValueError(
                removed_message(
                    "EquivalenceFitter.fit: tl is a pair per unit (main "
                    "clock, second clock)",
                    (_PAIR_ENTRY_ADVICE, "0.30"),
                )
                + "."
            )
        clock = SecondaryClock._of(x2)
        names: tuple[str, ...]
        if clocks is None:
            names = ("x1", clock.name or "x2")
        else:
            names = tuple(str(v) for v in clocks)
            if len(names) != 2:
                raise ValueError(
                    f"clocks names the two clocks; got {names!r}."
                )
            if clock.name is not None and clock.name != names[1]:
                raise ValueError(
                    f"clocks names the second clock {names[1]!r}, but the "
                    f"SecondaryClock is named {clock.name!r}: give the name "
                    "once, in the SecondaryClock or in clocks."
                )
        from surpyval.univariate.regression._aliasing import fit_columns

        d = _Data(
            x,
            clock,
            c,
            n,
            tl,
            clocks=(names[0], names[1]),
            Z=Z,
            names=None if Z is None else fit_columns(),
        )
        return _fit(self, d, init)

    @removed_arguments(
        "0.30", x_cols="x_col and x2_col", tl_cols="tl_col and tl2_col"
    )
    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: Any = None,
        init: npt.ArrayLike | None = None,
        *,
        x2_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        x2l_col: str | None = None,
        x2r_col: str | None = None,
        tl2_col: Any = None,
        tr_col: Any = None,
        x2_name: str | None = None,
        clocks: tuple[str, str] | None = None,
        Z_cols: str | list[str] | None = None,
        formula: str | None = None,
    ) -> EquivalenceModel:
        """
        Fit from a DataFrame: the main clock's columns as for any
        univariate fit (``x_col``, or ``xl_col`` and ``xr_col`` for
        intervals; ``c_col``, ``n_col``, ``tl_col``), and the second
        clock's: ``x2_col`` (or ``x2l_col`` and ``x2r_col`` for the
        windows of interval rows) and ``tl2_col``, its reading at entry.
        ``x2_name`` names the second clock (by default its column's name);
        the main clock is named after ``x_col``. ``tl_col`` and
        ``tl2_col`` also take one number for every row. The
        :class:`SecondaryClock` is built from the columns. Covariates are
        the columns ``Z_cols``, or a ``formula`` (which codes categories),
        and the model then predicts from a DataFrame too.

        ``x_cols=[main, second]`` and ``tl_cols``, the 0.28 form, were
        removed in v0.30.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> T = 2000 * rng.weibull(2.0, 300)
        >>> hours = T / (1 + 10 * rate)
        >>> df = pd.DataFrame({"hours": hours, "starts": rate * hours})
        >>> model = WeibullEquivalence.fit_from_df(
        ...     df, x_col="hours", x2_col="starts")
        >>> model.clocks
        ('hours', 'starts')
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        # 0.28's form, removed in v0.30: both clocks' columns in one list
        # (x_cols, also given by position where x_col now is; tl_cols).
        for given, old, advice in (
            (x_col, "x_cols", "x_col='hours', x2_col='starts'"),
            (tl_col, "tl_cols", "tl_col and tl2_col"),
        ):
            if isinstance(given, (list, tuple)):
                raise ValueError(
                    removed_message(
                        "EquivalenceFitter.fit_from_df: both clocks' "
                        f"columns in one list ({old}, the 0.28 form)",
                        (f"give them one each: {advice}", "0.30"),
                    )
                    + "."
                )
        names = [
            v
            for v in (
                x_col,
                xl_col,
                xr_col,
                c_col,
                n_col,
                x2_col,
                x2l_col,
                x2r_col,
            )
            if v is not None
        ] + [v for v in (tl_col, tl2_col, tr_col) if isinstance(v, str)]
        for col in names:
            if col not in df.columns:
                raise ValueError(
                    f"Column {col!r} is not in the DataFrame, whose "
                    f"columns are {list(df.columns)}."
                )

        def column(col: str) -> np.ndarray:
            return df[col].to_numpy(dtype=float)

        def window(
            point: str | None, lo: str | None, hi: str | None, what: str
        ) -> np.ndarray:
            one, two = f"{what}_col", f"{what}l_col and {what}r_col"
            if point is not None:
                if lo is not None or hi is not None:
                    raise ValueError(
                        f"Give {what} as one column ({one}) or as two "
                        f"({two}), not both."
                    )
                return column(point)
            if lo is None or hi is None:
                clock = "main" if what == "x" else "second"
                raise ValueError(
                    f"{one}, the column of the {clock} clock's readings, "
                    f"is needed (or {two}, for intervals)."
                )
            return np.column_stack([column(lo), column(hi)])

        x = window(x_col, xl_col, xr_col, "x")
        x2 = window(x2_col, x2l_col, x2r_col, "x2")

        def entry(col: Any) -> Any:
            if col is None:
                return None
            if isinstance(col, str):
                return column(col)
            return float(col)

        if clocks is not None:
            given = tuple(str(v) for v in clocks)
            if len(given) != 2:
                raise ValueError(
                    f"clocks names the two clocks; got {given!r}."
                )
            if x2_name is not None and x2_name != given[1]:
                raise ValueError(
                    f"clocks names the second clock {given[1]!r} and "
                    f"x2_name {x2_name!r}: name it once."
                )
            main, second = given
        else:
            main = x_col or "x1"
            second = x2_name or x2_col or "x2"
        clock = SecondaryClock(x2, tl=entry(tl2_col), name=second)
        from surpyval.univariate.regression.regression_data import FrameDesign

        design = FrameDesign(df, Z_cols, formula, optional=True)
        return design.fit(
            self.fit,
            x,
            clock,
            c=None if c_col is None else df[c_col].to_numpy(),
            n=None if n_col is None else df[n_col].to_numpy(),
            tl=entry(tl_col),
            clocks=(str(main), str(second)),
            init=init,
            tr=entry(tr_col),
            Z=design.Z,
        )

    @takes_unit
    def from_params(
        self,
        params: npt.ArrayLike,
        clocks: tuple[str, str] | None = None,
        feature_names: list[str] | None = None,
    ) -> EquivalenceModel:
        """
        A model with given parameters: the distribution's, then ``k``,
        then a coefficient for each covariate of ``feature_names``.
        It predicts but has no bounds (no covariance).

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.equivalent(100, 5))
        150.0
        """
        params = np.asarray(params, dtype=float).ravel()
        covariates = [] if feature_names is None else list(feature_names)
        names = [*self.parameter_names, *covariates]
        if params.size != len(names):
            raise ValueError(
                f"params holds {len(names)} values, {names}; got "
                f"{params.size}."
                + (
                    ""
                    if covariates
                    else " (Name covariates with feature_names=.)"
                )
            )
        k = params[len(self.parameter_names) - 1]
        if k < 0 or not np.isfinite(k):
            raise ValueError(f"k must be 0 or more; got {k}.")
        if not np.isfinite(params[len(self.parameter_names) :]).all():
            raise ValueError("The covariates' coefficients must be finite.")
        model = EquivalenceModel()
        model.dist = self.dist
        model.params = params
        model.feature_names = covariates or None
        model.clocks = ("x1", "x2") if clocks is None else tuple(clocks)
        model.maximum = "not applicable"
        model._covariance = None
        model._neg_ll = None
        model._null_neg_ll = None
        model._ic_n = None
        model.data = None
        return model


def _estimable(d: _Data) -> np.ndarray:
    """The columns of the covariates whose coefficients the data can tell,
    with one warning that names the others."""
    aliased = _aliased(d)
    if aliased.size:
        from surpyval.univariate.regression._aliasing import warn_aliased

        warn_aliased(
            aliased,
            "they are constant, or a combination of the other covariates "
            "and a constant, so their effect cannot be told from the "
            "others' and the scale of the life",
        )
    return np.setdiff1d(np.arange(len(d.names)), aliased)


def _coarse_profile(
    dist: Any, d: _Data, k_ref: float, can_be_zero: bool
) -> tuple[list[tuple[float, float, np.ndarray]], Any]:
    """The log-likelihood at a few values of ``k``, each with that ``k``
    and the other parameters there: where the search starts from. And that
    at ``k = 0`` (``None`` where it is impossible)."""
    candidates: list[tuple[float, float, np.ndarray]] = []
    for mult in (1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
        k = mult * k_ref
        try:
            ll, theta = _profile(dist, d, k)
        except Exception:
            continue
        if np.isfinite(ll):
            candidates.append((ll, k, theta))
    null = None
    if can_be_zero:
        try:
            ll0, theta0 = _profile(dist, d, 0.0)
            if np.isfinite(ll0):
                null = (ll0, theta0)
        except Exception:
            null = None
    if not candidates:
        raise ValueError(
            f"The {dist.name} distribution could not be fitted to the "
            "combined ages at any k: check the data (are there enough "
            "distinct failure ages?)."
        )
    return candidates, null


def _refit(fitter: EquivalenceFitter, d: _Data, init: Any) -> EquivalenceModel:
    """The fit to a resample, from the fit's own answer ``init``. With
    covariates each point of the coarse profile is a regression, so the
    search climbs from ``init`` alone where that gives a maximum clear of
    ``k = 0``."""
    if d.names:
        with quiet_maximum_warnings():
            model = _fit(fitter, d, init, coarse=False)
        if model.maximum in PASSED_CHECKS and model.k > 0.05 * d.k_ref():
            return model
    return _fit(fitter, d, init)


def _fit(
    fitter: EquivalenceFitter,
    d: _Data,
    init: Any = None,
    coarse: bool = True,
    again: int = 3,
    near: bool = False,
) -> EquivalenceModel:
    """The fit. Without ``coarse`` it searches from ``init`` alone, and
    not from the best of a coarse profile over ``k`` too, nor compares the
    answer with ``k = 0``. Where the proof of the answer meets a better one
    it is searched from there, up to ``again`` times; ``near`` searches
    from ``init`` alone, but for ``k = 0``."""
    from surpyval.univariate.parametric.fitters import (
        is_local_minimum,
        preconditioned_bfgs,
    )

    dist = fitter.dist
    names = d.names
    kept, given = _estimable(d), d
    d = d.with_covariates(kept)
    _refuse_separated(d)
    _equivalence_proof.refuse_one_age(fitter.name, dist, d)
    _equivalence_proof.refuse_every_k(dist, d)
    n_dist, spread = len(dist.bounds), np.std(d.Z, axis=0)
    k_ref = d.k_ref()
    can_be_zero = (
        d.i_obs_0.size == 0
        and not (d.i_left.size and (d.h[d.i_left] == 0).any())
        and not d.zero_width_at_k0
    )

    candidates: list[tuple[float, float, np.ndarray]] = []
    null = None
    if coarse:
        candidates, null = _coarse_profile(dist, d, k_ref, can_be_zero)
    starts = []
    if coarse and not near:
        starts = [max(candidates, key=lambda t: t[0])]
    if init is not None:
        init = np.asarray(init, dtype=float).ravel()
        wanted = [*fitter.parameter_names, *names]
        if init.size != len(wanted):
            raise ValueError(
                f"init holds {len(wanted)} values, {wanted}; got "
                f"{init.size}."
            )
        if near:
            # (a peak at k = 0 is found from next to it)
            init[n_dist] = max(init[n_dist], 1e-6 * k_ref)
        if init[n_dist] > 0:
            at = np.append(init[:n_dist], init[n_dist + 1 :][kept])
            # (an aliased coefficient's nan is not among them)
            starts.insert(0, (np.nan, float(init[n_dist]), at))

    best = None
    for _, k_start, theta_start in starts:
        tr = _Transform(dist, theta_start, k_start, spread)
        fun = _search_objective(dist, d, tr)
        jac = grad(fun)
        v0 = np.zeros(len(theta_start) + 1)
        with np.errstate(all="ignore"), ignoring_warnings():
            res = preconditioned_bfgs(
                fun, v0, jac=jac, floor=1.0, obj_scale=d.size
            )
        value = float(fun(res.x))
        if not np.isfinite(value):
            continue
        if best is None or value < best[0]:
            best = (value, tr, np.asarray(res.x, dtype=float))
    if best is None:
        raise ValueError(
            "The equivalent-scale search failed from every start: check "
            "the data, or give a start with init."
        )
    value, tr, v = best
    theta_list, k_hat, beta = tr.to_natural(v)
    theta = np.array([float(t) for t in [*theta_list, *beta]])
    k_hat = float(k_hat)

    maximum = reached(True)
    # On the boundary: k = 0 is at least as good as the search's answer.
    boundary = False
    if null is not None and (
        k_hat < _ZERO * k_ref or null[0] >= -value - 1e-10 * d.size
    ):
        boundary = True
        theta, k_hat = np.asarray(null[1], dtype=float), 0.0
        value = -null[0]

    with np.errstate(all="ignore"):
        if boundary:
            # The distribution's parameters at a verified maximum, and the
            # likelihood falling as k moves off 0.
            tr0 = _Transform(dist, theta, 1.0, spread)

            def fun_theta(u: Any) -> Any:
                th, _, be = tr0.to_natural(anp.concatenate([anp.zeros(1), u]))
                return -_log_lik(dist, d, th, 0.0, be)

            ok = is_local_minimum(
                fun_theta,
                grad(fun_theta),
                hessian(fun_theta),
                np.zeros(len(theta)),
                floor=1.0,
                obj_scale=d.size,
            )
            own, at = list(theta[:n_dist]), theta[n_dist:]
            slope = grad(lambda kk: _log_lik(dist, d, own, kk, at))(0.0)
            ok = ok and float(slope) * k_ref / d.size < 1e-4
            if not ok:
                maximum = "unverified"
        elif v[0] - np.log(k_ref / tr.k_ref) > _RUNAWAY:
            maximum = "no finite maximum"
        else:
            fun = _search_objective(dist, d, tr)
            if not is_local_minimum(
                fun, grad(fun), hessian(fun), v, floor=1.0, obj_scale=d.size
            ):
                maximum = "unverified"

    gap = None
    if not (fitted_anyway() or estimates_only_active()):
        proof = _equivalence_proof.judge(
            fitter.name, dist, d, theta[:n_dist], k_hat, theta[n_dist:]
        )
        if proof.refusal is not None:
            # (a limit does better than any answer: an ordinary peak short
            # of it is kept, and said to be no more than that)
            if maximum in PASSED_CHECKS and proof.at_peak:
                maximum = "local maximum"
            elif proof.better is None or not again:
                raise NoFiniteMaximumError(proof.refusal)
        if proof.better is not None and maximum != "local maximum" and again:
            start = np.zeros(n_dist + 1 + len(names))
            start[: n_dist + 1] = proof.better[: n_dist + 1]
            start[n_dist + 1 + kept] = proof.better[n_dist + 1 :]
            from surpyval.univariate.regression._aliasing import (
                collect_aliased,
            )

            with collect_aliased():
                near = proof.refusal is not None
                return _fit(fitter, given, start, coarse, again - 1, near)
        if proof.gap is not None and maximum in PASSED_CHECKS:
            maximum, gap = reached(True, proven=True), proof.gap

    _say_maximum(maximum, k_hat, d.clocks)

    model = EquivalenceModel()
    model.dist = dist
    fitted = np.concatenate([theta[:n_dist], [k_hat], theta[n_dist:]])
    model.params = np.full(n_dist + 1 + len(names), np.nan)
    estimated = np.append(np.arange(n_dist + 1), n_dist + 1 + kept)
    model.params[estimated] = fitted
    model.feature_names = names or None
    model.clocks = d.clocks
    model.data = d.to_arrays()
    model._data = d
    model.maximum, model.maximum_gap = maximum, gap
    model._neg_ll = float(
        -_log_lik(dist, d, list(theta[:n_dist]), k_hat, theta[n_dist:])
    )
    model._null_neg_ll = None if null is None else float(-null[0])
    model._ic_n = None
    model._covariance = _covariance(dist, d, fitted)
    if kept.size < len(names) and model._covariance is not None:
        whole = np.full((model.params.size,) * 2, np.nan)
        whole[np.ix_(estimated, estimated)] = model._covariance
        model._covariance = whole
    return model


def _say_maximum(maximum: str, k_hat: float, clocks: Any) -> None:
    """The warning of what the fit's answer is not."""
    a, b = clocks
    if maximum == "no finite maximum":
        warn_no_maximum(
            f"k, what one unit of {b} is worth in {a}, runs off towards "
            f"infinity (k = {k_hat:.4g}): the failures are explained by "
            f"{b} alone, and {a} adds nothing",
            "The reported k, its standard error and its bounds are "
            "meaningless",
            f"fit the distribution to {b} alone, or swap the clocks "
            f"(fit({b}, {a})), where the same finding is k = 0",
        )
    elif maximum == "unverified":
        warn_unverified("The equivalent-scale fit")
    elif maximum == "local maximum":
        warn_local_maximum(
            f"the likelihood is higher still as k goes to infinity, where "
            f"{b} alone explains the failures and {a} adds nothing",
            "The answer is the best peak short of that",
            f"compare it with the distribution fitted to {b} alone",
        )


def _refuse_separated(d: _Data) -> None:
    """Refuse covariates that separate the failures from the rest (a site
    where nothing failed): a direction of their coefficients that lowers no
    unit's likelihood and raises one, whatever ``k`` is, as it moves no
    failure's age."""
    if not d.names or fitted_anyway() or d.i_tl.size:
        return
    from surpyval.univariate.regression._no_maximum import refuse_separated
    from surpyval.utils.no_maximum_proof import rows_of

    low = np.where(d.c == -1, 0.0, 1.0)
    high = np.where(d.c == 1, np.inf, np.where(d.c == 2, 2.0, 1.0))
    refuse_separated(rows_of(low, high, d.Z, d.n), True, d.names)


def _covariance(dist: Any, d: _Data, params: np.ndarray) -> Any:
    """The inverse observed information over (the distribution's
    parameters, ``k``, the coefficients), or ``None`` where it is not
    positive definite."""
    at = len(dist.bounds)

    def nll(phi: Any) -> Any:
        return -_log_lik(
            dist, d, [phi[j] for j in range(at)], phi[at], phi[at + 1 :]
        )

    with np.errstate(all="ignore"):
        try:
            H = np.asarray(hessian(nll)(np.asarray(params, dtype=float)))
            if not np.isfinite(H).all():
                return None
            np.linalg.cholesky(0.5 * (H + H.T))
            cov = np.linalg.inv(H)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            return None
    return 0.5 * (cov + cov.T)


def _broadcast(t: Any, rate: Any) -> tuple[np.ndarray, np.ndarray, tuple]:
    t_arr = np.asarray(t, dtype=float)
    r_arr = np.asarray(rate, dtype=float)
    if (r_arr[np.isfinite(r_arr)] < 0).any():
        raise ValueError(
            "rate, the second clock's units per unit of the first "
            "(starts per hour), must be 0 or more."
        )
    tb, rb = np.broadcast_arrays(t_arr, r_arr)
    return tb.ravel(), rb.ravel(), tb.shape


def _reshape(values: np.ndarray, shape: tuple, two_sided: bool) -> Any:
    out = np.asarray(values, dtype=float)
    out = out.reshape(shape + ((2,) if two_sided else ()))
    if out.ndim == 0:
        return out[()]
    return out


def _one_rate(rate: Any) -> float:
    """``rate`` as the one usage rate ``at_usage`` binds: a finite number,
    0 or more, refused (saying what to do) otherwise."""
    arr = np.asarray(rate, dtype=float)
    if arr.ndim != 0:
        if arr.size != 1:
            raise ValueError(
                "at_usage takes one rate and gives the life of a unit used "
                f"at it; got {arr.size} rates. Call it once per rate, "
                "[model.at_usage(r) for r in rates], or pass every rate to "
                "the *_at_usage methods, model.sf_at_usage(x, rates)."
            )
        arr = arr.reshape(())
    r = float(arr)
    if not np.isfinite(r) or r < 0:
        raise ValueError(
            "rate, the second clock's units per unit of the first (starts "
            f"per hour), must be a finite number, 0 or more; got {rate!r}."
        )
    return r


class LifeAtUsage:
    r"""
    The lifetime distribution of a unit used at one constant rate: a
    fitted equivalent-scale model (:func:`Equivalence`) with the rate
    bound, as a plain life model on the first clock.

    ``model.at_usage(rate)`` returns one. ``rate`` is the second clock's
    units per unit of the first, in the model's own units: starts per
    hour for a model fitted to ``(hours, starts)``. A unit used at that
    rate ages :math:`a = 1 + k \cdot rate` units of the combined clock per
    unit of the first, so its life on the first clock is the combined life
    divided by :math:`a`. Every function takes ages (or probabilities) on
    the first clock only, as a univariate model's do, and answers on the
    first clock: ``sf(x)`` is ``model.sf_at_usage(x, rate)``, and so for
    ``ff``, ``hf``, ``qf``, ``mean``, ``cb`` (``cb_at_usage``) and
    ``quantile_cb`` (``quantile_cb_at_usage``); ``df(x)`` is the density
    per unit of the first clock, :math:`a f(a x)`, and ``Hf(x)`` the
    cumulative hazard :math:`H(a x)`. The second clock's age at a first
    clock age ``x`` is ``rate * x``.

    ``random(size)`` is ``qf(U)`` for uniform ``U``, as
    ``Parametric.random`` is, so the same ``random_state`` gives common
    random numbers across models (and the first clock's ages that
    ``model.random(size, rate)`` draws). The bounds (``cb``,
    ``quantile_cb``, ``rmst``) carry the uncertainty of :math:`k` and of
    the distribution together; a model built from given parameters has
    none, and they refuse, saying so.

    It is a view, not a copy: it holds the model and the rate, and every
    call goes to the model, so it has no ``to_dict`` of its own; save the
    model (``model.to_dict()``) and the rate.

    Attributes
    ----------
    model : EquivalenceModel
        The fitted equivalent-scale model.
    rate : float
        The usage rate, the second clock's units per unit of the first.
    Z : numpy array or None
        The unit's covariates, for a model fitted with some.

    Examples
    --------
    >>> from surpyval import WeibullEquivalence
    >>> model = WeibullEquivalence.from_params(
    ...     [2000, 2, 10], clocks=("hours", "starts"), unit="hours")
    >>> life = model.at_usage(0.1)  # 0.1 starts per hour
    >>> life
    LifeAtUsage(WeibullEquivalence, clocks=('hours', 'starts'), rate=0.1)
    >>> life.acceleration  # 1 + k rate: two equivalent hours per hour
    2.0
    >>> life.sf([500, 1000]).round(4)
    array([0.7788, 0.3679])
    >>> float(life.qf(0.1).round(1))  # its B10 life, in hours
    324.6
    >>> bool(life.sf(1000) == model.sf_at_usage(1000, 0.1))
    True
    """

    def __init__(self, model: Any, rate: Any, Z: Any = None) -> None:
        self.model = model
        self.rate = _one_rate(rate)
        self.Z = model._one_row(Z)

    @property
    def clocks(self) -> tuple:
        """The model's names of its two clocks, first then second."""
        return tuple(self.model.clocks)

    @property
    def unit(self) -> str | None:
        """The model's unit label, as typed (the unit of this life's
        ages), or ``None``."""
        return getattr(self.model, "unit", None)

    @property
    def acceleration(self) -> float:
        """``1 + k rate``: the combined clock's units per unit of the
        first, at this rate."""
        return 1.0 + self.model.k * self.rate

    @property
    def _pace(self) -> float:
        """How fast the unit ages on the first clock: the
        :attr:`acceleration`, times its covariates'."""
        return self.acceleration * float(self.model._factor(self.Z, 1)[0])

    def sf(self, x: npt.ArrayLike) -> Any:
        """The survival at ages ``x`` on the first clock:
        ``model.sf_at_usage(x, rate)``."""
        return self.model.sf_at_usage(x, self.rate, Z=self.Z)

    def ff(self, x: npt.ArrayLike) -> Any:
        """The failure probability at ages ``x`` on the first clock:
        ``model.ff_at_usage(x, rate)``."""
        return self.model.ff_at_usage(x, self.rate, Z=self.Z)

    def df(self, x: npt.ArrayLike) -> Any:
        """The density per unit of the first clock at ages ``x``:
        ``a model.df(a x)``, ``a`` the :attr:`acceleration`."""
        tb, rb, shape = _broadcast(x, self.rate)
        a = self._pace
        out = np.asarray(self.model._base.df(tb * a), dtype=float) * a
        return _reshape(out, shape, False)

    def hf(self, x: npt.ArrayLike) -> Any:
        """The hazard per unit of the first clock at ages ``x``:
        ``model.hf_at_usage(x, rate)``."""
        return self.model.hf_at_usage(x, self.rate, Z=self.Z)

    def Hf(self, x: npt.ArrayLike) -> Any:
        """The cumulative hazard at ages ``x`` on the first clock:
        ``model.Hf(a x)``, ``a`` the :attr:`acceleration`."""
        tb, rb, shape = _broadcast(x, self.rate)
        out = np.asarray(self.model._base.Hf(tb * self._pace), dtype=float)
        return _reshape(out, shape, False)

    def qf(self, p: npt.ArrayLike) -> Any:
        """The age on the first clock by which a fraction ``p`` have
        failed: ``model.qf_at_usage(p, rate)``."""
        return self.model.qf_at_usage(p, self.rate, Z=self.Z)

    def random(self, size: int, random_state: Any = None) -> np.ndarray:
        """
        Draw ``size`` lives on the first clock of units used at this
        rate.

        Each draw is ``qf(u)`` for one uniform ``u``, drawn as
        ``Parametric.random`` draws them, so the same ``random_state``
        gives common random numbers across models, and the same draws as
        the first clock of ``model.random(size, rate)``.

        Parameters
        ----------
        size : int
            The number of draws.
        random_state : None, int or numpy.random.Generator, optional
            ``None`` (the default) draws from numpy's global generator, so
            ``np.random.seed`` reproduces the draw; an int or a
            ``Generator`` gives a stream of its own.

        Returns
        -------
        numpy array
            ``size`` lives on the first clock.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> life = model.at_usage(0.1)
        >>> hours, _ = model.random(3, rate=0.1, random_state=7)
        >>> bool((life.random(3, random_state=7) == hours).all())
        True
        """
        from surpyval.univariate.parametric.parametric import uniform_draws

        u = np.asarray(uniform_draws(int(size), random_state), dtype=float)
        T = np.asarray(self.model.dist.qf(u, *self.model.dist_params))
        return np.asarray(T, dtype=float) / self._pace

    def mean(self, tau: float | None = None) -> float:
        """
        The mean life on the first clock, ``model.mean_at_usage(rate)``;
        with ``tau``, the restricted mean up to ``tau`` on the first clock
        (the area under :meth:`sf` from 0 to ``tau``), the point value of
        :meth:`rmst`.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> life = WeibullEquivalence.from_params([2000, 2, 10]).at_usage(0.1)
        >>> round(life.mean(), 1)
        886.2
        >>> round(life.mean(tau=500), 1)
        461.3
        """
        if tau is None:
            return float(self.model.mean_at_usage(self.rate, Z=self.Z))
        tau = _check_tau(tau)
        a = self._pace
        return float(self.model._base.mean(tau=tau * a)) / a

    @wald_needs_a_maximum
    def rmst(self, tau: float, alpha_ci: float = 0.05) -> dict:
        """
        The restricted mean life up to ``tau`` on the first clock, with
        its Wald interval: the delta method over every parameter (``k``
        included), on the logit of its fraction of ``tau`` so that it
        stays in ``(0, tau)``, as ``Parametric.rmst`` forms it.

        Returns
        -------
        dict
            ``{"rmst", "se", "lower", "upper", "tau"}``, as
            ``Parametric.rmst``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> res = model.at_usage(0.1).rmst(500)
        >>> round(res["lower"], 1) < round(res["rmst"], 1) < res["upper"]
        True
        """
        from surpyval._likelihood_ratio.search import central_jacobian

        check_alpha_ci(alpha_ci)
        tau = _check_tau(tau)
        try:
            cov = self.model.covariance()
        except ValueError as error:
            raise ValueError(
                "{} The point estimate alone is life.mean(tau={:g}).".format(
                    str(error), tau
                )
            ) from None
        dist, r = self.model.dist, self.rate
        at, z = self.model._k_at, self.model._rows(self.Z, 1)

        def rmst_of(phi: npt.NDArray) -> Any:
            a = (1.0 + phi[at] * r) * float(np.exp(z @ phi[at + 1 :])[0])
            base = dist.from_params(list(phi[:at]))
            return np.array([float(base.mean(tau=tau * a)) / a])

        phi = self.model._estimated()
        cov = self.model._estimated_covariance()
        value = float(rmst_of(phi)[0])
        with np.errstate(all="ignore"):
            g = np.ravel(central_jacobian(rmst_of, phi))
            se = float(np.sqrt(max(float(g @ cov @ g), 0.0)))
            z = norm.ppf(1.0 - alpha_ci / 2.0)
            if tau == 0 or se == 0 or not 0 < value < tau:
                lower = upper = value
            else:
                psi = np.log(value) - np.log(tau - value)
                se_psi = se * (1.0 / value + 1.0 / (tau - value))
                lower = float(tau * expit(psi - z * se_psi))
                upper = float(tau * expit(psi + z * se_psi))
        return {
            "rmst": value,
            "se": se,
            "lower": lower,
            "upper": upper,
            "tau": tau,
        }

    def cb(self, x: npt.ArrayLike, **kwargs: Any) -> Any:
        """
        Confidence bounds on ``sf``, ``ff`` or ``Hf`` at ages ``x`` on the
        first clock: ``model.cb_at_usage(x, rate, **kwargs)`` (``on="sf"``
        by default, and its ``alpha_ci``, ``bound``, ``method``,
        ``n_boot`` and ``random_state``).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.at_usage(0.5).cb(500).round(3)
        array([0.061, 0.14 ])
        """
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        return self.model.cb_at_usage(x, self.rate, Z=self.Z, **kwargs)

    def quantile_cb(self, p: npt.ArrayLike, **kwargs: Any) -> Any:
        """Confidence bounds on the life ``qf(p)``:
        ``model.quantile_cb_at_usage(p, rate, **kwargs)`` (its
        ``method``, Wald by default, among them)."""
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        return self.model.quantile_cb_at_usage(
            p, self.rate, Z=self.Z, **kwargs
        )

    def mean_cb(self, **kwargs: Any) -> Any:
        """Confidence bounds on the :meth:`mean` life:
        ``model.mean_cb_at_usage(rate, **kwargs)`` (its ``method``, Wald by
        default, among them)."""
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        return self.model.mean_cb_at_usage(self.rate, Z=self.Z, **kwargs)

    def __repr__(self) -> str:
        covariates = "" if self.Z is None else f", Z={self.Z.tolist()}"
        return "LifeAtUsage({}Equivalence, clocks={!r}, rate={:g}{})".format(
            self.model.dist.name, self.clocks, self.rate, covariates
        )


def _check_tau(tau: Any) -> float:
    """A restricted mean's horizon: a finite number, 0 or more."""
    try:
        t = float(tau)
    except (TypeError, ValueError):
        t = np.nan
    if np.ndim(tau) != 0 or not np.isfinite(t) or t < 0:
        raise ValueError(
            "tau, the horizon of the restricted mean on the first clock, "
            f"must be one finite number, 0 or more; got {tau!r}."
        )
    return t


@names_its_missing_bounds
class EquivalenceModel(InformationCriteriaMixin, SerialisableMixin):
    r"""
    A fitted equivalent time scale (:func:`Equivalence`): the combined
    clock :math:`T = x_1 + k\,x_2` and a lifetime distribution on it.

    ``params`` are the distribution's parameters on :math:`T`, then
    :math:`k`, what one unit of the second clock is worth on the first
    (``parameter_names`` names them). ``sf``, ``ff``, ``df``, ``hf``,
    ``Hf``, ``qf``, ``mean`` and ``cb`` are the distribution's on the
    combined scale; :meth:`equivalent` gives a unit's :math:`T`; the
    ``*_at_usage`` methods give the life of a unit that uses the second
    clock at a constant ``rate`` per unit of the first (starts per hour),
    in the first clock's units, with bounds that include :math:`k`'s
    uncertainty.

    A model fitted with covariates (``Z=``) has their coefficients last in
    ``params``, and every prediction and bound takes ``Z``, one row for
    all or one per ``x``: the unit then ages ``exp(beta'z)`` times as fast,
    so a function of the combined age ``x`` is the distribution's at
    ``x exp(beta'z)``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullEquivalence
    >>> rng = np.random.default_rng(1)
    >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
    >>> T = 2000 * rng.weibull(2.0, 300)
    >>> hours = T / (1 + 10 * rate)
    >>> model = WeibullEquivalence.fit(hours, rate * hours,
    ...                                    clocks=("hours", "starts"))
    >>> model.parameter_names
    ['alpha', 'beta', 'k']
    >>> model.param_cb("k").round(1)
    array([ 8. , 12.1])
    >>> float(model.qf_at_usage(0.1, rate=0.1).round(0))  # B10 in hours
    312.0
    """

    _repr_title = "Equivalence SurPyval Model"

    dist: Any
    params: np.ndarray
    clocks: tuple
    data: Any
    maximum: str
    #: The most the log-likelihood can be below its highest value, where
    #: that is proven (``maximum`` is then ``"verified"``)
    maximum_gap: float | None = None
    _covariance: Any
    _null_neg_ll: Any
    _neg_ll: Any
    _data: Any
    feature_names: list[str] | None = None
    formula: Any = None
    _model_spec: Any = None

    # -- what it is ----------
    @property
    def parameter_names(self) -> list[str]:
        """The distribution's parameter names, then ``"k"``, then the
        covariates'."""
        names = self.feature_names or []
        return [*self.dist.parameter_names, "k", *names]

    @property
    def covariance_names(self) -> list[str]:
        """The names of :meth:`covariance`'s rows: ``parameter_names``."""
        return self.parameter_names

    @property
    def k(self) -> float:  # type: ignore[override]
        """What one unit of the second clock is worth in units of the
        first (hours per start)."""
        return float(self.params[self._k_at])

    @property
    def _k_at(self) -> int:
        """Where ``k`` is in ``params``: after the distribution's."""
        return len(self.dist.parameter_names)

    @property
    def dist_params(self) -> np.ndarray:
        """The distribution's parameters on the combined scale."""
        return np.asarray(self.params[: self._k_at], dtype=float)

    @property
    def coefficients(self) -> np.ndarray:
        """The covariates' coefficients (``nan`` for one that the data
        cannot tell from the others): a unit ages ``exp(coefficients @ z)``
        times as fast. Empty for a model with no covariates.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params(
        ...     [2000, 2, 10, 0.7], feature_names=["hot"])
        >>> model.coefficients
        array([0.7])
        """
        return np.asarray(self.params[self._k_at + 1 :], dtype=float)

    # -- covariates ----------
    def _rows(self, Z: Any, size: int) -> np.ndarray:
        """``Z`` as the covariates of ``size`` points (those that were
        estimated), checked: one row for all of them, or one each."""
        names = self.feature_names or []
        if not names:
            if Z is not None:
                raise ValueError(
                    "This model was fitted with no covariates: leave Z out, "
                    "or fit it with them, fit(..., Z=)."
                )
            return np.zeros((size, 0))
        if Z is None:
            raise ValueError(
                f"This model was fitted with covariates, {names}: give Z, "
                "one row for every point or one row each."
            )
        from surpyval.univariate.regression.regression_data import (
            check_covariate_width,
            prepare_Z,
        )

        rows = prepare_Z(Z, self.feature_names, self._model_spec)
        check_covariate_width(rows, names)
        rows = np.asarray(rows, dtype=float).reshape(-1, len(names))
        if len(rows) not in (1, size):
            raise ValueError(
                f"Z has {len(rows)} rows for {size} points: give one row "
                "for all of them, or one each."
            )
        kept = np.isfinite(self.coefficients)
        return np.broadcast_to(rows[:, kept], (size, int(kept.sum())))

    def _factor(self, Z: Any, size: int) -> np.ndarray:
        """How many times as fast each of ``size`` points' unit ages for
        its covariates."""
        beta = self.coefficients
        with np.errstate(over="ignore"):
            return np.exp(self._rows(Z, size) @ beta[np.isfinite(beta)])

    def _one_row(self, Z: Any) -> np.ndarray | None:
        """One unit's covariates as an array of the model's columns, or
        ``None`` for a model that has none."""
        self._rows(Z, 1)
        if Z is None:
            return None
        from surpyval.univariate.regression.regression_data import prepare_Z

        return np.ravel(prepare_Z(Z, self.feature_names, self._model_spec))

    def _estimated(self) -> np.ndarray:
        """``params`` less the coefficients that were not estimated."""
        params = np.asarray(self.params, dtype=float)
        return params[np.isfinite(params)]

    def _estimated_covariance(self) -> np.ndarray:
        kept = np.flatnonzero(np.isfinite(np.asarray(self.params, float)))
        return self.covariance()[np.ix_(kept, kept)]

    @property
    def _base(self) -> Any:
        """The distribution on the combined scale, as a univariate model
        (for its functions)."""
        cached = self.__dict__.get("_base_model")
        if cached is None or not np.array_equal(
            cached.params, self.dist_params
        ):
            cached = self.dist.from_params(list(self.dist_params))
            self.__dict__["_base_model"] = cached
        return cached

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state.pop("_base_model", None)
        # Kept likelihood-ratio searches and bootstrap refits hold
        # closures over the model; they are rebuilt where asked for.
        state.pop("_lr_search", None)
        state.pop("_refit_bounds", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def _parameter_bounds(self) -> list[tuple]:
        """The support of each of ``params``: the distribution's, then
        ``k >= 0``, then the coefficients'."""
        free = [(None, None)] * self.coefficients.size
        return [*self.dist.bounds, (0, None), *free]

    def _ic_k(self) -> float:
        # The number of fitted parameters (``k``, the attribute, is the
        # clocks' exchange rate).
        return float(self._estimated().size)

    def _on_combined(self, name: str, x: Any, Z: Any) -> Any:
        """The distribution's function ``name`` at the combined ages (or
        probabilities) ``x`` of units with the covariates ``Z``."""
        own = getattr(self._base, name)
        if Z is None and not self.feature_names:
            return own(x)
        at = np.asarray(x, dtype=float)
        flat = at.ravel()
        factor = self._factor(Z, flat.size)
        with np.errstate(over="ignore"):
            if name == "qf":
                out = np.asarray(own(flat), dtype=float) / factor
            else:
                out = np.asarray(own(flat * factor), dtype=float)
            if name in ("df", "hf"):
                out = out * factor
        return out.reshape(at.shape)

    # -- the combined clock ----------
    def equivalent(self, x1: npt.ArrayLike, x2: npt.ArrayLike) -> Any:
        """
        The combined age ``x1 + k x2`` (equivalent hours) of units with
        those ages on the two clocks.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> model.equivalent([100, 200], [5, 0])
        array([150., 200.])
        """
        out = np.asarray(x1, dtype=float) + self.k * np.asarray(
            x2, dtype=float
        )
        return out[()] if out.ndim == 0 else out

    # -- on the combined scale ----------
    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, *, Z: Any = None) -> Any:
        """
        The survival function at combined ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.sf(2000).round(4))
        0.3679
        """
        return self._on_combined("sf", x, Z)

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, *, Z: Any = None) -> Any:
        """
        The failure probability at combined ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.ff(2000).round(4))
        0.6321
        """
        return self._on_combined("ff", x, Z)

    @keeps_query_shape
    def df(self, x: npt.ArrayLike, *, Z: Any = None) -> Any:
        """
        The density at combined ages ``x`` (per unit of the combined
        clock).

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.df(1000).round(7))
        0.0003894
        """
        return self._on_combined("df", x, Z)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike, *, Z: Any = None) -> Any:
        """
        The hazard rate at combined ages ``x`` (per unit of the combined
        clock).

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.hf(1000))
        0.0005
        """
        return self._on_combined("hf", x, Z)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, *, Z: Any = None) -> Any:
        """
        The cumulative hazard at combined ages ``x``.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.Hf(2000))
        1.0
        """
        return self._on_combined("Hf", x, Z)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, *, Z: Any = None) -> Any:
        """
        The combined age by which a fraction ``p`` has failed.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.qf(0.1).round(1))
        649.2
        """
        return self._on_combined("qf", p, Z)

    def mean(self, *, Z: Any = None) -> Any:
        """
        The mean life on the combined clock (one for each row of ``Z``).

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> round(model.mean(), 1)
        1772.5
        """
        return self._over_rows(float(self._base.mean()), Z)

    def _over_rows(self, life: Any, Z: Any) -> Any:
        """A mean life divided by the factor of each row of ``Z``: one
        number for one row (or no covariates)."""
        if Z is None and not self.feature_names:
            return life
        many = np.ndim(Z) == 2
        count = len(Z) if many else np.size(Z)
        if not many and len(self.feature_names or []) != 1:
            count = 1
        out = life / self._factor(Z, count)
        return out if many or out.size > 1 else float(out[0])

    # -- along a usage path ----------
    def _T(self, t: Any, rate: Any, Z: Any = None) -> Any:
        """The age ``t`` on the first clock as an age of the distribution:
        on the combined clock, times the covariates' factor."""
        T = t * (1.0 + self.k * rate)
        if Z is None and not self.feature_names:
            return T
        return T * self._factor(Z, np.size(T)).reshape(np.shape(T))

    def sf_at_usage(
        self, x: npt.ArrayLike, rate: npt.ArrayLike, *, Z: Any = None
    ) -> Any:
        """
        The survival at age ``x`` on the first clock (hours) of a unit
        that uses the second clock at ``rate`` per unit of the first
        (starts per hour): ``sf(x (1 + k rate))``. ``x`` and ``rate``
        broadcast together.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> model.sf_at_usage(1000, rate=[0.0, 0.1]).round(4)
        array([0.7788, 0.3679])
        """
        tb, rb, shape = _broadcast(x, rate)
        out = np.asarray(self._base.sf(self._T(tb, rb, Z)), dtype=float)
        return _reshape(out, shape, False)

    def ff_at_usage(
        self, x: npt.ArrayLike, rate: npt.ArrayLike, *, Z: Any = None
    ) -> Any:
        """
        The failure probability at age ``x`` on the first clock of a unit
        used at ``rate`` (see :meth:`sf_at_usage`).

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.ff_at_usage(1000, rate=0.1).round(4))
        0.6321
        """
        tb, rb, shape = _broadcast(x, rate)
        out = np.asarray(self._base.ff(self._T(tb, rb, Z)), dtype=float)
        return _reshape(out, shape, False)

    def hf_at_usage(
        self, x: npt.ArrayLike, rate: npt.ArrayLike, *, Z: Any = None
    ) -> Any:
        """
        The hazard per unit of the first clock (per hour) at age ``x`` of
        a unit used at ``rate``: ``hf(T) (1 + k rate)``.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.hf_at_usage(500, rate=0.1))
        0.001
        """
        tb, rb, shape = _broadcast(x, rate)
        T = self._T(tb, rb, Z)
        out = np.asarray(self._base.hf(T), dtype=float) * (1.0 + self.k * rb)
        if self.feature_names:
            out = out * self._factor(Z, tb.size)
        return _reshape(out, shape, False)

    def qf_at_usage(
        self, p: npt.ArrayLike, rate: npt.ArrayLike, *, Z: Any = None
    ) -> Any:
        """
        The age on the first clock (hours) by which a fraction ``p`` of
        units used at ``rate`` have failed: the B-life along that usage,
        ``qf(p) / (1 + k rate)``. The second clock's age then is ``rate``
        times it.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> model.qf_at_usage(0.1, rate=[0.0, 0.1]).round(1)
        array([649.2, 324.6])
        """
        pb, rb, shape = _broadcast(p, rate)
        q = np.asarray(self._on_combined("qf", pb, Z), dtype=float)
        return _reshape(q / (1.0 + self.k * rb), shape, False)

    def mean_at_usage(self, rate: npt.ArrayLike, *, Z: Any = None) -> Any:
        """
        The mean life on the first clock of units used at ``rate``.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> float(model.mean_at_usage(0.1).round(1))
        886.2
        """
        r = np.asarray(rate, dtype=float)
        out = self.mean(Z=Z) / (1.0 + self.k * r)
        return out[()] if np.ndim(out) == 0 else out

    def at_usage(self, rate: float, *, Z: Any = None) -> LifeAtUsage:
        """
        The life of a unit used at one constant ``rate``, as a plain life
        model on the first clock: an object whose ``sf``, ``ff``, ``df``,
        ``hf``, ``Hf``, ``qf``, ``random``, ``mean``, ``rmst``, ``cb``,
        ``quantile_cb`` and ``mean_cb`` take ages (or probabilities) on the
        first clock only, each this model's ``*_at_usage`` at ``rate``. Hand
        it to code that expects a univariate model ("the life of a pump making
        0.1 starts per hour").

        Parameters
        ----------
        rate : float
            The second clock's units per unit of the first, in the
            model's units (starts per hour for a model fitted to hours
            and starts): one finite number, 0 or more. Several rates are
            refused: call it once per rate.
        Z : array_like, optional
            The unit's covariates, one row, for a model fitted with some.

        Returns
        -------
        LifeAtUsage
            A view on this model at ``rate``.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> round(model.at_usage(0.1).mean(), 1)
        886.2
        """
        return LifeAtUsage(self, rate, Z)

    # -- uncertainty ----------
    @says_its_state
    def covariance(self) -> np.ndarray:
        """
        The covariance of ``params`` (the distribution's parameters, then
        ``k``): the inverse observed information at the maximum. Raises
        a ``ValueError`` where there is none (a model from
        ``from_params``, or an information matrix that is not positive
        definite).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.covariance().shape
        (3, 3)
        """
        if self._covariance is None:
            raise ValueError(
                "This model has no covariance: it was built from given "
                "parameters (from_params), or the information matrix at "
                "the fit was not positive definite. Fit it to data for "
                "bounds."
            )
        return np.asarray(self._covariance)

    @says_its_state
    def standard_errors(self) -> np.ndarray:
        """
        The standard errors of ``params``, the square roots of the
        diagonal of :meth:`covariance`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.standard_errors().shape
        (3,)
        """
        return standard_errors_of(self.covariance())

    def _index(self, name: str) -> int:
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                f"Unknown parameter {name!r}; the model's parameters are "
                f"{names}."
            )
        return names.index(name)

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
        The confidence bound on a parameter, ``k`` or one of the
        distribution's.

        ``method="wald"`` (the default) is a symmetric bound from the
        standard error on the log scale of a positive parameter (so it
        stays positive). Where ``k`` is fitted at 0 (the second clock
        does not matter) it has no Wald bound.

        ``method="lr"`` is the profile-likelihood bound: the parameter's
        profile deviance walked out from the estimate to the chi-squared
        critical value (Cox & Hinkley 1974, section 9.3; Meeker & Escobar
        1998, section 8.3). On ``k`` it starts at 0 where the deviance
        stays below the critical value down to ``k = 0``.

        ``method="bootstrap"`` and ``method="bca"`` are the percentile
        and BCa intervals of the case bootstrap: the units resampled
        ``n_boot`` times (seeded by ``random_state``), each with its
        readings on both clocks, and the model refitted to each. Where
        ``k`` is fitted at 0 the BCa interval's normal-theory corrections
        do not hold on the edge (Efron & Tibshirani 1993, ch. 14 assume an
        interior estimate): use ``method="lr"`` or ``"bootstrap"`` for it.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.param_cb("k").round(2)
        array([ 8. , 12.1])
        >>> model.param_cb("k", method="lr").round(2)
        array([ 7.99, 12.12])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(
            self, "param_cb", method, ("wald", "lr", "bootstrap", "bca")
        )
        i = self._index(name)
        if np.isnan(self.params[i]):
            from surpyval.univariate.regression._aliasing import (
                not_estimated_bound,
                warn_not_estimated,
            )

            warn_not_estimated([name])
            return not_estimated_bound(name, bound)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            out = _equivalence_bounds.lr_param_cb(self, name, alpha_ci, bound)
            return out if bound == "two-sided" else out[0]
        if method != "wald":
            out = _equivalence_bounds.boot_param_cb(
                self, i, method, alpha_ci, bound, n_boot, random_state
            )
            return out if bound == "two-sided" else out[0]
        p_hat = float(self.params[i])
        var = float(self.covariance()[i, i])
        lower: float | None
        upper: float | None
        advice: str | None
        if name == "k":
            lower, upper = 0.0, None
            advice = "use method='lr', the profile-likelihood bound"
        elif i > self._k_at:
            lower = upper = advice = None
        else:
            lo, hi = self.dist.bounds[i]
            lower = None if lo is None else float(lo)
            upper = None if hi is None else float(hi)
            advice = None
        out = wald_bound_on_support(
            p_hat, var, lower, upper, alpha_ci, bound, name, advice
        )
        out = np.asarray(out, dtype=float)
        return out if bound == "two-sided" else out[0]

    def k_lr_test(self) -> dict:
        """
        The likelihood-ratio test that the second clock does not matter
        (``k = 0``): the statistic, twice the gain in log-likelihood from
        fitting ``k``, and its p-value. ``k = 0`` is on the edge of the
        parameter space, so the statistic is referred to an even mixture
        of 0 and a chi-square with 1 degree of freedom (Self and Liang,
        1987): the p-value is half the chi-square's. Where a unit failed
        with no age on the first clock, ``k = 0`` is impossible and the
        p-value is 0.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> test = WeibullEquivalence.fit(hours, rate * hours).k_lr_test()
        >>> test["p_value"] < 1e-10
        True
        """
        if self._neg_ll is None:
            raise ValueError(
                "The test needs a fitted model; this one was built from "
                "given parameters."
            )
        if self._null_neg_ll is None:
            stat = np.inf
        else:
            stat = max(2.0 * (self._null_neg_ll - self._neg_ll), 0.0)
        p = 0.5 * float(chi2.sf(stat, 1)) if stat > 0 else 1.0
        return {
            "statistic": float(stat),
            "p_value": p,
            "null": "k = 0",
            "reference": "0.5 chi2(0) + 0.5 chi2(1)",
        }

    def _check_cb(self, method: Any, on: str, name: str) -> str:
        """The bound ``name`` is asked for, each carrying the uncertainty
        of ``k`` and the distribution together."""
        method = check_bound_method(
            self, name, method, ("wald", "lr", "bootstrap", "bca")
        )
        if on not in _CB_ON:
            raise option_error("on", on, _CB_ON)
        return method

    def _other_sf_band(
        self,
        method: str,
        t: np.ndarray,
        rate: np.ndarray | None,
        on: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        Z: Any,
    ) -> np.ndarray:
        """``cb`` or ``cb_at_usage`` (``rate`` given) by the likelihood
        ratio or the bootstrap (``_equivalence_bounds``)."""
        on = {"R": "sf", "F": "ff"}.get(on, on)
        if method == "lr":
            out = _equivalence_bounds.lr_sf_band(
                self, t, rate, on, alpha_ci, bound, Z
            )
            return out if bound == "two-sided" else out[:, 0]
        return _equivalence_bounds.boot_sf_band(
            self, t, rate, on, method, alpha_ci, bound, n_boot, random_state, Z
        )

    def _sf_band(
        self,
        T_of: Any,
        n_points: int,
        alpha_ci: float,
        bound: str,
        on: str,
    ) -> np.ndarray:
        """The Wald band on ``on`` at the combined ages ``T_of(phi)``,
        ``phi`` the parameters that were estimated."""
        cov = self._estimated_covariance()
        phi, at = self._estimated(), self._k_at
        dist = self.dist

        def S(p: Any) -> Any:
            return dist.sf(T_of(p), *[p[j] for j in range(at)])

        with np.errstate(all="ignore"):
            J = np.asarray(jacobian(S)(phi), dtype=float).reshape(
                n_points, phi.size
            )
            var = np.einsum("ij,jk,ik->i", J, cov, J)
            se = np.sqrt(np.maximum(var, 0.0))
            T = np.asarray(T_of(phi), dtype=float)
            sf_hat = np.asarray(dist.sf(T, *phi[:at]), dtype=float)
            ff_hat = np.asarray(dist.ff(T, *phi[:at]), dtype=float)
            name = {"R": "sf", "F": "ff"}.get(on, on)
            out = sf_link_bound(
                sf_hat, se, alpha_ci, bound, cb_link(dist), ff_hat, name
            )
        nan = ~np.isfinite(T)
        if nan.any():
            out = np.array(out, dtype=float)
            out[nan] = np.nan
        return out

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
        *,
        Z: Any = None,
    ) -> Any:
        """
        Confidence bounds on ``sf``, ``ff`` or ``Hf`` at combined ages
        ``x``. A two-sided bound puts ``[lower, upper]`` on the last
        axis. Each carries the uncertainty of ``k`` and the distribution
        together.

        ``method="wald"`` (the default) is the delta method over every
        parameter. ``method="lr"`` is the profile-likelihood bound, the
        extreme of ``log Hf`` over the likelihood-ratio region (Meeker &
        Escobar 1998, section 8.3.2). ``method="bootstrap"`` and
        ``method="bca"`` are the percentile and BCa intervals of the
        refits' ``Hf`` (``n_boot`` refits, seeded by ``random_state``).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.cb([1000, 2000]).round(3)
        array([[0.696, 0.814],
               [0.254, 0.428]])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_cb(method, on, "cb")
        warn_past_tested(alpha_ci, method)
        xb = np.asarray(x, dtype=float)
        flat = xb.ravel()
        if flat.size == 0:
            return np.empty(xb.shape + ((2,) if bound == "two-sided" else ()))
        if method != "wald":
            out = self._other_sf_band(
                method,
                flat,
                None,
                on,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                Z,
            )
            return _reshape(out, xb.shape, bound == "two-sided")
        z, at = self._rows(Z, flat.size), self._k_at

        def aged(p: Any) -> Any:
            return flat * anp.exp(anp.dot(z, p[at + 1 :])) if z.size else flat

        out = self._sf_band(aged, flat.size, alpha_ci, bound, on)
        return _reshape(out, xb.shape, bound == "two-sided")

    @wald_needs_a_maximum
    def cb_at_usage(
        self,
        x: npt.ArrayLike,
        rate: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
        *,
        Z: Any = None,
    ) -> Any:
        """
        Bounds on ``sf``, ``ff`` or ``Hf`` at age ``x`` on the first
        clock of a unit used at ``rate`` (see :meth:`sf_at_usage`). They
        include the uncertainty in ``k``: ``method="wald"`` (the default)
        by the delta method over every parameter, ``method="lr"`` by the
        likelihood ratio and ``method="bootstrap"`` or ``"bca"`` by the
        case bootstrap, as :meth:`cb`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.cb_at_usage(500, rate=0.5).round(3)
        array([0.061, 0.14 ])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_cb(method, on, "cb_at_usage")
        warn_past_tested(alpha_ci, method)
        tb, rb, shape = _broadcast(x, rate)
        if tb.size == 0:
            return np.empty(shape + ((2,) if bound == "two-sided" else ()))
        if method != "wald":
            out = self._other_sf_band(
                method, tb, rb, on, alpha_ci, bound, n_boot, random_state, Z
            )
            return _reshape(out, shape, bound == "two-sided")
        z, at = self._rows(Z, tb.size), self._k_at

        def aged(p: Any) -> Any:
            T = tb * (1.0 + p[at] * rb)
            return T * anp.exp(anp.dot(z, p[at + 1 :])) if z.size else T

        out = self._sf_band(aged, tb.size, alpha_ci, bound, on)
        return _reshape(out, shape, bound == "two-sided")

    @wald_needs_a_maximum
    def quantile_cb_at_usage(
        self,
        p: npt.ArrayLike,
        rate: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        *,
        Z: Any = None,
    ) -> Any:
        """
        Bounds on the B-life along a usage path, :meth:`qf_at_usage`: the
        age on the first clock by which a fraction ``p`` of units used at
        ``rate`` have failed, ``qf(p) / (1 + k rate)``.

        ``method`` is the kind of bound. ``'wald'`` (the default) is
        formed on the log of the life, by the delta method over every
        parameter (``k`` included), so it stays positive. ``'lr'`` is
        the profile-likelihood bound, the extreme of the log life over
        the likelihood-ratio region (Meeker & Escobar 1998, section
        8.3.2). ``'bootstrap'`` and ``'bca'`` are the percentile and BCa
        intervals of the refits' lives (``n_boot`` refits, seeded by
        ``random_state``).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.quantile_cb_at_usage(0.1, rate=0.1).round(0)
        array([273., 356.])
        """
        method = check_bound_method(
            self,
            "quantile_cb_at_usage",
            method,
            ("wald", "lr", "bootstrap", "bca"),
        )
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        pb, rb, shape = _broadcast(p, rate)
        two = bound == "two-sided"
        if pb.size == 0:
            return np.empty(shape + ((2,) if two else ()))
        if method == "lr":
            out = _equivalence_bounds.lr_life_band(
                self, pb, rb, alpha_ci, bound, Z
            )
            return _reshape(out if two else out[:, 0], shape, two)
        if method != "wald":
            out = _equivalence_bounds.boot_life_band(
                self, pb, rb, method, alpha_ci, bound, n_boot, random_state, Z
            )
            return _reshape(out, shape, two)
        cov = self._estimated_covariance()
        phi, at = self._estimated(), self._k_at
        theta, k = phi[:at], phi[at]
        z = self._rows(Z, pb.size)
        dist = self.dist
        with np.errstate(all="ignore"):
            q = np.asarray(self._base.qf(pb), dtype=float)
            life = q / (1.0 + k * rb) / np.exp(z @ phi[at + 1 :])
            # d log q / d theta = -(dF/dtheta) / (f(q) q), at q fixed
            dF = np.asarray(
                jacobian(
                    lambda th: dist.ff(q, *[th[j] for j in range(len(th))])
                )(theta),
                dtype=float,
            ).reshape(pb.size, theta.size)
            f = np.asarray(dist.df(q, *theta), dtype=float)
            g = np.empty((pb.size, phi.size))
            g[:, :at] = -dF / (f * q)[:, None]
            g[:, at] = -rb / (1.0 + k * rb)
            g[:, at + 1 :] = -z
            var = np.einsum("ij,jk,ik->i", g, cov, g)
            se = np.sqrt(np.maximum(var, 0.0))
            side = alpha_ci / 2.0 if two else alpha_ci
            z = norm.ppf(1.0 - side)
            lo = life * np.exp(-z * se)
            hi = life * np.exp(z * se)
        if two:
            out = np.stack([lo, hi], axis=-1)
        else:
            out = lo if bound == "lower" else hi
        return _reshape(out, shape, two)

    @wald_needs_a_maximum
    def mean_cb_at_usage(
        self,
        rate: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        *,
        Z: Any = None,
    ) -> Any:
        """
        Bounds on the mean life along a usage path, :meth:`mean_at_usage`:
        on the first clock, of units used at each ``rate`` (at a rate of 0,
        the mean of the combined age, :meth:`mean`), with the covariates
        ``Z`` for a model fitted with some.

        The kinds of bound are those of :meth:`quantile_cb_at_usage`, over
        every parameter (``k`` included), on the log of the mean for the
        Wald bound. A mean that is infinite at the estimates has no Wald
        bound: ``nan``, with a warning; the others give its lower bound
        where the data allow a finite one. ``Z`` is the covariates of a
        model fitted with some: one row for every rate, or one each.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullEquivalence
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = WeibullEquivalence.fit(hours, rate * hours)
        >>> model.mean_at_usage([0.02, 0.1]).round(0)
        array([1426.,  860.])
        >>> model.mean_cb_at_usage([0.02, 0.1]).round(0)
        array([[1299., 1565.],
               [ 810.,  913.]])
        """
        method = check_bound_method(
            self,
            "mean_cb_at_usage",
            method,
            ("wald", "lr", "bootstrap", "bca"),
        )
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        # (the rates are checked and shaped as with ages)
        _, rb, shape = _broadcast(1.0, rate)
        two = bound == "two-sided"
        if rb.size == 0:
            return np.empty(shape + ((2,) if two else ()))
        out = _equivalence_bounds.mean_life_band(
            self, rb, method, alpha_ci, bound, n_boot, random_state, Z
        )
        return _reshape(out, shape, two)

    # -- drawing ----------
    def random(
        self,
        size: int,
        rate: npt.ArrayLike,
        random_state: Any = None,
        *,
        Z: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Draw ``size`` lives of units used at ``rate`` (one rate for every
        unit, or one per unit), as their ages at failure on the two
        clocks: ``(x1, x2)``, with ``x2 = rate * x1``. ``random_state``
        follows the package's seed rule: ``None`` draws from numpy's
        global stream, anything else from its own.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> hours, starts = model.random(3, rate=0.1, random_state=1)
        >>> bool(((hours + 10 * starts) > 0).all())
        True
        """
        from surpyval.univariate.parametric.parametric import uniform_draws

        r = np.broadcast_to(np.asarray(rate, dtype=float), (int(size),))
        if (r < 0).any() or not np.isfinite(r).all():
            raise ValueError(
                "rate must be finite and 0 or more (second clock per unit "
                "of the first)."
            )
        U = uniform_draws(int(size), random_state)
        T = np.asarray(self.dist.qf(U, *self.dist_params), dtype=float)
        x1 = T / (1.0 + self.k * r) / self._factor(Z, int(size))
        return x1, r * x1

    # -- information criteria ----------
    def _ic_sample_size_from_data(self) -> float:
        if self.data is None:
            raise ValueError("Must have been fit with data")
        return ic_sample_size(self.data["c"], self.data["n"])

    # -- saving ----------
    def to_dict(self) -> dict:
        """
        The model as a plain, JSON-ready ``dict``: the distribution, the
        clocks' names, the parameters, their covariance and the fit's
        log-likelihoods (not the data). ``surpyval.from_dict`` rebuilds
        it.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval
        >>> rng = np.random.default_rng(1)
        >>> rate = rng.choice([0.02, 0.1, 0.5], 300)
        >>> hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
        >>> model = surpyval.WeibullEquivalence.fit(hours, rate * hours)
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool(np.allclose(restored.cb([1000]), model.cb([1000])))
        True
        """
        out: dict[str, Any] = {
            "model": "EquivalenceModel",
            "distribution": self.dist.name,
            "clocks": list(self.clocks),
            "params": np.asarray(self.params, dtype=float).tolist(),
            "parameter_names": self.parameter_names,
            "_neg_ll": None if self._neg_ll is None else float(self._neg_ll),
            "_null_neg_ll": (
                None if self._null_neg_ll is None else float(self._null_neg_ll)
            ),
            "ic_n": self._ic_sample_size_or_none(),
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self._covariance is not None:
            out["covariance"] = np.asarray(self._covariance).tolist()
        if self.feature_names:
            from surpyval.univariate.regression.regression_data import (
                serialise_covariate_meta,
            )

            serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> EquivalenceModel:
        """
        Rebuild a model from :meth:`to_dict`'s dictionary.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> from surpyval.univariate.equivalence import (
        ...     EquivalenceModel)
        >>> model = WeibullEquivalence.from_params([2000, 2, 10])
        >>> EquivalenceModel.from_dict(model.to_dict()).k
        10.0
        """
        import surpyval

        require_model_tag(
            model_dict, "EquivalenceModel", "an equivalent-scale model"
        )
        name = str(model_dict["distribution"])
        if canonical_name(name) not in DISTRIBUTIONS:
            raise ValueError(
                f"Unknown distribution {name!r}; an equivalent-scale model "
                f"takes one of {', '.join(DISTRIBUTIONS)}."
            )
        out = cls()
        out.dist = getattr(surpyval, canonical_name(name))
        out.params = np.asarray(model_dict["params"], dtype=float)
        out.clocks = tuple(model_dict.get("clocks", ("x1", "x2")))
        cov = model_dict.get("covariance")
        out._covariance = None if cov is None else np.asarray(cov, float)
        neg = model_dict.get("_neg_ll")
        out._neg_ll = None if neg is None else float(neg)
        null = model_dict.get("_null_neg_ll")
        out._null_neg_ll = None if null is None else float(null)
        out._ic_n = cls._restored_ic_n(model_dict)
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out.data = None
        if model_dict.get("feature_names"):
            from surpyval.univariate.regression.regression_data import (
                restore_covariate_meta,
            )

            restore_covariate_meta(out, model_dict)
        return out

    # -- reading it ----------
    def reading(self, alpha_ci: float = 0.05) -> str:
        """
        ``k`` in plain words, with its confidence interval at
        ``alpha_ci``.

        Examples
        --------
        >>> from surpyval import WeibullEquivalence
        >>> model = WeibullEquivalence.from_params(
        ...     [2000, 2, 14.2], clocks=("hours", "starts"))
        >>> model.reading()
        "one unit of 'starts' is worth 14.2 units of 'hours'"
        """
        check_alpha_ci(alpha_ci)
        a, b = self.clocks
        text = f"one unit of {b!r} is worth {self.k:.4g} units " f"of {a!r}"
        if self._covariance is None and self.__dict__.get("_data") is None:
            return text
        level = f"{100 * (1 - alpha_ci):.4g}%"
        with ignoring_warnings():
            try:
                method = "wald" if self.k > 0 else "lr"
                if method == "lr" and self.__dict__.get("_data") is None:
                    return text
                lo, hi = self.param_cb("k", alpha_ci, method=method)
            except ValueError:
                return text
        if not (np.isfinite(lo) and np.isfinite(hi) or hi == np.inf):
            return text
        warn_past_tested(alpha_ci, method, instead=ask_for_99_percent)
        return f"{text} ({level} CI {lo:.4g} to {hi:.4g})"

    def __repr__(self) -> str:
        lines = [
            self._repr_title,
            "=" * len(self._repr_title),
            f"Distribution        : {self.dist.name} on {self.clocks[0]} "
            f"+ k {self.clocks[1]}",
            f"Fitted by           : "
            f"{'MLE' if self._neg_ll is not None else 'given parameters'}",
        ]
        if self.maximum in ("unverified", "no finite maximum"):
            lines.append(f"Maximum             : {self.maximum}")
        lines.append(f"k                   : {self.reading()}")
        if self._neg_ll is not None:
            test = self.k_lr_test()
            lines.append(
                f"Test of k = 0       : LR {test['statistic']:.4g}, "
                f"p = {test['p_value']:.3g}"
            )
        lines.append("Parameters          :")
        for name, value in zip(self.parameter_names, self.params):
            lines.append(f"{name:>10}: {value:.6g}")
        return "\n".join(lines)


def Equivalence(dist: Any) -> EquivalenceFitter:
    r"""
    An equivalent-time-scale fitter for a lifetime distribution: the
    combined clock :math:`T = x_1 + k\,x_2` (equivalent hours: hours plus
    :math:`k` hours per start), :math:`k \ge 0` estimated by maximum
    likelihood together with the distribution on :math:`T`.

    ``dist`` is one of ``Weibull``, ``LogNormal``, ``LogLogistic``,
    ``Gamma`` and ``Exponential``; ``WeibullEquivalence`` and the
    others are prebuilt.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Equivalence, LogNormal
    >>> rng = np.random.default_rng(2)
    >>> rate = rng.uniform(0.0, 0.4, 400)
    >>> T = np.exp(rng.normal(7, 0.5, 400))
    >>> hours = T / (1 + 5 * rate)
    >>> model = Equivalence(LogNormal).fit(hours, rate * hours)
    >>> model.parameter_names
    ['mu', 'sigma', 'k']
    """
    return EquivalenceFitter(dist)


def _prebuilt(name: str) -> EquivalenceFitter:
    import surpyval

    return EquivalenceFitter(getattr(surpyval, name))


WeibullEquivalence = _prebuilt("Weibull")
LogNormalEquivalence = _prebuilt("LogNormal")
LogLogisticEquivalence = _prebuilt("LogLogistic")
GammaEquivalence = _prebuilt("Gamma")
ExponentialEquivalence = _prebuilt("Exponential")
