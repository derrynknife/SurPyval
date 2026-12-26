"""
The comparison of two groups' mean cumulative functions (MCFs).

:func:`mcf_diff` takes two fitted
:class:`~surpyval.recurrent.NonParametricCounting` estimates, one per
group of items (two fleets, two designs, treated and untreated patients),
and answers two questions:

- how far apart are the groups' MCFs at each time, with a confidence
  interval (the difference of the MCFs and its Lawless-Nadeau robust
  variance);
- is there evidence, over the whole follow-up, that one group has events
  at a higher rate than the other (the pseudo-score tests of Cook, Lawless
  and Nadeau 1996)?

Two :class:`~surpyval.recurrent.TerminalMCF` estimates, whose histories a
terminal event can end, are compared the same way: the mean number of
events per unit with none after the terminal event, and variances from the
units' influence on Ghosh and Lin's (2000) estimate.

References
----------
Lawless, J. F. and Nadeau, C. (1995), "Some simple robust methods for the
analysis of recurrent events", Technometrics 37, 158-168.
Cook, R. J., Lawless, J. F. and Nadeau, C. (1996), "Robust tests for
treatment comparisons based on recurrent event responses", Biometrics 52,
557-571.
Ghosh, D. and Lin, D. Y. (2000), "Nonparametric analysis of recurrent
events and death", Biometrics 56, 554-562.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass, field, fields
from itertools import combinations
from math import comb
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2, norm
from scipy.stats import t as student

from surpyval import plotting
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.utils.model_data import event_data
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import label_axes, same_unit
from surpyval.utils.validation import BOUNDS, check_option
from surpyval.utils.warnings import caller_stacklevel

from .mcf import without_spread

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from surpyval.utils.event_history_data import EventHistoryData

    from .mcf import NonParametricCounting
    from .terminal_mcf import TerminalMCF, _Histories

#: The ``test_variance`` values of :func:`mcf_diff`.
TEST_VARIANCES = ("robust", "poisson")

#: The weights of the pseudo-score tests, in the order they are reported.
TEST_WEIGHTS = ("constant", "linear")

#: The names of the two groups' models, for the refusals.
_NAMES = ("model_a", "model_b")

#: The ``method`` values of :func:`mcf_diff`'s robust tests.
TEST_METHODS = ("permutation", "t", "chi2")

#: Every arrangement of the group labels is used up to this many; past
#: it, ``n_perm`` random ones.
EXACT_ARRANGEMENTS = 10_000

#: The fewest items per group whose robust variance goes without a warning
#: (the chi-squared test, ``method='chi2'``, and the pointwise bounds). The
#: variance has no small-sample correction: simulated with 1 or 4 events
#: per item (Poisson, and with an exponential frailty; the same end of
#: observation for all, and staggered), the 5% tests reject a true null
#: 15-21% of the time with 3 items per group, 9-14% with 5, 7-9% with 10
#: and 6-8% with 20.
FEW_ITEMS = 10


def _few_or_none(
    n_items: list,
    n_events: list,
    no_spread: list | None = None,
    few: bool = True,
) -> list[str]:
    """What makes the groups' robust variances too small, one line each;
    ``no_spread`` says which groups' share of the variance is 0, and
    ``few=False`` leaves out the number of items (which the jackknife
    variance with Student's t allows for)."""
    said = []
    if few and min(n_items) < FEW_ITEMS:
        said.append(
            "it is told from {} items in group a and {} in group b (under "
            "{} it is too small: with 3 per group a 5% test rejects groups "
            "that are the same about 19% of the time, with 5 about "
            "12%)".format(*n_items, FEW_ITEMS)
        )
    for k, name in enumerate("ab"):
        if n_events[k] == 0:
            said.append(
                f"group {name} has no events in its {n_items[k]} item(s), "
                "so its share of the variance is 0"
            )
        elif no_spread is not None and no_spread[k]:
            said.append(
                f"the {n_items[k]} item(s) of group {name} do not differ in "
                "their events, so its share of the variance is 0"
            )
    return said


@dataclass
class MCFDiffResult:
    """
    The result of :func:`mcf_diff`: the difference between two groups'
    mean cumulative functions (group a minus group b) with its pointwise
    confidence interval, and the tests of whether the groups' event rates
    differ over the follow-up.

    Attributes
    ----------
    x : numpy.ndarray
        The times at which the difference changes: every observed time of
        either group, up to the end of the shorter follow-up.
    difference : numpy.ndarray
        The MCF of group a minus the MCF of group b at each ``x``: how
        many more events per item group a has had by then.
    var : numpy.ndarray
        The variance of ``difference``: the sum of the groups'
        Lawless-Nadeau robust variances (the groups are independent), as
        R's ``reda::mcfDiff`` gives it; ``diff_cb(variance='robust')``
        reads it. NaN at a time by which there were events and the items
        of each group had all had the same number: their spread, which it
        is told from, is 0, and that is not a difference known exactly.
    origin : float
        Where both MCFs are defined from (the later of the two origins);
        the difference is 0 from there to the first ``x``.
    alpha_ci : float
        The significance level of the tests and one minus the confidence
        level of :meth:`diff_cb` (unless it is given another).
    test_variance : str
        The variance of the test statistics: ``"robust"`` (no assumption
        that the items share one Poisson process) or ``"poisson"``.
    tests : dict
        One entry per weight, ``"constant"`` and ``"linear"``, each a dict
        of ``score`` (the weighted sum of the differences of the groups'
        MCF increments), ``score_var`` (its variance: the jackknife one
        for the permutation and t references, the Lawless-Nadeau or
        Poisson one for the chi-squared), ``statistic``
        (``score**2 / score_var``), ``p_value`` and ``reference``
        (``"permutation"``, ``"t"`` or ``"chi-squared"``); with the t
        reference ``df``, its degrees of freedom, and with the permutation
        one ``arrangements``, how many it compared, and ``exact``, whether
        they were all of them. ``statistic`` and ``p_value`` are NaN where
        the items of each group do not differ, so that ``score_var`` is
        0, and the score is not 0.
    statistic : float
        The constant-weight test's statistic, ``score**2 / score_var``.
    p_value : float
        The constant-weight test's p-value.
    tau : float
        The last time both groups have items under observation; the tests
        use the times up to it.
    n_items : list of int
        The items in group a and in group b.
    n_events : list of int
        The (recurrent) events in group a and in group b.
    n_terminal : list of int or None
        The terminal events in group a and in group b, for the comparison
        of two ``TerminalMCF``; ``None`` without a terminal event.
    unit : str or None
        The time unit of the models, when they have one.
    method : str
        The tests' ``method``: ``"permutation"``, ``"t"`` or ``"chi2"``.
    var_jackknife : numpy.ndarray or None
        The sum of the groups' jackknife variances of their MCFs (each
        item of a group left out in turn), which ``diff_cb``'s default
        bounds read; NaN where ``var`` is. ``None`` in a result saved
        before 0.36.
    df : numpy.ndarray or None
        Satterthwaite's degrees of freedom of ``var_jackknife``, each
        group's variance on its own count at that age (its MCF's
        ``df_jackknife``): the default bounds' t.
    lone_from : float or None
        The first age at which one item alone of either group was at risk
        at an event, from which the default bounds are NaN; ``None``
        where both groups had two or more at every event.

    Examples
    --------
    >>> from surpyval.recurrent import NonParametricCounting, mcf_diff
    >>> a = NonParametricCounting.fit(
    ...     [2, 5, 9, 10, 4, 10], i=[1, 1, 1, 1, 2, 2], c=[0, 0, 0, 1, 0, 1]
    ... )
    >>> b = NonParametricCounting.fit(
    ...     [6, 10, 3, 8, 10], i=[1, 1, 2, 2, 2], c=[0, 1, 0, 0, 1]
    ... )
    >>> result = mcf_diff(a, b, method="t")
    >>> result.diff([5, 10])
    array([1. , 0.5])
    >>> round(result.statistic, 4), round(result.p_value, 4)
    (0.2, 0.7117)
    """

    x: npt.NDArray
    difference: npt.NDArray
    var: npt.NDArray
    origin: float
    alpha_ci: float
    test_variance: str
    tests: dict
    statistic: float
    p_value: float
    tau: float
    n_items: list = field(default_factory=list)
    n_events: list = field(default_factory=list)
    unit: str | None = None
    n_terminal: list | None = None
    method: str = "chi2"
    var_jackknife: npt.NDArray | None = None
    df: npt.NDArray | None = None
    lone_from: float | None = None

    @property
    def se(self) -> npt.NDArray:
        """The standard error of ``difference``, ``sqrt(var)``."""
        return np.sqrt(self.var)

    def _lookup(self, x: npt.ArrayLike, values: npt.NDArray) -> npt.NDArray:
        """``values`` as a right-continuous step function of time, 0 from
        the origin to the first time and NaN outside ``[origin, last]``
        (and at a NaN time)."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        idx = np.searchsorted(self.x, x, side="right") - 1
        out = np.asarray(values, dtype=float)[np.clip(idx, 0, None)]
        out = out.astype(float)
        out[idx < 0] = 0.0
        last = float(self.x.max()) if self.x.size else self.origin
        out[(x > last) | (x < self.origin) | np.isnan(x)] = np.nan
        return out

    @keeps_query_shape
    def diff(self, x: npt.ArrayLike) -> npt.NDArray:
        """
        The difference of the MCFs, group a minus group b, at ``x``.

        Parameters
        ----------
        x : array like
            The times at which to evaluate the difference.

        Returns
        -------
        numpy array
            The difference at each ``x``: a step function, 0 before the
            first observed time, and NaN before the origin and past the
            end of the shorter follow-up, where one of the MCFs is not
            estimated.
        """
        return self._lookup(x, self.difference)

    @keeps_query_shape
    def diff_cb(
        self,
        x: npt.ArrayLike,
        bound: str = "two-sided",
        *,
        alpha_ci: float | None = None,
        variance: str | None = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the difference of the MCFs at ``x``:
        the difference plus or minus a quantile times its standard error
        (Wald bounds; a difference can be negative, so there is no log
        scale). By default the standard error is the jackknife one and the
        quantile Student's t on Satterthwaite's degrees of freedom
        (``var_jackknife``, ``df``); ``variance='robust'`` gives the
        Lawless-Nadeau standard error with the normal quantile, the bounds
        of R's ``reda::mcfDiff`` and of SurPyval before 0.36, which are
        too narrow with few items. In a study with no difference (3, 5,
        10 or 30 items a group, groups of one and two times that, every
        item watched to the end or group a to a uniform time in its second
        half, three processes, 2000 data sets each), the default 95% bounds
        held 0 0.906 to 0.994 of the time with 3 to 5 items, 0.909 to
        0.973 with 10 and 0.938 to 0.962 with 30; the robust ones 0.77 to
        0.95. With 3 to 10 items every value below 0.937 (the lowest
        0.906) was at an age where about a tenth of group a's items were
        still watched; with 3 and 5 items the bounds held too often
        elsewhere (to 0.99).

        From the first age at which either group has one item alone at
        risk at an event (``lone_from``) the bounds are NaN, with a
        warning: that item's events tell nothing of how its group's items
        differ, which the standard error is told from, and an interval
        would keep its width while the difference moves. The robust
        bounds keep their numbers there, with a warning that they are too
        narrow.

        The bounds are pointwise: at each time on its own. Scanning them
        over the follow-up for a time where 0 is outside finds one by
        chance, with no difference, in 4% to 37% of data sets of 3 or 5
        items a group and 13% to 54% of 10 or 30, the more times there
        are; the test of
        :func:`mcf_diff` weighs the whole follow-up at once and is the
        answer to whether the groups differ. In the same study it rejected
        while every bound held 0 in at most 2% of data sets.

        Parameters
        ----------
        x : array like
            The times at which to compute the bounds.
        bound : str, optional
            ``"two-sided"`` (the default), ``"upper"`` or ``"lower"``.
        alpha_ci : float, optional
            The total tail probability of the bound(s): a two-sided
            ``1 - alpha_ci`` interval, or a one-sided bound exceeded with
            probability ``alpha_ci``. Defaults to the result's
            ``alpha_ci``. Keyword only.
        variance : ('jackknife', 'robust'), str, optional
            The variance of the bounds (see above): ``'jackknife'``, the
            default where the result holds it, or ``'robust'``. Keyword
            only.

        Returns
        -------
        numpy array
            Two-sided bounds as one row per query, ``[lower, upper]``;
            one-sided bounds as a 1-D array. 0 before the first observed
            time and NaN where :meth:`diff` or ``var`` is. A warning says
            where the variance is missing, or rests on too few items to be
            relied on.

        Examples
        --------
        >>> from surpyval.recurrent import NonParametricCounting, mcf_diff
        >>> a = NonParametricCounting.fit(
        ...     [2, 5, 9, 10, 4, 10], i=[1, 1, 1, 1, 2, 2],
        ...     c=[0, 0, 0, 1, 0, 1],
        ... )
        >>> b = NonParametricCounting.fit(
        ...     [6, 10, 3, 8, 10], i=[1, 1, 2, 2, 2], c=[0, 1, 0, 0, 1]
        ... )
        >>> result = mcf_diff(a, b)
        >>> result.diff_cb([5, 10]).round(4)
        array([[-2.0424,  4.0424],
               [-6.4185,  7.4185]])

        Two items a group give the t few degrees of freedom; the robust
        variance with z (R's ``reda::mcfDiff``) is far narrower, and warns
        that it is too narrow to rely on:

        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     result.diff_cb([5, 10], variance="robust").round(4)
        array([[ 0.02  ,  1.98  ],
               [-1.0495,  2.0495]])
        """
        check_option("bound", bound, BOUNDS)
        if alpha_ci is None:
            alpha_ci = self.alpha_ci
        check_alpha_ci(alpha_ci)
        if variance is not None:
            check_option("variance", variance, ("jackknife", "robust"))
        var_jk, df_jk = self.var_jackknife, self.df
        have = var_jk is not None and df_jk is not None
        if variance == "jackknife" and not have:
            why = (
                "a comparison of two TerminalMCF has none: their variance "
                "is the one of the units' influence functions"
                if self.n_terminal is not None
                else "it was saved before 0.36"
            )
            raise ValueError(
                "variance='jackknife' needs the groups' jackknife variances, "
                f"which this result does not hold ({why}). Leave variance "
                "out, or use variance='robust'."
            )
        centre = self._lookup(x, self.difference)
        level = alpha_ci / 2 if bound == "two-sided" else alpha_ci
        jackknife = variance != "robust" and have
        if var_jk is not None and df_jk is not None and jackknife:
            se = np.sqrt(self._lookup(x, var_jk))
            df = self._lookup(x, df_jk)
            q = student.ppf(1 - level, np.where(np.isfinite(df), df, 1.0))
            # (no variance yet, before any event: the bounds are the
            # difference itself, as with the robust variance)
            width = np.where(se > 0, q * se, np.where(np.isnan(se), np.nan, 0))
        else:
            se = self._lookup(x, self.se)
            width = norm.ppf(1 - level) * se
        self._warn_of_the_bounds(
            int(np.sum(np.isnan(width) & ~np.isnan(centre))), few=not jackknife
        )
        # (the robust numbers stay only where asked for by name: a pair of
        # TerminalMCF falls to them by default, with no jackknife)
        width = self._alone(x, width, keep=variance == "robust")
        if bound == "two-sided":
            return np.column_stack([centre - width, centre + width])
        return centre + width if bound == "upper" else centre - width

    def _alone(
        self, x: npt.ArrayLike, width: npt.NDArray, keep: bool
    ) -> npt.NDArray:
        """The bounds' half widths, NaN, with a warning, from the first
        age at which either group was down to one item at an event
        (``lone_from``): nothing is known there of how its items differ.
        ``keep``: the robust bounds, whose numbers stay, with a warning
        of their own."""
        lone = self.lone_from
        if lone is None:
            return width
        q = np.atleast_1d(np.asarray(x, dtype=float))
        past = q >= lone
        if not past.any():
            return width
        if keep:
            warnings.warn(
                f"From {lone:g} on one group has one item alone still "
                "watched: the robust bounds there are told from that item's "
                "own steps and are too narrow, for nothing is known of how "
                f"its items differ ({int(past.sum())} of the {past.size} "
                "time(s)). Leave variance out for NaN there, or stop before "
                f"{lone:g}.",
                stacklevel=caller_stacklevel(),
            )
            return width
        warnings.warn(
            f"The bounds are nan from {lone:g} on ({int(past.sum())} of "
            f"the {past.size} time(s)): from that event one group has one "
            "item alone still watched, so nothing is known of how its "
            "items differ. Stop before it, or compare there with "
            "mcf_diff's test, which weighs the whole follow-up.",
            stacklevel=caller_stacklevel(),
        )
        return np.where(past, np.nan, width)

    def _warn_of_the_bounds(self, missing: int, few: bool = True) -> None:
        """Warn where the bounds' variance is missing (at that many of the
        times asked) or not to be relied on (``few``: the robust variance
        from few items)."""
        said = _few_or_none(self.n_items, self.n_events, few=few)
        if not said and not missing:
            return
        text = ""
        if missing:
            text += (
                f"The bounds are nan at {missing} time(s): by then the items "
                "of each group had all had the same number of events, so "
                "the robust variance, which is told from how the items "
                "differ, is 0, and the difference is not known exactly. "
            )
        if said:
            text += (
                "The bounds of the difference are too narrow to rely on: "
                "their robust variance is too small, as " + "; ".join(said)
            )
            text += ". "
        warnings.warn(
            text
            + "Use more items per group"
            + (
                "."
                if self.n_terminal is not None
                else ", or, where every item of a group has events at the "
                "same rate, fit a Poisson process (HPP or CrowAMSAA) "
                "to each group that has events and read its cif_cb."
            ),
            stacklevel=caller_stacklevel(),
        )

    def plot(
        self,
        *,
        alpha_ci: float | None = None,
        plot_bounds: bool = True,
        ax: Axes | None = None,
    ) -> Axes:
        """
        Plot the difference of the MCFs as a step function, with its
        pointwise confidence bounds and a line at 0 (no difference). The
        arguments are keyword only.

        Parameters
        ----------
        alpha_ci : float, optional
            The total tail probability of the two-sided bounds. Defaults
            to the result's ``alpha_ci``.
        plot_bounds : bool, optional
            Whether to draw the bounds. Defaults to :code:`True`.
        ax : matplotlib Axes, optional
            The axes to draw on. Defaults to the current axes.

        Returns
        -------
        matplotlib Axes
        """
        if alpha_ci is None:
            alpha_ci = self.alpha_ci
        check_alpha_ci(alpha_ci)
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()
        x = np.hstack([[self.origin], self.x])
        y = np.hstack([[0.0], self.difference])
        themed = plotting.theme_enabled()
        (line,) = ax.step(
            x,
            y,
            where="post",
            label="Difference in MCF",
            color=plotting.next_color(ax),
            linewidth=plotting.LINE_WIDTH if themed else None,
        )
        if plot_bounds:
            cb = self.diff_cb(x, alpha_ci=alpha_ci)
            label = f"{(1 - alpha_ci) * 100:g}% confidence bounds"
            if themed:
                ax.fill_between(
                    x,
                    cb[:, 0],
                    cb[:, 1],
                    step="post",
                    color=line.get_color(),
                    alpha=plotting.BAND_ALPHA,
                    linewidth=0,
                    label=label,
                )
            else:
                ax.step(x, cb, where="post", label=label, color="red")
        ax.axhline(0.0, color="grey", linewidth=0.8, linestyle="--")
        label_axes(ax, self.unit, "Difference in MCF (a - b)")
        plotting.style_axes(ax)
        return ax

    def to_dict(self) -> dict:
        """
        The result as a dict of native Python values, strict JSON: a
        missing or infinite number is written as ``None`` and recorded
        under ``"non_finite"`` (as every SurPyval ``to_dict`` does), so
        that :meth:`from_dict` restores it.

        Examples
        --------
        >>> import json
        >>> from surpyval.recurrent import (
        ...     MCFDiffResult,
        ...     NonParametricCounting,
        ...     mcf_diff,
        ... )
        >>> a = NonParametricCounting.fit([2, 5, 8], i=[1, 1, 1], c=[0, 0, 1])
        >>> b = NonParametricCounting.fit([4, 8], i=[1, 1], c=[0, 1])
        >>> d = mcf_diff(a, b).to_dict()
        >>> isinstance(json.dumps(d, allow_nan=False), str)
        True
        >>> MCFDiffResult.from_dict(d).diff([3, 6]).tolist()
        [1.0, 1.0]
        """
        from surpyval.serialisation import encode_non_finite

        out: dict = {"result": type(self).__name__}
        for f in fields(self):
            out[f.name] = _native(getattr(self, f.name))
        return encode_non_finite(out)

    @classmethod
    def from_dict(cls, result_dict: dict) -> MCFDiffResult:
        """
        The result :meth:`to_dict` wrote.

        See Also
        --------
        to_dict
        """
        from surpyval.serialisation import decode_non_finite

        if result_dict.get("result") != cls.__name__:
            raise ValueError(
                "Must create an MCFDiffResult from a dict its to_dict "
                "wrote (with 'result': 'MCFDiffResult')"
            )
        values = decode_non_finite(dict(result_dict))
        # (a dict written before n_terminal was a field has none)
        values.setdefault("n_terminal", None)
        # (a result saved before the permutation and t references had the
        # chi-squared one)
        values.setdefault("method", "chi2")
        # (and before the jackknife bounds, whose bounds are the robust)
        values.setdefault("var_jackknife", None)
        values.setdefault("df", None)
        values.setdefault("lone_from", None)
        names = {f.name for f in fields(cls)}
        missing = sorted(names - set(values))
        if missing:
            raise ValueError(
                "the dict is missing {}".format(", ".join(missing))
            )
        kwargs = {name: values[name] for name in names}
        for name in ("x", "difference", "var", "var_jackknife", "df"):
            if kwargs[name] is not None:
                kwargs[name] = np.asarray(kwargs[name], dtype=float)
        return cls(**kwargs)

    def __repr__(self) -> str:
        title = "Two-sample MCF comparison (a - b)"
        lines = [
            title,
            "=" * len(title),
            "Items            : {} in a, {} in b".format(*self.n_items),
            "Events           : {} in a, {} in b".format(*self.n_events),
        ]
        if self.n_terminal is not None:
            lines.append(
                "Terminal events  : {} in a, {} in b".format(*self.n_terminal)
            )
        if self.x.size:
            last = float(self.x[-1])
            jackknife = self.var_jackknife is not None
            var = np.asarray(
                self.var_jackknife if jackknife else self.var, dtype=float
            )
            lines.append(
                "Difference       : {:.4g} at t = {:.6g} "
                "(SE {:.4g}{})".format(
                    float(self.difference[-1]),
                    last,
                    float(np.sqrt(var[-1])),
                    ", jackknife" if jackknife else "",
                )
            )
        if self.method == "chi2":
            robust = (
                "robust (Lawless-Nadeau)"
                if self.n_terminal is None
                else "robust (the units' influence)"
            )
            variance = robust if self.test_variance == "robust" else "Poisson"
        else:
            variance = "robust (jackknife over the items)"
        lines.append("Test variance    : " + variance)
        for weight in TEST_WEIGHTS:
            test = self.tests[weight]
            reference = test.get("reference", "chi-squared")
            if reference == "permutation":
                how = "{} {} arrangements".format(
                    "all" if test["exact"] else "",
                    "{:,}".format(test["arrangements"]),
                ).strip()
                text = "statistic {:.4g}, p-value {:.4g} ({})".format(
                    test["statistic"], test["p_value"], "permutation, " + how
                )
            elif reference == "t":
                text = "t squared {:.4g} ({:.3g} DoF), p-value {:.4g}".format(
                    test["statistic"], test["df"], test["p_value"]
                )
                if "smallest" in test:
                    why = "the {:,} {}splits cannot give one below {:.3g}"
                    text += " ({})".format(
                        why.format(
                            test["arrangements"],
                            "" if test["exact"] else "random ",
                            test["smallest"],
                        )
                    )
            else:
                text = "chi-squared {:.4g} (1 DoF), p-value {:.4g}".format(
                    test["statistic"], test["p_value"]
                )
            lines.append(
                "{:<17s}: {}".format(weight.capitalize() + " weight", text)
            )
        return "\n".join(lines)


def _warn_of_the_tests(
    missing: list[str],
    n_items: list,
    n_events: list,
    no_spread: list,
    terminal: bool,
) -> None:
    """Warn where the robust tests have no answer (``missing`` names their
    weights) or their variance is not to be relied on."""
    # (what a missing p-value's own line says is not said twice)
    said = _few_or_none(n_items, n_events, None if missing else no_spread)
    text = ""
    if missing:
        text = (
            "The robust test has no answer with the {} weight (its p-value "
            "is nan): the score is not 0 and its variance is, because the "
            "items of each group do not differ ({} items and {} events in "
            "group a, {} and {} in group b).".format(
                " and the ".join(missing),
                n_items[0],
                n_events[0],
                n_items[1],
                n_events[1],
            )
        )
    if said and len(missing) < len(TEST_WEIGHTS):
        others = [name for name in TEST_WEIGHTS if name not in missing]
        text += (
            "{}The p-value{} of the {} weight{} too small to rely on: "
            "the robust variance is too small, as {}.".format(
                " " if text else "",
                "s" if len(others) > 1 else "",
                " and the ".join(others),
                "s are" if len(others) > 1 else " is",
                "; ".join(said),
            )
        )
    if not text:
        return
    advice = (
        " Use method='permutation' (the default), whose p-values hold "
        "their level with few items"
    )
    if not terminal:
        advice += (
            ", or test_variance='poisson' if every item of a group has "
            "events at the same rate"
        )
    warnings.warn(text + advice + ".", stacklevel=caller_stacklevel())


def _warn_of_the_references(
    missing: list[str], said: str, n_items: list, n_events: list
) -> None:
    """Warn where the permutation or t test has no answer (``missing``
    names its weights), or the permutations cannot reach ``alpha_ci``
    (``said`` says why)."""
    text = ""
    if missing:
        text = (
            "The robust test has no answer with the {} weight (its p-value "
            "is nan): the score is not 0 and its variance is, because the "
            "items of each group do not differ ({} items and {} events in "
            "group a, {} and {} in group b). More items per group are "
            "needed.".format(
                " and the ".join(missing),
                n_items[0],
                n_events[0],
                n_items[1],
                n_events[1],
            )
        )
    if said:
        text += (" " if text else "") + "The test's reference: " + said + "."
    if text:
        warnings.warn(text, stacklevel=caller_stacklevel())


def _native(value: Any) -> Any:
    """``value`` with numpy arrays and scalars made native, through dicts
    and lists."""
    if isinstance(value, np.ndarray):
        return [float(v) for v in value.ravel()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    return value


def _step(
    times: npt.NDArray, values: npt.NDArray, x: npt.NDArray
) -> npt.NDArray:
    """A right-continuous step function through ``(times, values)`` at
    ``x``, 0 before the first time."""
    idx = np.searchsorted(times, x, side="right") - 1
    out = np.asarray(values, dtype=float)[np.clip(idx, 0, None)]
    return np.where(idx < 0, 0.0, out)


def _group_data(model: Any, name: str) -> EventHistoryData:
    """The data ``model`` was fitted to, or a plain refusal."""
    from .mcf import NonParametricCounting

    # NonParametricCounting is the fitter instance; its class is the type
    # of every fitted estimate.
    if not isinstance(model, type(NonParametricCounting)) or not hasattr(
        model, "mcf_hat"
    ):
        raise TypeError(
            "'{}' must be a fitted NonParametricCounting or TerminalMCF "
            "estimate (the result of its fit on one group's data); got "
            "{!r}.".format(name, type(model).__name__)
        )
    data = event_data(model)
    if data is None or model.var is None:
        raise ValueError(
            "'{}' carries no per-item data (it was built by from_xrd, "
            "from_dict or a simulation), so neither the robust variance "
            "of the difference nor the tests can be computed. Fit it with "
            "NonParametricCounting.fit(x, i=i, c=c) on that group's "
            "data.".format(name)
        )
    return data


class _Group:
    """One group's at-risk counts, events and per-item residuals on the
    test grid."""

    def __init__(self, data: EventHistoryData, grid: npt.NDArray) -> None:
        self.data = data
        self.grid = grid
        self.entry, self.exit = data.item_observation_windows()
        # Items split into observation windows are regrouped under their
        # original item, one cluster each, as the MCF's own variance is.
        window_map = getattr(data, "window_map", None) or {}
        keys: dict = {}
        self.cluster = np.array(
            [
                keys.setdefault(
                    window_map[item][0] if item in window_map else item,
                    len(keys),
                )
                for item in data.ids
            ],
            dtype=np.intp,
        )
        self.n_clusters = len(keys)
        # At risk at t: entry < t <= exit.
        entries = np.sort(self.entry)
        exits = np.sort(self.exit)
        self.r = np.searchsorted(entries, grid, side="left") - np.searchsorted(
            exits, grid, side="left"
        )
        is_event = np.asarray(data.c) == 0
        x = np.asarray(data.x, dtype=float)
        col = np.searchsorted(grid, x)
        on_grid = (col < grid.size) & (
            grid[np.minimum(col, max(grid.size - 1, 0))] == x
        )
        self.ev = is_event & on_grid
        self.ev_col = col[self.ev]
        self.ev_n = np.asarray(data.n, dtype=float)[self.ev]
        self.ev_item = data.item_rows()[1][self.ev]
        self.d = np.bincount(self.ev_col, self.ev_n, minlength=grid.size)
        self.n_events = int(np.sum(np.asarray(data.n)[is_event]))
        self.dL = np.where(
            self.r > 0, self.d / np.where(self.r > 0, self.r, 1), 0
        )

    def robust_var(self, w: npt.NDArray) -> float:
        """The robust variance of this group's part of the score
        ``sum_j w_j dL_j``: the sum over items of the square of
        ``sum_j w_j delta_i(t_j) / r(t_j) (n_i(t_j) - dL(t_j))``."""
        inv_r = 1.0 / self.r
        cum = np.r_[0.0, np.cumsum(w * self.dL * inv_r)]
        # The grid times in each item's window (entry, exit].
        lo = np.searchsorted(self.grid, self.entry, side="right")
        hi = np.searchsorted(self.grid, self.exit, side="right")
        expected = cum[hi] - cum[np.minimum(lo, hi)]
        observed = np.bincount(
            self.ev_item,
            self.ev_n * w[self.ev_col] * inv_r[self.ev_col],
            minlength=self.entry.size,
        )
        per_cluster = np.bincount(
            self.cluster, observed - expected, minlength=self.n_clusters
        )
        return float(np.sum(per_cluster**2))


class _Pool:
    """Both groups' items (clusters) on one grid, for any assignment of
    the items to the groups: the score and each group's jackknife
    variance of its part of it, for the permutation and t references.

    The jackknife leaves out one item of a group at a time, the weights
    held: the change in the group's part of the score is the item's
    residual with :math:`1 / (r - 1)` in place of the robust variance's
    :math:`1 / r`, and the variance is :math:`(n - 1) / n` times the sum
    of the squares of those changes about their mean. With every item
    watched over the same time it is :math:`n / (n - 1)` times the robust
    variance."""

    def __init__(self, a: _Group, b: _Group) -> None:
        self.grid = a.grid
        J = self.grid.size
        self.J = J
        groups = (a, b)
        offset = (0, a.n_clusters)
        self.n = a.n_clusters + b.n_clusters
        self.observed = np.r_[
            np.ones(a.n_clusters, bool), np.zeros(b.n_clusters, bool)
        ]
        lo, hi, win, ev_col, ev_n, ev_cl = [], [], [], [], [], []
        for g, k in zip(groups, offset):
            lo.append(np.searchsorted(self.grid, g.entry, side="right"))
            hi.append(np.searchsorted(self.grid, g.exit, side="right"))
            win.append(g.cluster + k)
            ev_col.append(g.ev_col)
            ev_n.append(g.ev_n)
            ev_cl.append(g.cluster[g.ev_item] + k)
        self.lo = np.concatenate(lo)
        self.hi = np.concatenate(hi)
        self.win = np.concatenate(win)
        self.ev_col = np.concatenate(ev_col).astype(np.intp)
        self.ev_n = np.concatenate(ev_n)
        self.ev_cl = np.concatenate(ev_cl)
        self.width = max(J + 1, self.win.size, self.ev_col.size)

    def _at_risk(self, mask: npt.NDArray) -> npt.NDArray:
        steps = np.bincount(self.lo[mask], minlength=self.J + 1) - np.bincount(
            self.hi[mask], minlength=self.J + 1
        )
        return np.cumsum(steps)[: self.J]

    def _jackknife(
        self,
        in_g: npt.NDArray,
        w: npt.NDArray,
        r: npt.NDArray,
        dL: npt.NDArray,
    ) -> float:
        """The jackknife variance of one group's part of the score, the
        group's items marked by ``in_g``."""
        n = int(in_g.sum())
        if n < 2:
            return 0.0
        c = np.where(r > 1, w / np.where(r > 1, r - 1, 1), 0.0)
        cum = np.r_[0.0, np.cumsum(c * dL)]
        win = in_g[self.win]
        expected = np.bincount(
            self.win[win],
            cum[self.hi[win]] - cum[np.minimum(self.lo[win], self.hi[win])],
            minlength=self.n,
        )
        ev = in_g[self.ev_cl]
        observed = np.bincount(
            self.ev_cl[ev],
            self.ev_n[ev] * c[self.ev_col[ev]],
            minlength=self.n,
        )
        change = (observed - expected)[in_g]
        return float((n - 1) / n * np.sum((change - change.mean()) ** 2))

    def tests(self, in_a: npt.NDArray) -> dict | None:
        """For the items ``in_a`` in group a and the rest in b: per weight
        the score, the groups' jackknife variances and their numbers of
        items; ``None`` where the groups have no time in common."""
        in_b = ~in_a
        r_a = self._at_risk(in_a[self.win])
        r_b = self._at_risk(in_b[self.win])
        common = (r_a > 0) & (r_b > 0)
        if not common.any():
            return None
        ev_a = in_a[self.ev_cl]
        d_a = np.bincount(self.ev_col[ev_a], self.ev_n[ev_a], minlength=self.J)
        d_b = np.bincount(
            self.ev_col[~ev_a], self.ev_n[~ev_a], minlength=self.J
        )
        dL_a = np.where(r_a > 0, d_a / np.where(r_a > 0, r_a, 1), 0.0)
        dL_b = np.where(r_b > 0, d_b / np.where(r_b > 0, r_b, 1), 0.0)
        tau = float(self.grid[common].max())
        w = np.where(common, r_a * r_b / np.where(common, r_a + r_b, 1), 0.0)
        weights = {
            "constant": w,
            "linear": w * ((tau - self.grid) / tau if tau != 0 else 0.0),
        }
        n_a, n_b = int(in_a.sum()), int(in_b.sum())
        out = {}
        for name, ww in weights.items():
            score = float(np.sum(ww * (dL_a - dL_b)))
            raw = (
                self._jackknife(in_a, ww, r_a, dL_a),
                self._jackknife(in_b, ww, r_b, dL_b),
            )
            # (a sum of squares of rounding errors is 0)
            totals = [float(np.sum(ww * dL)) for dL in (dL_a, dL_b)]
            floor = 1e-20 * max(totals) ** 2
            parts = tuple(0.0 if v <= floor else v for v in raw)
            out[name] = (score, parts, (n_a, n_b), 1e-10 * max(totals))
        return out

    def _maps(self) -> tuple:
        """Sparse maps (built once): each window's start and end on the
        grid, each event's count at its time, and windows and events to
        their items."""
        if getattr(self, "_sparse", None) is None:
            from scipy.sparse import csr_matrix

            W, E, J, n = self.win.size, self.ev_col.size, self.J, self.n
            rows = np.r_[np.arange(W), np.arange(W)]
            steps = csr_matrix(
                (
                    np.r_[np.ones(W), -np.ones(W)],
                    (rows, np.r_[self.lo, self.hi]),
                ),
                shape=(W, J + 1),
            )
            counts = csr_matrix(
                (self.ev_n, (np.arange(E), self.ev_col)), shape=(E, J)
            )
            win_item = csr_matrix(
                (np.ones(W), (np.arange(W), self.win)), shape=(W, n)
            )
            ev_item = csr_matrix(
                (np.ones(E), (np.arange(E), self.ev_cl)), shape=(E, n)
            )
            self._sparse = (steps, counts, win_item, ev_item)
        return self._sparse

    def studentised(self, labels: npt.NDArray) -> dict:
        """``|U| / sqrt(V_a + V_b)`` per weight for each row of ``labels``
        (arrangements x items, 1 for group a), from the score and the
        jackknife variances :meth:`tests` gives one at a time: infinite
        where the variance is 0 and the score is not, 0 where the score is
        and where the groups have no time in common."""
        steps, counts, win_item, ev_item = self._maps()
        L = np.asarray(labels, dtype=float)
        grid = self.grid
        lw, le = L[:, self.win], L[:, self.ev_cl]
        r_all = np.cumsum(np.asarray(steps.sum(axis=0)).ravel())[: self.J]
        d_all = np.asarray(counts.sum(axis=0)).ravel()
        r_a = np.cumsum(np.asarray((steps.T @ lw.T).T), axis=1)[:, : self.J]
        r_b = r_all - r_a
        d_a = np.asarray((counts.T @ le.T).T)
        d_b = d_all - d_a
        dL_a = np.where(r_a > 0, d_a / np.where(r_a > 0, r_a, 1), 0.0)
        dL_b = np.where(r_b > 0, d_b / np.where(r_b > 0, r_b, 1), 0.0)
        common = (r_a > 0) & (r_b > 0)
        tau = np.where(common, grid, -np.inf).max(axis=1)
        none = ~np.isfinite(tau)
        w = np.where(common, r_a * r_b / np.where(common, r_a + r_b, 1), 0.0)
        safe = np.where((tau != 0) & ~none, tau, 1.0)[:, None]
        linear = np.where(
            (tau != 0)[:, None] & ~none[:, None], w * (safe - grid) / safe, 0.0
        )
        n_a = L.sum(axis=1)
        out = {}
        for name, ww in (("constant", w), ("linear", linear)):
            score = np.sum(ww * (dL_a - dL_b), axis=1)
            parts, totals = [], []
            for M, r, dL, n in (
                (L, r_a, dL_a, n_a),
                (1.0 - L, r_b, dL_b, self.n - n_a),
            ):
                c = np.where(r > 1, ww / np.where(r > 1, r - 1, 1), 0.0)
                cum = np.c_[np.zeros(len(L)), np.cumsum(c * dL, axis=1)]
                lo = np.minimum(self.lo, self.hi)
                expected = (cum[:, self.hi] - cum[:, lo]) * M[:, self.win]
                observed = c[:, self.ev_col] * self.ev_n * M[:, self.ev_cl]
                change = np.asarray((ev_item.T @ observed.T).T) - np.asarray(
                    (win_item.T @ expected.T).T
                )
                k = np.maximum(n, 1)
                mean = np.sum(M * change, axis=1) / k
                var = np.where(
                    n > 1,
                    (n - 1)
                    / k
                    * np.sum(M * (change - mean[:, None]) ** 2, axis=1),
                    0.0,
                )
                parts.append(var)
                totals.append(np.sum(ww * dL, axis=1))
            value = _studentised(score, *parts, *totals)
            out[name] = np.where(none, 0.0, value)
        return out


def _studentised(
    score: npt.NDArray,
    var_a: npt.NDArray,
    var_b: npt.NDArray,
    total_a: npt.NDArray,
    total_b: npt.NDArray,
) -> npt.NDArray:
    """``|U| / sqrt(V_a + V_b)``: infinite where the variance is 0 and the
    score is not, and 0 where the score is, a rounding error beside the
    groups' parts of the score (``total_a``, ``total_b``) being 0."""
    top = np.maximum(total_a, total_b)
    floor = 1e-20 * top**2
    var = np.where(var_a <= floor, 0.0, var_a) + np.where(
        var_b <= floor, 0.0, var_b
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            np.abs(score) <= 1e-10 * top,
            0.0,
            np.where(var > 0, np.abs(score) / np.sqrt(var), np.inf),
        )


class _TerminalPool:
    """Both groups' units on one grid, each with its events, its terminal
    event and its watch, for any assignment of the units to the groups:
    what :class:`_Pool` gives, for the means of ``TerminalMCF``.

    Each arrangement has each group's terminal survival again, and with it
    the weight, the steps and the jackknife variance. The jackknife leaves
    out one unit of a group at a time, the weights held, and estimates the
    group's mean from the others, their terminal survival included; a time
    at which the unit was the group's only one at risk keeps the group's
    rate of events and share of terminal events. It is worked out for all
    the units at once: without unit :math:`i` the survival is the group's
    own up to its entry, is multiplied at each time :math:`v` it was at
    risk by :math:`(1 - dD(v)/(Y(v) - 1)) / (1 - dD(v)/Y(v))`, and keeps
    that ratio to the group's own after its end. Without terminal events
    it is :class:`_Pool`'s."""

    def __init__(self, a: _Histories, b: _Histories, grid: npt.NDArray):
        from scipy.sparse import csr_matrix

        self.grid = grid
        J = grid.size
        self.J = J
        self.n = a.n_units + b.n_units
        self.observed = np.arange(self.n) < a.n_units
        lo, hi, ev_col, ev_unit = [], [], [], []
        for h, k in ((a, 0), (b, a.n_units)):
            own = np.searchsorted(grid, h.grid)
            lo.append(np.searchsorted(grid, h.entry, side="right"))
            hi.append(own[h.hi])
            ev_col.append(own[h.event_at])
            ev_unit.append(h.event_unit + k)
        self.lo, self.hi = np.concatenate(lo), np.concatenate(hi)
        self.ended = np.concatenate([a.delta, b.delta]) == 1
        self.ev_col = np.concatenate(ev_col).astype(np.intp)
        self.ev_unit = np.concatenate(ev_unit).astype(np.intp)
        self.width = max(J + 1, self.n, self.ev_col.size)
        units, E = np.arange(self.n), self.ev_col.size
        # (units x times: the steps of the number at risk, the terminal
        # events and the events; and events to their units)
        self._at_risk = csr_matrix(
            (
                np.r_[np.ones(self.n), -np.ones(self.n)],
                (np.r_[units, units], np.r_[self.lo, self.hi + 1]),
            ),
            shape=(self.n, J + 1),
        )
        self._ends = csr_matrix(
            (self.ended.astype(float), (units, self.hi)), shape=(self.n, J)
        )
        self._events = csr_matrix(
            (np.ones(E), (self.ev_unit, self.ev_col)), shape=(self.n, J)
        )
        self._to_unit = csr_matrix(
            (np.ones(E), (self.ev_unit, np.arange(E))), shape=(self.n, E)
        )

    def _group(self, M: npt.NDArray) -> tuple:
        """One group's estimate for each row of ``M`` (arrangements x
        units, 1 for its units): its size (as :func:`_terminal_side`'s),
        the units at risk, their events and terminal events, and the
        terminal survival just before each time."""
        r = np.cumsum((self._at_risk.T @ M.T).T, axis=1)[:, : self.J]
        ended, d = (self._ends.T @ M.T).T, (self._events.T @ M.T).T
        safe = np.where(r > 0, r, 1.0)
        survival = np.cumprod(np.where(r > 0, 1.0 - ended / safe, 1.0), 1)
        before = np.c_[np.ones(len(M)), survival[:, :-1]]
        alive = before > 0
        size = r / np.where(alive, before, 1.0)
        # Once the terminal event has taken every unit, its size then
        at = np.sum(alive, axis=1) - 1
        size = np.where(alive, size, size[np.arange(len(M)), at][:, None])
        return size, r, d, ended, before

    def _jackknife(
        self, M: npt.NDArray, w: npt.NDArray, group: tuple
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """A group's part of the score, ``sum_j w_j dmu(t_j)``, and its
        jackknife variance, for each row of ``M``."""
        _, r, d, ended, before = group
        lo, hi, rows = self.lo, self.hi, np.arange(len(M))[:, None]
        J, none = self.J, np.zeros((len(M), 1))
        safe = np.where(r > 0, r, 1.0)
        part = np.c_[none, np.cumsum(w * before * d / safe, axis=1)]
        total = part[:, J]
        others = r > 1
        less = np.where(others, r - 1, 1.0)
        # What the survival is multiplied by without one unit at risk that
        # had no terminal event then. Where all the others had it, that
        # unit is the only one so left, and its survival without it is 0.
        alone = others & (r - ended == 1)
        left = np.where(others & (r - ended > 1), r - ended, 1.0)
        change = np.where(
            others & (r - ended > 1), r * (left - 1) / (less * left), 1.0
        )
        ratio = np.c_[none + 1, np.cumprod(change, axis=1)]
        rate = np.where(others, w * before / less, 0.0) * ratio[:, :J]
        kept = np.where(others, 0.0, w * before * d) * ratio[:, :J]
        without = np.c_[none, np.cumsum(rate * d + kept, axis=1)]
        zero = np.minimum.accumulate(
            np.where(alone, np.arange(J), J)[:, ::-1], axis=1
        )[:, ::-1][:, lo]
        stop = np.minimum(hi, zero)
        own = rate[:, self.ev_col] * (self.ev_col <= stop[:, self.ev_unit])
        own = (self._to_unit @ own.T).T
        at_risk = without[rows, stop + 1] - without[:, lo] - own
        after = np.where(
            self.ended,
            ratio[:, hi] * np.where(others, r / less, 1.0)[:, hi],
            np.where(zero == hi, 0.0, ratio[:, hi + 1]),
        )
        after = np.where(zero < hi, 0.0, after)
        start = ratio[:, lo]
        moved = (part[:, hi + 1] - part[:, lo]) - at_risk / start
        moved += (1.0 - after / start) * (total[:, None] - part[:, hi + 1])
        n = np.maximum(M.sum(axis=1), 1)
        mean = np.sum(M * moved, axis=1) / n
        spread = np.sum(M * (moved - mean[:, None]) ** 2, axis=1)
        return total, (n - 1) / n * spread

    def _scores(self, labels: npt.NDArray) -> tuple[npt.NDArray, dict]:
        """Whether the groups have a time in common, for each row of
        ``labels``, and per weight the groups' parts of the score and
        their jackknife variances."""
        L = np.asarray(labels, dtype=float)
        sides = [(M, self._group(M)) for M in (L, 1.0 - L)]
        s_a, s_b = (group[0] for _, group in sides)
        common = (s_a > 0) & (s_b > 0)
        some = common.any(axis=1)
        tau = np.where(common, self.grid, -np.inf).max(axis=1)
        w = np.where(common, s_a * s_b / np.where(common, s_a + s_b, 1), 0.0)
        tau = np.where(some & (tau != 0), tau, np.inf)[:, None]
        scale = np.where(np.isfinite(tau), 1.0 - self.grid / tau, 0.0)
        return some, {
            name: tuple(
                np.array(v)
                for v in zip(*(self._jackknife(M, ww, g) for M, g in sides))
            )
            for name, ww in (("constant", w), ("linear", w * scale))
        }

    def tests(self, in_a: npt.NDArray) -> dict | None:
        """As :meth:`_Pool.tests`."""
        some, scores = self._scores(in_a[None, :])
        if not some[0]:
            return None
        n_a = int(in_a.sum())
        out = {}
        for name, (totals, var) in scores.items():
            top = float(totals.max())
            parts = tuple(
                0.0 if v <= 1e-20 * top**2 else float(v) for v in var[:, 0]
            )
            score = float(totals[0, 0] - totals[1, 0])
            out[name] = (score, parts, (n_a, self.n - n_a), 1e-10 * top)
        return out

    def studentised(self, labels: npt.NDArray) -> dict:
        """As :meth:`_Pool.studentised`."""
        some, scores = self._scores(labels)
        return {
            name: np.where(some, _studentised(t[0] - t[1], *v, *t), 0.0)
            for name, (t, v) in scores.items()
        }


def _satterthwaite(parts: tuple, n: tuple) -> float:
    """Satterthwaite's degrees of freedom of ``V_a + V_b``, each part on
    ``n - 1`` of them."""
    terms = [v**2 / (k - 1) for v, k in zip(parts, n) if v > 0 and k > 1]
    return float(sum(parts) ** 2 / sum(terms)) if terms else np.nan


def _t_test(score: float, parts: tuple, n: tuple, tiny: float) -> dict:
    """The test against t with Satterthwaite's degrees of freedom."""
    var = float(sum(parts))
    out = {"score": score, "score_var": var}
    if abs(score) <= tiny:
        return {**out, "statistic": 0.0, "p_value": 1.0, "df": np.nan}
    if var <= 0:
        return {**out, "statistic": np.nan, "p_value": np.nan, "df": np.nan}
    df = _satterthwaite(parts, n)
    statistic = score**2 / var
    p_value = float(2 * student.sf(np.sqrt(statistic), df))
    return {**out, "statistic": statistic, "p_value": p_value, "df": df}


#: The arrangements scored at once: about this many numbers a matrix.
_CHUNK = 2_000_000


def _arrangements(
    observed: npt.NDArray, n_perm: int, rng: Any, chunk: int
) -> tuple[Any, int, bool]:
    """The assignments of the items to group a to compare the observed
    one with, ``chunk`` rows (arrangements x items) at a time: all of them
    where there are at most :data:`EXACT_ARRANGEMENTS`, else ``n_perm``
    random ones."""
    n, n_a = observed.size, int(observed.sum())
    total = comb(n, n_a)
    if total <= EXACT_ARRANGEMENTS:

        def every() -> Any:
            rows = []
            for chosen in combinations(range(n), n_a):
                row = np.zeros(n)
                row[list(chosen)] = 1.0
                rows.append(row)
                if len(rows) == chunk:
                    yield np.array(rows)
                    rows = []
            if rows:
                yield np.array(rows)

        return every(), total, True
    gen = as_generator(rng)

    def drawn() -> Any:
        left = n_perm
        while left:
            k = min(chunk, left)
            yield np.array(
                [gen.permutation(observed) for _ in range(k)], dtype=float
            )
            left -= k

    return drawn(), n_perm, False


def _robust_tests(
    pool: _Pool | _TerminalPool,
    method: str,
    alpha_ci: float,
    n_perm: int,
    random_state: Any,
    asked: bool = False,
) -> tuple[dict, list[str], str]:
    """The tests of :func:`mcf_diff` by the permutation or the t
    reference: the tests, the weights whose test has no answer, and what
    to say of a permutation reference that cannot reach ``alpha_ci``
    (``asked``: the caller wrote ``method='permutation'``)."""
    observed = pool.tests(pool.observed)
    assert observed is not None  # (the caller found a common time)
    tests = {}
    for name in TEST_WEIGHTS:
        score, parts, n, tiny = observed[name]
        tests[name] = _t_test(score, parts, n, tiny)
        tests[name]["reference"] = "t"
    missing = [n for n in TEST_WEIGHTS if np.isnan(tests[n]["p_value"])]
    if method == "t":
        return tests, missing, ""
    labels, total, exact = _arrangements(
        pool.observed, n_perm, random_state, max(1, _CHUNK // pool.width)
    )
    n_a = int(pool.observed.sum())
    smallest = (
        (2.0 if 2 * n_a == pool.n else 1.0) / total
        if exact
        else 1.0 / (total + 1)
    )
    if smallest > alpha_ci:
        # The t reference answers, and the result says why (it holds its
        # level as the permutation test does). Warned of only where the
        # caller asked for what they do not get: an n_perm too small for
        # alpha_ci, or method='permutation' written out.
        for test in tests.values():
            test.update(arrangements=total, exact=exact, smallest=smallest)
        if not exact:
            said = (
                "{} random arrangements cannot give a p-value below "
                "{:.3g}, above alpha_ci = {:g}: the p-values are those of "
                "the t reference (method='t') instead; give n_perm of at "
                "least {}".format(
                    total, smallest, alpha_ci, int(np.ceil(1 / alpha_ci))
                )
            )
        elif asked:
            said = (
                "the {} splits of the items cannot give a p-value below "
                "{:.3g}, above alpha_ci = {:g}: the p-values are those of "
                "the t reference (method='t') instead, which holds its "
                "level with few items too; leave method out to have this "
                "without a warning".format(total, smallest, alpha_ci)
            )
        else:
            said = ""
        return tests, missing, said
    # (the observed arrangement scored as every other one is)
    seen = pool.studentised(pool.observed[None, :].astype(float))
    hits = dict.fromkeys(TEST_WEIGHTS, 0)
    for rows in labels:
        got = pool.studentised(rows)
        for name in TEST_WEIGHTS:
            if name not in missing:
                hits[name] += int(
                    np.sum(got[name] >= seen[name][0] * (1 - 1e-9))
                )
    for name in TEST_WEIGHTS:
        test = tests[name]
        test.pop("df")
        test["reference"] = "permutation"
        test["arrangements"] = total
        test["exact"] = exact
        if name in missing:
            continue
        test["p_value"] = (
            hits[name] / total if exact else (hits[name] + 1) / (total + 1)
        )
    return tests, missing, ""


class _Side(NamedTuple):
    """What the comparison reads of one group, on the grid of both groups'
    times: the units' weight there (those under observation), the steps
    of its MCF, the function giving the variance of a weighted sum of
    them, and the last time its MCF is known at."""

    size: npt.NDArray
    step: npt.NDArray
    robust_var: Any
    last: float
    n_items: int
    n_events: int


def _plain_side(
    model: Any, data: EventHistoryData, grid: npt.NDArray, keep: npt.NDArray
) -> _Side:
    """A ``NonParametricCounting``'s side, at the times ``keep`` of
    ``grid``."""
    group = _Group(data, grid[keep])
    return _Side(
        group.r,
        group.dL,
        group.robust_var,
        float(model.x.max()),
        group.n_clusters,
        group.n_events,
    )


def _terminal_side(
    model: TerminalMCF, grid: npt.NDArray, keep: npt.NDArray
) -> _Side:
    """A ``TerminalMCF``'s side, at the times ``keep`` of ``grid``.

    Its size at ``t`` is ``Y(t) / S(t-)``: the units at risk, and with
    them those that had the terminal event, each counted with the chance
    that it would still have been under observation (without delayed entry
    it is ``n G(t-)``, ``G`` the Kaplan-Meier of the ends of observation).
    Once the terminal event has taken every unit the mean stays where it
    is, so the group goes on being compared, at its size then."""
    from .terminal_mcf import _estimate, _influence_blocks, _ratio

    h = model._histories
    assert h is not None  # (_terminal_group refused it otherwise)
    s = _estimate(h)
    own = np.searchsorted(h.grid, grid)
    m = h.grid.size
    # At risk at a time of the grid: entry < t <= end.
    r = np.searchsorted(np.sort(h.entry), grid, side="left") - (
        np.searchsorted(np.sort(h.grid[h.hi]), grid, side="left")
    )
    after = s.before * (1.0 - _ratio(s.ended, s.r))
    before = np.r_[s.before, after[-1]][own]
    alive = before > 0
    size = np.where(alive, r / np.where(alive, before, 1.0), 0.0)
    size = size[np.maximum.accumulate(np.where(alive, np.arange(r.size), 0))]
    at = np.minimum(own, m - 1)
    mine = h.grid[at] == grid
    step = np.where(mine, np.diff(s.mcf, prepend=0.0)[at], 0.0)
    on_own = mine & keep

    def robust_var(w: npt.NDArray) -> float:
        weight = np.zeros(m)
        weight[at[on_own]] = w[on_own[keep]]
        return float(
            sum(
                np.sum((np.diff(psi, axis=1, prepend=0.0) @ weight) ** 2)
                for psi in _influence_blocks(h, s)
            )
        )

    return _Side(
        size[keep],
        step[keep],
        robust_var,
        np.inf if after[-1] == 0 else float(h.grid[-1]),
        h.n_units,
        int(h.event_at.size),
    )


def _is_terminal(model_a: Any, model_b: Any) -> bool:
    """Whether the two are ``TerminalMCF`` estimates; one of each kind is
    refused, and so is one without its data."""
    from .terminal_mcf import TerminalMCF

    kinds = [isinstance(m, TerminalMCF) for m in (model_a, model_b)]
    if not any(kinds):
        return False
    if not all(kinds):
        raise TypeError(
            "'model_a' and 'model_b' must be the same kind of estimate, "
            "and one is a TerminalMCF and the other is not: the one counts "
            "no events after a terminal event, the other treats it as the "
            "end of observation, so their difference mixes the two. Fit "
            "both groups with TerminalMCF.fit (terminal=0 on every row for "
            "a group without terminal events)."
        )
    for name, model in zip(_NAMES, (model_a, model_b)):
        if getattr(model, "_histories", None) is None:
            raise ValueError(
                f"'{name}' carries no per-item data (it was built by "
                "from_dict), so the tests cannot be computed. Fit it with "
                "TerminalMCF.fit(x, i=i, c=c, terminal=terminal) on that "
                "group's data."
            )
    return True


def mcf_diff(
    model_a: NonParametricCounting | TerminalMCF,
    model_b: NonParametricCounting | TerminalMCF,
    alpha_ci: float = 0.05,
    test_variance: str = "robust",
    *,
    method: str | None = None,
    n_perm: int = 999,
    random_state: Any = None,
) -> MCFDiffResult:
    r"""
    Compare the mean cumulative functions (MCFs) of two groups of items:
    the difference between them at each time, with a confidence interval,
    and a test of whether one group has events at a higher rate than the
    other over the follow-up.

    The MCF of a group is the average number of events per item by time
    :math:`t`. Fit one :class:`NonParametricCounting` per group (two fleets
    of pumps, two maintenance policies, treated and untreated patients)
    and pass both. The difference :math:`\hat M_a(t) - \hat M_b(t)` says
    how many more events per item group a has had by :math:`t`; its
    variance is the sum of the groups' Lawless-Nadeau robust variances,
    which do not assume the items share one Poisson process. Its pointwise
    interval (:meth:`MCFDiffResult.diff_cb`) is by default the difference
    plus or minus Student's t, on Satterthwaite's degrees of freedom,
    times the jackknife standard error (each group's items left out in
    turn), which holds its level with few items; ``variance='robust'``
    gives R's ``reda::mcfDiff`` interval, the robust standard error with
    :math:`z`, too narrow with few items. From the first age at which
    either group has one item alone at risk at an event, the interval is
    NaN. ``intervention_test`` compares the same systems before and
    after a change; this compares two separate groups.

    The tests (Cook, Lawless and Nadeau 1996, the pseudo-score tests of
    R's ``reda::mcfDiff.test``) add up, over the times where both groups
    have items under observation, the differences between the groups' MCF
    increments, each weighted by how much information that time carries:

    .. math::
        U = \sum_j w(t_j) \big(d\hat M_a(t_j) - d\hat M_b(t_j)\big),
        \qquad
        w(t) = \frac{r_a(t)\, r_b(t)}{r_a(t) + r_b(t)},

    with :math:`r_a, r_b` the items under observation. The constant
    weight treats every time alike; the linear weight,
    :math:`w(t) (\tau - t)/\tau` with :math:`\tau` the last time both
    groups are observed, gives early times more say, which compares the
    average gap between the curves over the follow-up rather than the gap
    at its end.

    :math:`U` is studentised by its robust variance, the sum of the
    groups' jackknife variances of their parts of it (each item of a group
    left out in turn: it does not assume the items share one Poisson
    process), and by default (``method="permutation"``) its p-value is
    the share of the arrangements of the group labels over the items whose
    studentised :math:`|U|` is at least the observed one: every
    arrangement where there are at most 10,000, ``n_perm`` random ones
    otherwise. That holds its level with few items. ``method="t"`` refers
    it to Student's t with Satterthwaite's degrees of freedom,
    :math:`(V_a + V_b)^2 / (V_a^2/(n_a - 1) + V_b^2/(n_b - 1))` (with
    every item watched over the same time and the constant weight, it is
    Welch's t test on the items' numbers of events). That count, each
    group's items less one, as the pointwise bounds had before they took
    the count of the items still watched, can reject too often where few
    items are left over long stretches (the bounds' study,
    ``test_coverage_mcf_few_items``, says where), so the permutation test
    is the default. ``method="chi2"`` is
    the test of Cook, Lawless and Nadeau as published: :math:`U^2 /
    \widehat{Var}(U)` against chi-squared with one degree of freedom,
    with the Lawless-Nadeau robust variance (each item's weighted
    deviations from its group's increments, summed and squared), or, with
    ``test_variance="poisson"``, the Poisson variance,
    :math:`\sum_j w_j^2 (d\hat M_a/r_a + d\hat M_b/r_b)`, which is right
    only when every item follows the same Poisson process.

    **With a terminal event** (scrapping, death), fit one
    :class:`TerminalMCF` per group and pass both. The curves are then the
    mean numbers of events per unit with none after the terminal event,
    :math:`\mu_a` and :math:`\mu_b` (Ghosh and Lin 2000), and the null
    hypothesis of the tests is that they are the same function,

    .. math::
        H_0: \mu_a(t) = \mu_b(t) \quad \text{for all } t \le \tau.

    It says nothing about the terminal event itself, nor about the rate of
    events among the units still alive. Two groups can have the same mean
    where one has more frequent events and earlier deaths, and different
    means where units alive have events at the same rate; compare
    ``terminal_survival`` too (:func:`surpyval.logrank`). The test is
    aimed at one mean lying above the other: means that cross can give a
    small :math:`U`. The weight is the one above, with
    :math:`r(t) = Y(t) / \hat{S}(t-)` in place of the units under
    observation: the :math:`Y` at risk, and with them the units that had
    the terminal event, each counted with the chance that it would still
    have been under observation. The methods are the same. The permutation
    test moves whole units between the groups, each with its events, its
    terminal event and its time under observation, and estimates each
    group's terminal survival and mean again for every arrangement. It
    assumes what makes the arrangements equally likely where the
    hypothesis holds: that the units are exchangeable between the groups,
    so that the terminal event and the follow-up have the same
    distribution in both, and not the mean number of events alone. Where
    the means are the same and those differ, it is not exact, though its
    statistic is divided by a standard error that allows each group its
    own (see the notes for how it did). The jackknife leaves out one unit
    of a group at a time, from its terminal survival too, and the
    variance of ``method="chi2"`` sums the squares of the units' weighted
    influence, that through the terminal survival included. Without
    terminal events the weight and the results are those of the two
    ``NonParametricCounting`` estimates. Once the
    terminal event has taken every unit of a group its mean is known from
    then on, so the comparison goes on to the end of the other group's
    follow-up. For more than two groups, or to allow for covariates, fit
    :data:`GhoshLin` with the groups as covariates (each against one of
    them; there is no single test of them all here).

    Parameters
    ----------
    model_a : NonParametricCounting or TerminalMCF
        Group a's MCF, fitted with ``NonParametricCounting.fit`` or
        ``TerminalMCF.fit`` (it keeps the per-item data the robust
        variance needs).
    model_b : NonParametricCounting or TerminalMCF
        Group b's MCF, fitted the same way.
    alpha_ci : float, optional
        The significance level of the tests and one minus the confidence
        level of the pointwise interval. Defaults to 0.05.
    test_variance : str, optional
        The variance of the test statistics: ``"robust"`` (the default)
        or ``"poisson"`` (whose test is the chi-squared one), which two
        ``TerminalMCF`` refuse.
    method : str, optional
        The tests' reference: ``"permutation"`` (the default with the
        robust variance), ``"t"`` or ``"chi2"`` (the default, and the only
        one, with the Poisson variance). Where the arrangements of the
        labels are too few for a p-value as small as ``alpha_ci`` (two
        groups of 3 have 20, so none is below 0.1), the permutation test
        gives the t reference's p-values instead, which hold their level
        too: each test's ``reference`` is then ``"t"``, its ``smallest``
        the smallest p-value the arrangements could give, and the printout
        says so (a warning too, where ``method="permutation"`` is written
        out). Keyword only.
    n_perm : int, optional
        The random arrangements of the group labels the permutation test
        compares, where there are more than 10,000 in all (999 by
        default; the p-value is then ``(1 + k) / (1 + n_perm)``, ``k``
        of them at least as extreme). Keyword only.
    random_state : int or numpy.random.Generator, optional
        The seed of those random arrangements. Left out, they are drawn
        from numpy's global generator (``docs/Conventions.rst``), so two
        calls on more than 10,000 arrangements need not give the same
        p-value unless ``np.random.seed`` is set before each; an int gives
        the same every time. Keyword only.

    Returns
    -------
    MCFDiffResult
        The difference (``diff``, ``diff_cb``, ``plot``) and the tests
        (``tests``, ``statistic``, ``p_value``).

    Raises
    ------
    TypeError
        If a model is not a fitted ``NonParametricCounting`` or
        ``TerminalMCF``, or one is of each kind.
    ValueError
        If a model has no per-item data (built by ``from_xrd``,
        ``from_dict`` or a simulation), ``test_variance`` is not one of its
        values, or the groups are never under observation at the same
        time.

    Examples
    --------
    Two groups of two systems each, observed to t = 10 (so few that their
    labels can be arranged in only 6 ways, too few for a permutation
    p-value below 0.33: the t reference answers, and says so):

    >>> from surpyval.recurrent import NonParametricCounting, mcf_diff
    >>> a = NonParametricCounting.fit(
    ...     [2, 5, 9, 10, 4, 10], i=[1, 1, 1, 1, 2, 2], c=[0, 0, 0, 1, 0, 1]
    ... )
    >>> b = NonParametricCounting.fit(
    ...     [6, 10, 3, 8, 10], i=[1, 1, 2, 2, 2], c=[0, 1, 0, 0, 1]
    ... )
    >>> result = mcf_diff(a, b)
    >>> result.diff([3, 5, 10])
    array([0. , 1. , 0.5])
    >>> result.tests["linear"]["reference"]
    't'
    >>> round(result.tests["linear"]["p_value"], 4)
    0.5479

    Pumps that are scrapped in the end, of two makes:

    >>> from surpyval.recurrent import TerminalMCF
    >>> a = TerminalMCF.fit(
    ...     [2, 5, 6, 3, 8, 1, 4, 9], i=[1, 1, 1, 2, 2, 3, 3, 3],
    ...     c=[0, 0, 1, 0, 1, 0, 0, 1], terminal={1: 1, 2: 0, 3: 1},
    ... )
    >>> b = TerminalMCF.fit(
    ...     [7, 9, 3, 5, 8], i=[1, 1, 2, 3, 3], c=[0, 1, 1, 0, 1],
    ...     terminal={1: 0, 2: 1, 3: 1},
    ... )
    >>> result = mcf_diff(a, b)
    >>> result.diff([4, 8]).round(3)
    array([1.333, 1.   ])
    >>> round(result.p_value, 3)
    0.101

    Notes
    -----
    The difference is estimated from the later of the two origins to the
    end of the shorter follow-up; beyond it one MCF is not estimated, and
    ``diff`` is NaN there (R's ``reda::mcfDiff`` carries the shorter
    group's MCF at its last value instead). It agrees with
    ``reda::mcfDiff``, and the tests with ``method="chi2"`` with
    ``reda::mcfDiff.test`` (both variances), to rounding on the times both
    estimate.

    The chi-squared test rests on large-sample theory. With few items per
    group it rejects a true null more often than ``alpha_ci``. In a study
    of 48 designs (3, 5, 10 or 30 items a group; groups of the same size
    and of one and two times it; every item watched to the end or group a
    to a uniform time in its second half; Poisson events at about 4 or 1
    an item, or with a gamma frailty of variance 2), 2000 data sets each,
    the 5% chi-squared test rejected 14% to 21% of the time with 3 items a
    group, 9% to 14% with 5, 6% to 9% with 10 and 4.5% to 7% with 30. The
    permutation test rejected 1.5% to 6% in every design, and the t test
    1.5% to 7%. At a rate ratio of 2 (5, 10 and 30 items a group) the
    permutation test had more power than the t test in 18 of the 24
    designs and weights, up to 6 points more with heavy frailty, the same
    in 4, and up to 3.5 points less in 2
    (``surpyval/tests/calibration/test_coverage_mcf_diff.py``). With the
    chi2 reference, below 10 items in either group, or where the items of
    a group do not differ (a group without events is one such), a warning
    says so and what to use instead. Where neither group's items differ
    the robust variance is 0 and the test has no answer: its p-value is
    NaN. ``diff_cb`` does the same for the interval.

    For two ``TerminalMCF`` with 5, 10 or 20 units a group and none, 0.3 or
    0.6 of them with the terminal event by the end, 2000 data sets each,
    the 5% permutation test rejected 2.6% to 5.4% of the time, the t test
    2.7% to 4.6% and the chi-squared test 11% to 13% with 5 units a group,
    7% to 8% with 10 and 5% to 6% with 20. The units were exchangeable
    there. Where they were not, the means being the same all the same (a
    terminal hazard of 0.05 against 0.4, or group a watched to a uniform
    time in its second half), the permutation test rejected 4.2% to 5.5%
    (``surpyval/tests/calibration/test_coverage_terminal_mcf_diff.py``).
    The chi-squared test is at its level with 100 units a group
    (``test_coverage_ghosh_lin.py`` there); with 3 it rejected 18% to 23%.

    References
    ----------
    Lawless, J. F. and Nadeau, C. (1995), "Some simple robust methods for
    the analysis of recurrent events", Technometrics 37, 158-168.

    Cook, R. J., Lawless, J. F. and Nadeau, C. (1996), "Robust tests for
    treatment comparisons based on recurrent event responses", Biometrics
    52, 557-571.

    Ghosh, D. and Lin, D. Y. (2000), "Nonparametric analysis of recurrent
    events and death", Biometrics 56, 554-562.
    """
    check_alpha_ci(alpha_ci)
    check_option("test_variance", test_variance, TEST_VARIANCES)
    asked = method is not None
    terminal = _is_terminal(model_a, model_b)
    models: Any = (model_a, model_b)
    if terminal and test_variance == "poisson":
        raise ValueError(
            "test_variance='poisson' is not defined for two TerminalMCF: "
            "the number of events a unit has before its terminal event "
            "is not a Poisson count, whatever the events do while it "
            "lives. Use test_variance='robust' (the default)."
        )
    if method is None:
        method = "permutation" if test_variance == "robust" else "chi2"
    check_option("method", method, TEST_METHODS)
    if test_variance == "poisson" and method != "chi2":
        raise ValueError(
            f"method={method!r} refers the score to its robust (jackknife) "
            "variance; the Poisson variance's test is chi-squared. Use "
            "test_variance='robust' with it, or method='chi2' (or leave "
            "method out) with test_variance='poisson'."
        )
    if method == "permutation" and (
        isinstance(n_perm, bool) or int(n_perm) != n_perm or n_perm < 1
    ):
        raise ValueError(
            "n_perm, the random arrangements of the group labels where "
            f"there are more than {EXACT_ARRANGEMENTS:,} in all, must be a "
            f"whole number of at least 1 (999 by default); got {n_perm!r}"
        )
    data: list = []
    if terminal:
        origin = max(model.origin for model in models)
        sides = [functools.partial(_terminal_side, m) for m in models]
    else:
        data = [_group_data(m, n) for m, n in zip(models, _NAMES)]
        origin = max(model._origin() for model in models)
        sides = [
            functools.partial(_plain_side, m, d) for m, d in zip(models, data)
        ]

    # The tests: on the times both groups have items at risk.
    grid = np.union1d(model_a.x, model_b.x)
    a, b = (side(grid, np.ones(grid.size, dtype=bool)) for side in sides)
    last = min(a.last, b.last)
    if np.isinf(last):
        # The terminal event took every unit of both groups
        last = float(grid.max())
    both = (a.size > 0) & (b.size > 0)
    if not both.any():
        raise ValueError(
            "The two groups never have items under observation at the "
            "same time, so their MCFs cannot be compared. Check that both "
            "models use the same time scale (and origin)."
        )

    # The difference: on every time of either group, from the later origin
    # to the end of the shorter follow-up.
    x = grid[(grid >= origin) & (grid <= last)]
    difference = _step(model_a.x, model_a.mcf_hat, x) - _step(
        model_b.x, model_b.mcf_hat, x
    )
    # Both variances are there (a model without is refused above).
    var = _step(model_a.x, np.asarray(model_a.var), x) + _step(
        model_b.x, np.asarray(model_b.var), x
    )
    # No spread between the items of either group is no known difference.
    height = np.maximum(
        _step(model_a.x, model_a.mcf_hat, x),
        _step(model_b.x, model_b.mcf_hat, x),
    )
    flat = without_spread(var, height)
    var[flat] = np.nan
    # The jackknife variances, with Satterthwaite's degrees of freedom on
    # each group's own count at each age: diff_cb's default bounds.
    var_jk, df = _jackknife_of_the_difference(model_a, model_b, x, flat)

    n_items, n_events = [a.n_items, b.n_items], [a.n_events, b.n_events]
    result = functools.partial(
        _result,
        models,
        x=x,
        difference=difference,
        var=var,
        origin=float(origin),
        alpha_ci=float(alpha_ci),
        test_variance=test_variance,
        tau=float(grid[both].max()),
        n_items=n_items,
        n_events=n_events,
        method=method,
        var_jackknife=var_jk,
        df=df,
        lone_from=_lone_from(models),
        n_terminal=(
            [int(model._histories.delta.sum()) for model in models]
            if terminal
            else None
        ),
    )
    if method != "chi2":
        pool: _Pool | _TerminalPool = (
            _TerminalPool(models[0]._histories, models[1]._histories, grid)
            if terminal
            else _Pool(*(_Group(d, grid) for d in data))
        )
        tests, missing, said = _robust_tests(
            pool,
            method,
            alpha_ci,
            int(n_perm),
            random_state,
            asked,
        )
        _warn_of_the_references(missing, said, n_items, n_events)
        return result(tests)
    a, b = (side(grid, both) for side in sides)
    grid = grid[both]
    tau = float(grid.max())
    w_constant = a.size * b.size / (a.size + b.size)
    weights = {
        "constant": w_constant,
        # tau = 0 (every common time at 0) leaves nothing to weight.
        "linear": w_constant * ((tau - grid) / tau if tau != 0 else 0.0),
    }
    tests = {}
    missing = []
    no_spread = [False, False]
    for name in TEST_WEIGHTS:
        w = weights[name]
        score = float(np.sum(w * (a.step - b.step)))
        if test_variance == "robust":
            # (a sum of squares of rounding errors is 0)
            totals = [float(np.sum(w * side.step)) for side in (a, b)]
            parts = [
                0.0 if v <= 1e-20 * max(totals) ** 2 else v
                for v in (a.robust_var(w), b.robust_var(w))
            ]
            score_var = sum(parts)
            if name == "constant":
                no_spread = [v == 0.0 for v in parts]
            if score_var == 0.0 and abs(score) > 1e-10 * max(totals):
                missing.append(name)
        else:
            score_var = float(
                np.sum(w**2 * (a.step / a.size + b.step / b.size))
            )
        if name in missing:
            statistic, p_value = np.nan, np.nan
        elif score_var > 0:
            statistic = score**2 / score_var
            p_value = float(chi2.sf(statistic, 1))
        else:
            # No events at a common time, or a score of 0 (whatever its
            # variance is): nothing speaks against the null.
            statistic, p_value = 0.0, 1.0
        tests[name] = {
            "score": score,
            "score_var": score_var,
            "statistic": float(statistic),
            "p_value": p_value,
        }
    for test in tests.values():
        test["reference"] = "chi-squared"
    if test_variance == "robust":
        _warn_of_the_tests(missing, n_items, n_events, no_spread, terminal)
    return result(tests)


def _lone_from(models: Any) -> float | None:
    """The earliest age at which either group was down to one item at an
    event (its MCF's ``lone_from``), or ``None``."""
    found = [
        float(m.lone_from)
        for m in models
        if getattr(m, "lone_from", None) is not None
    ]
    return min(found) if found else None


def _jackknife_of_the_difference(
    model_a: Any, model_b: Any, x: npt.NDArray, flat: npt.NDArray
) -> tuple[npt.NDArray | None, npt.NDArray | None]:
    """The jackknife variance of the difference at ``x`` (NaN where
    ``flat``: the items of each group had all had the same number of
    events) and Satterthwaite's degrees of freedom, each group's variance
    on its own count at that age (``df_jackknife``); ``None`` where a
    model has no jackknife."""
    models = (model_a, model_b)
    if any(
        getattr(m, name, None) is None
        for m in models
        for name in ("var_jackknife", "df_jackknife")
    ):
        return None, None
    parts = [_step(m.x, np.asarray(m.var_jackknife), x) for m in models]
    # each group's count at each age (Satterthwaite's, from the items at
    # risk: its own df_jackknife)
    n = [
        np.where(np.isfinite(k) & (k >= 1), k, 1.0)
        for k in (
            _step(m.x, np.asarray(m.df_jackknife, dtype=float), x)
            for m in models
        )
    ]
    var = parts[0] + parts[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = sum(np.where(v > 0, v**2 / k, 0.0) for v, k in zip(parts, n))
        df = np.where(
            terms > 0, var**2 / np.where(terms > 0, terms, 1), np.nan
        )
    var = np.where(flat, np.nan, var)
    return var, df


def _result(models: Any, tests: dict, **parts: Any) -> MCFDiffResult:
    """The result: the tests, the constant weight's as its own, and the
    models' time unit where they share one."""
    unit_a, unit_b = (getattr(model, "unit", None) for model in models)
    return MCFDiffResult(
        tests=tests,
        statistic=tests["constant"]["statistic"],
        p_value=tests["constant"]["p_value"],
        unit=unit_a if same_unit(unit_a, unit_b) else None,
        **parts,
    )
