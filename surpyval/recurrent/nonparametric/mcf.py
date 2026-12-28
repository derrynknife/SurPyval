from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm
from scipy.stats import t as student

from surpyval import plotting
from surpyval._bootstrap import (
    Resampling,
    bootstrap_draws,
    check_n_boot,
    percentile_interval,
)
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.serialisation import (
    ARRAY,
    FLOAT,
    INT,
    Codec,
    Field,
    SerialisableMixin,
)
from surpyval.univariate.nonparametric._support import (
    SUPPORT,
    check_support,
    on_support,
)
from surpyval.utils.bounds import labels_two_sided
from surpyval.utils.dataframe import RecurrentDataFrameMixin
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.event_history_data import (
    EventHistoryData,
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.model_data import RecurrentData, event_data
from surpyval.utils.no_bayes import STEP_FUNCTION, refuses_fit_bayes
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    notes_text,
)
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    reject_unsupported_nonparametric,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import label_axes, takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    NO_LIKELIHOOD,
    check_bound_method,
    check_option,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

if TYPE_CHECKING:
    from matplotlib.axes import Axes


# The ``interp`` values of the MCF and its bounds.
_MCF_INTERP = ("step", "linear")

# How ``set_support`` names the range an MCF's bounds must contain.
_MCF_RANGE = (
    "the origin of the MCF, where observation begins",
    "the last observed time",
)


def _item_resampling(
    data: EventHistoryData,
    curve: Callable[[EventHistoryData], NonParametricCounting],
) -> Resampling:
    """The case bootstrap of recurrent-event data (Efron and Tibshirani
    1993, ch. 13; Davison and Hinkley 1997, section 3.5): the items drawn
    with replacement, each with all its rows (every observation window of
    a gapped item), and ``curve`` given the resampled data. An item drawn
    twice is two items, with ids of their own."""
    window_map = getattr(data, "window_map", None) or {}
    real = np.array(
        [window_map[i][0] if i in window_map else i for i in data.i.tolist()],
        dtype=object,
    )
    _, codes = np.unique(real.astype(str), return_inverse=True)
    codes = codes.reshape(-1)
    rows_of = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]

    def resampled(drawn: npt.NDArray) -> EventHistoryData:
        rows, ids, new_map = [], [], {}
        for copy, k in enumerate(drawn.tolist()):
            picked = rows_of[k]
            rows.append(picked)
            for row in picked.tolist():
                item = data.i[row]
                new = f"{copy}:{item}"
                ids.append(new)
                if item in window_map:
                    new_map[new] = (copy, window_map[item][1])
        index = np.concatenate(rows)
        out = EventHistoryData(
            data.x[index],
            np.array(ids, dtype=object),
            data.c[index],
            data.n[index],
            None if data.e is None else data.e[index],
            tl=data.tl[index],
            tr=data.tr[index],
        )
        if window_map:
            out.window_map = new_map
        return out

    return Resampling(
        np.ones(codes.size),
        lambda resample: curve(resampled(resample.drawn)),
        units=codes,
    )


def _bootstrap_mcf_bounds(
    resampling: Resampling,
    x: npt.ArrayLike,
    bound: str,
    interp: str,
    alpha_ci: float,
    n_boot: int,
    random_state: Any,
) -> npt.NDArray:
    """The percentile bootstrap bounds of an MCF at ``x``: the items
    resampled and the curve refitted to each resample by ``resampling``
    (:func:`_item_resampling`), and the percentile interval of the refits'
    MCF at each ``x``, each level the ``(n_boot + 1) p``-th smallest
    (Davison and Hinkley 1997, section 5.2.2). A refit says nothing past
    its own last time (its MCF is NaN there): it is left out at those times
    only, as the Cox NPMLE curves' refits are (``nan_skip``)."""
    q = np.atleast_1d(np.asarray(x, dtype=float))
    if q.size == 0:
        return np.empty((0, 2) if bound == "two-sided" else (0,))
    fits = bootstrap_draws(
        resampling,
        lambda fit: fit._mcf(q, interp),
        n_boot,
        as_generator(random_state),
        # (where the items tell nothing of their spread the caller gives nan,
        # and says so: a single item's MCF is 0 until its first event)
        point=True,
    )
    fits.warn(likelihood=False, advice="treat the bounds as rough")
    draws = fits.values.reshape(-1, q.size)
    return np.asarray(
        percentile_interval(draws, alpha_ci, bound, nan_skip=True)
    )


#: How the warning of bounds that are not known starts (``plot`` leaves
#: them out without it).
_FLAT = "The bounds of the MCF are nan"


def without_spread(var: npt.NDArray, mcf: npt.NDArray) -> npt.NDArray:
    """Where a robust variance is 0 though there have been events (an MCF,
    or the higher of two, above 0): every item had the same number by then.
    It is told from how the items differ, so 0 there says that they tell
    nothing of it, and not that the MCF is known exactly. The least that
    ``n`` items can differ by, one event in ``K`` each, gives ``1 / (n K)**2``
    of the MCF squared; the rounding errors of the sum are under 1e-14."""
    return (mcf > 0) & (var <= 1e-14 * mcf**2)


def _variance(value: Any) -> Any:
    """A stored MCF variance; an older file's single NaN (and null) is
    no variance."""
    var = np.array(value, dtype=float)
    return None if var.ndim == 0 and np.isnan(var) else var


@singleton_fitter
@refuses_fit_bayes(
    "MCF",
    STEP_FUNCTION,
    "Use the fit_bayes of an intensity model: CrowAMSAA.fit_bayes, say.",
)
@names_its_missing_bounds
class NonParametricCounting(
    FitterRepr, RecurrentDataFrameMixin, SerialisableMixin
):
    """
    The non-parametric (Nelson-Aalen) estimate of the mean cumulative
    function (MCF), the expected number of events per item by time
    :math:`t`:

    .. math::
        \\hat{M}(t) = \\sum_{t_j \\le t} \\frac{d_j}{r_j},

    with :math:`d_j` the events at :math:`t_j` and :math:`r_j` the number of
    items under observation then. Its variance is the Lawless-Nadeau robust
    estimate, which does not assume the items share one Poisson process.

    The end of an item's record is read as the end of its observation,
    independent of its events. Where a terminal event (scrapping, death)
    ends some histories, ``TerminalMCF`` estimates the mean number of
    events items actually have.

    ``NonParametricCounting`` is an instance of this class; its ``fit``
    returns a new, fitted instance, which carries ``mcf``, ``mcf_cb`` and
    ``plot``.
    """

    # What the fit made of the data it was given (from a SurpyvalData:
    # how the terminal flags a were read), shown by the repr; empty
    # for a fit from arrays.
    notes: tuple = ()

    #: The ``repr`` of the fitter (#614)
    fitter_kind = "non-parametric recurrence fitter"
    #: ``tr`` is an argument of the fits only to be refused where finite
    _refuses_right_truncation = True

    def __repr__(self) -> str:
        # A fitted estimate is an instance of this class too: it is not
        # the fitter.
        if hasattr(self, "mcf_hat"):
            return self._fitted_repr()
        return super().__repr__()

    def _fitted_repr(self) -> str:
        """The printout of a fitted estimate, as its siblings' (#666): what
        it is, the data it was fitted to, and the MCF at the last event
        time. It was the default ``<... object at 0x...>``."""
        title = "Non-Parametric Recurrence SurPyval Model"
        lines = [
            title,
            "=" * len(title),
            "Model            : Mean cumulative function (Nelson-Aalen)",
        ]
        data = event_data(self)
        if data is not None:
            c = np.asarray(data.c)
            n = np.asarray(data.n)
            events = int(np.sum(n[c == 0]))
            times = int(np.unique(np.asarray(data.x)[c == 0]).size)
            items = len(data.ids)
            lines.append(
                "Data             : {} item{}: {} event{} at {} unique "
                "time{}".format(
                    items,
                    "" if items == 1 else "s",
                    events,
                    "" if events == 1 else "s",
                    times,
                    "" if times == 1 else "s",
                )
            )
        if np.size(self.mcf_hat):
            lines.append(
                "MCF at last time : {:.6g} at t = {:.6g}".format(
                    float(self.mcf_hat[-1]), float(self.x[-1])
                )
            )
        return "\n".join(lines) + notes_text(self)

    # Set on the instance the fit returns, not in __init__ -- the
    # singleton fitter is called on a bare class and hands back a
    # populated one. Annotated (not assigned) so the attributes have
    # declared types without becoming class-level defaults shared by
    # every instance.
    x: npt.NDArray
    r: npt.NDArray
    d: npt.NDArray
    mcf_hat: npt.NDArray
    #: ``None`` on simulated models, which carry no variance.
    var: npt.NDArray | None
    #: The jackknife variance of the MCF (the items left out one at a time;
    #: :func:`_lawless_nadeau_var`), that ``mcf_cb``'s default interval
    #: reads with Student's t on ``df_jackknife``; ``None`` where the model
    #: carries no per-item data (``from_xrd``, a simulation).
    var_jackknife: npt.NDArray | None = None
    #: The degrees of freedom of ``var_jackknife``'s t quantile at each
    #: of the model's times: Bell and McCaffrey's count, a number of the
    #: risk sets alone (:func:`_risk_set_count`): ``n_items - 1`` where
    #: every item is watched throughout, fewer where few are left; 1
    #: where there is none (before the first event, and from
    #: ``lone_from`` on, where the bounds do not read it).
    df_jackknife: npt.NDArray | None = None
    #: The items (clusters) the MCF is told from, with ``var_jackknife``.
    n_items: int | None = None
    #: The first event time at which one item alone was at risk, from
    #: which the spread of the items' counts, and so every bound, is not
    #: known; ``None`` where two or more were at every event.
    lone_from: float | None = None
    #: The fitted histories as a SurpyvalData with units i
    #: (``_event_data`` keeps what the fits work on).
    data = RecurrentData()
    #: Where observation begins: the MCF is 0 from here to the first event
    #: and undefined (NaN) before it. That is time 0 unless an item enters
    #: earlier (a negative ``tl``), which makes negative times observed.
    origin: float = 0.0
    #: The ``(lower, upper)`` interval the MCF is defined on, set by
    #: :meth:`set_support`; ``None`` (the default) when it has not been set.
    support: tuple[float, float] | None = None
    #: Where ``mcf_cb(method='bootstrap')`` resamples, when it is not this
    #: model's own data: ``(data, curve)``, the data and the refit of a
    #: resample. A cause of a ``CauseSpecificMCF`` resamples the items of
    #: the whole data and refits its own cause's curve. Or the
    #: ``Resampling`` itself (``TerminalMCF``, whose units carry a terminal
    #: flag that the data has no place for).
    _bootstrap_source: tuple | Resampling | None = None

    # -- serialisation -----------------------------------------------------

    _model_tag = "NonParametricCounting"
    _model_kind = "an MCF estimate"
    _dict_notes = """
        The step arrays that ``mcf``/``mcf_cb`` read: the event times
        ``x``, the estimate ``mcf_hat`` and its variance ``var`` (the
        Lawless-Nadeau robust variance for a fitted MCF). The raw
        ``data`` is not stored (it is only needed to re-fit or to plot
        raw counts).
    """
    _fields = (
        Field("x", ARRAY),
        Field("mcf_hat", ARRAY),
        # A simulated MCF has no variance; None (JSON null) keeps it that
        # way on reload.
        Field("var", Codec(ARRAY.dump, _variance)),
        # (since 0.36: a dict saved before reads with the robust variance)
        Field("var_jackknife", Codec(ARRAY.dump, _variance), optional=True),
        Field("df_jackknife", Codec(ARRAY.dump, _variance), optional=True),
        Field("n_items", INT, optional=True),
        Field("lone_from", FLOAT, optional=True),
        Field("origin", FLOAT, default=0.0),
        SUPPORT,
    )

    def set_support(self, lower: float, upper: float) -> NonParametricCounting:
        """
        Give the MCF an explicit support, ``[lower, upper]``.

        Without one, the MCF is 0 from the origin (where observation
        begins: time 0, or the earliest entry) to the first event, and NaN
        before the origin and after the last observed time, since nothing
        is known there. With a support set, :meth:`mcf` and :meth:`mcf_cb`
        (for every ``interp``) are

        - 0 in ``[lower, origin)``;
        - the value at the last observed time, carried, in
          ``(last, upper]``;
        - NaN outside ``[lower, upper]``.

        Carrying the last value says that no events happen after the last
        observed time, which is the analyst's claim to make, not the
        data's. The variable need not be time: ``lower`` may be negative,
        and either bound infinite. The bounds are kept by ``to_dict``.

        Parameters
        ----------
        lower : float
            The lower end of the support; at most the origin.
        upper : float
            The upper end; at least the last observed time, and above
            ``lower``.

        Returns
        -------
        NonParametricCounting
            The model itself, so the call can be chained.

        Raises
        ------
        ValueError
            If a bound is NaN or not a number, ``lower`` is not below
            ``upper``, or the bounds do not contain ``[origin, last]``.

        Examples
        --------
        >>> from surpyval.recurrent import NonParametricCounting
        >>> x = [3, 9, 20, 35, 56, 60, 11, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 1]
        >>> model = NonParametricCounting.fit(x, i=i, c=c)
        >>> model.mcf([-5, 30, 80])
        array([nan, 2. , nan])
        >>> model.set_support(-10, 100).mcf([-20, -5, 30, 80, 120])
        array([nan, 0. , 2. , 3.5, nan])
        """
        self.support = check_support(
            lower,
            upper,
            self._origin(),
            float(self.x.max()),
            _MCF_RANGE,
        )
        return self

    def _within_support(
        self,
        x: npt.ArrayLike,
        f: Callable[[npt.ArrayLike], npt.NDArray],
    ) -> npt.NDArray:
        """``f(x)``, restricted to the support when one is set (see
        :meth:`set_support`); the MCF and its bounds start at 0."""
        if self.support is None:
            return f(x)
        return on_support(
            self.support, self._origin(), float(self.x.max()), x, f, 0.0
        )

    @keeps_query_shape
    def mcf(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        """
        The estimated mean cumulative function at ``x``.

        Parameters
        ----------
        x : array like
            The times at which to evaluate the MCF.
        interp : str, optional
            ``"step"`` (the default) for the right-continuous step estimate,
            or ``"linear"`` to interpolate linearly between event times
            (from 0 at time 0).

        Returns
        -------
        numpy array
            The MCF at each ``x``: 0 before the first event time (for
            ``"linear"``, rising from 0 at the origin to the first event),
            and NaN beyond the last observed time and before the origin.
            The origin is time 0, or the earliest entry when an item enters
            before it (a negative ``tl``). With a support set (see
            :meth:`set_support`) it is 0 from ``lower`` to the origin, the
            value at the last observed time from there to ``upper``, and
            NaN outside them.
        """
        check_option("interp", interp, _MCF_INTERP)
        return self._within_support(x, lambda q: self._mcf(q, interp))

    def _mcf(self, x: npt.ArrayLike, interp: str) -> npt.NDArray:
        # ``mcf`` without the bounds (see ``set_support``).
        x = np.atleast_1d(np.asarray(x, dtype=float))
        grid, values = self._curve_from_origin(self.mcf_hat)
        # Let's not assume we can predict above the highest measurement
        if interp == "step":
            idx = np.searchsorted(self.x, x, side="right") - 1
            mcf = self.mcf_hat[np.clip(idx, 0, None)].astype(float)
            mcf[idx < 0] = 0
        elif interp == "linear":
            mcf = np.interp(x, grid, values)
        else:
            check_option("interp", interp, _MCF_INTERP)
        # ... nor at a missing time: NaN in, NaN out (the step lookup put
        # a NaN past every time, at the last value, #382).
        mcf[(x > self.x.max()) | (x < self._origin()) | np.isnan(x)] = np.nan
        return mcf

    def _origin(self) -> float:
        """Where observation begins; never after the first time on the
        grid (a from_xrd triple may start below 0)."""
        return float(min(getattr(self, "origin", 0.0), self.x.min()))

    def _curve_from_origin(
        self, values: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The grid and ``values`` with the MCF's starting point, 0 at the
        origin, prepended (unless the first time is the origin itself), for
        linear interpolation. ``values`` may be ``(k, len(x))``."""
        origin = self._origin()
        values = np.asarray(values, dtype=float)
        if self.x.min() > origin:
            zero = np.zeros(values.shape[:-1] + (1,))
            return (
                np.hstack([[origin], self.x]),
                np.concatenate([zero, values], axis=-1),
            )
        return np.asarray(self.x, dtype=float), values

    @labels_two_sided
    @keeps_query_shape
    def mcf_cb(
        self,
        x: npt.ArrayLike,
        bound: str = "two-sided",
        interp: str = "step",
        *,
        alpha_ci: float = 0.05,
        bound_type: str = "log",
        dist: str | None = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        variance: str | None = None,
    ) -> npt.NDArray:
        """
        Confidence bounds for the MCF at the query times ``x``.

        Two-sided bounds return one row per query with columns ordered
        ``[lower, upper]`` (matching the parametric ``cif_cb``), as a
        :class:`~surpyval.utils.bounds.ConfidenceBounds`: the same array,
        which also names its columns (``.lower``, ``.upper``) and prints
        them labelled; one-sided bounds return a plain array of the
        query's shape. Queries before the first event return 0
        (for ``interp="linear"``, bounds rising from 0 at the origin, as
        the MCF does); queries after the last observed time or before the
        origin return NaN, mirroring :meth:`mcf`. With a support set (see
        :meth:`set_support`) they are 0 from ``lower`` to the origin, the
        bounds at the last observed time from there to ``upper``, and NaN
        outside them.

        Parameters
        ----------
        x : array like
            The times at which to compute the bounds.
        bound : str, optional
            ``"two-sided"`` (the default), ``"upper"`` or ``"lower"``.
        interp : str, optional
            ``"step"`` (the default) or ``"linear"``, as for :meth:`mcf`.
        alpha_ci : float, optional
            The total tail probability of the bound(s): a two-sided
            ``1 - alpha_ci`` interval, or a one-sided bound exceeded with
            probability ``alpha_ci``. Defaults to 0.05. Keyword only, as
            are the arguments after it.
        bound_type : str, optional
            ``"log"`` (the default) for bounds on the log scale,
            :math:`\\hat{M} e^{\\pm z \\sqrt{V} / \\hat{M}}`, which stay
            positive; or ``"plain"`` for Wald bounds
            :math:`\\hat{M} \\pm z \\sqrt{V}`. (``"exp"`` and ``"normal"``,
            the old names of these, were removed in v0.31.)
        dist : str, optional
            ``"z"`` asks for the normal quantile whatever the variance;
            left out, the jackknife variance takes Student's t on its
            count (``df_jackknife``), and the robust one the normal
            quantile.
        method : ('wald', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            interval on the scale ``bound_type`` gives (``method`` is the
            kind of bound, ``bound_type`` the scale of this one): by
            default with the jackknife variance and Student's t on its
            count (see ``variance``).
            ``'bootstrap'`` is the case bootstrap's percentile interval
            (Efron and Tibshirani 1993, ch. 13; Davison and Hinkley 1997,
            sections 3.5 and 5.2): the items are drawn with replacement
            ``n_boot`` times, each with all its rows (and windows), the
            MCF refitted to each resample, and the bounds at each ``x``
            are the ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of
            the refits' MCF there, each the ``(n_boot + 1) p``-th
            smallest. Like the robust variance, it does not assume the
            items share one Poisson process (Nelson 2003, section 8.4;
            Cook and Lawless 2007, section 3.7). A refit's MCF is not
            defined past its own last time; it is left out there.
            ``bound_type`` and ``dist`` do not apply to it. A model without
            its data (``from_xrd``, ``from_dict``) refuses it, naming
            ``'wald'``. ``'lr'`` (the estimate is non-parametric, with no
            likelihood to profile) is refused, with a ``ValueError`` that
            says what to use instead.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000).
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``.
        variance : ('jackknife', 'robust'), str, optional
            The variance of the Wald bounds. ``'jackknife'`` (the default
            for a fitted MCF): each item left out in turn, the MCF's
            change summed and squared, :math:`(n - 1)/n` times their sum,
            :math:`n` the items; it does not assume the items share one
            Poisson process. Its t quantile is on Bell and McCaffrey's
            count at each age (``df_jackknife``), a number of the risk sets
            alone: :math:`n - 1` where every item is watched throughout,
            fewer where the age is reached by a few, down to about 1 over a
            long stretch watched by two (see the Notes). ``'robust'``:
            the Lawless-Nadeau robust variance with the normal quantile,
            the interval of R's ``reda::mcf`` and of SurPyval before 0.36,
            which is too narrow with few items (see the Notes). A model
            with no per-item data (``from_xrd``, a simulation) has its own
            variance, the per-step one, with the normal quantile, whatever
            this is left as; it refuses ``'jackknife'``. Keyword only.

        Returns
        -------
        ConfidenceBounds or numpy array
            The bound(s) at each ``x``: two-sided, ``[lower, upper]`` on
            the last axis, labelled; one-sided, the bound itself. NaN,
            with a warning, at a time by which every item had had the same
            number of events, more than none (as a single item always
            has): the variance, told from how the items differ, is 0
            there, and the MCF is not known exactly.

        Raises
        ------
        ValueError
            If the model carries no variance (an MCF built from simulated
            data), or ``bound``, ``interp``, ``bound_type`` or ``dist`` is
            not one of its values; with ``method='bootstrap'``, if the model
            does not carry its data or ``n_boot`` is not an integer of at
            least 2; ``variance='jackknife'`` on a model with no per-item
            data, and ``variance`` with ``method='bootstrap'``.

        Notes
        -----
        The variance of the MCF is told from how its items differ, so it
        takes a number of them, and the t quantile of the default interval
        takes the number still watched: Bell and McCaffrey's count at
        each age, a number of the risk sets alone (``df_jackknife``), the
        items less one where every item is watched, fewer where the age is
        reached by a few. In a study of 62 designs, 2000 data sets each
        (``surpyval/tests/calibration/test_coverage_mcf_few_items.py``):
        36 of 3, 5, 10 or 30 items, every item watched to the end, to a
        uniform time in its second half or in the whole of it, with
        Poisson events at about 4 or 1 an item or a gamma frailty of
        variance 2; 18 of 5, 10 or 30 items, 2, 3 or 5 of them watched on
        over a long stretch; and 8 of 10 or 30 items with staggered ends,
        uniform over the second half of the watch or exponential, and
        gamma frailties of variance 0.5 or 2. The default 95% interval
        held 0.98 to 1.00 with 3 items, 0.93 to 1.00 with 5, 0.92 to 0.99
        with 10 and 0.92 to 0.97 with 30 in the first 36; 0.94 to 0.98
        over a long stretch watched by 3 or 5; 0.91 to 0.97 with staggered
        ends. With the robust variance and z (``variance='robust'``):
        0.58 to 0.95, 0.65 to 0.92, 0.75 to 0.94 and 0.88 to 0.95; 0.74
        to 0.92; 0.69 to 0.94. What remains:

        - two items left: the count is about 1 and the interval holds
          (0.90 to 1.00 over a long stretch watched by two) but says
          little: its upper bound was over 5 times the MCF in 7% to 82%
          of data sets. Just after the others leave it can be short: 0.90
          at age 12 with 30 items, 28 of them gone at 10, where in about a
          fifth of data sets neither of the two left has had an event
          since, so the estimate has not moved, which no count of degrees
          of freedom cures;
        - heavy frailty: 10 items hold 0.92 to 0.93 and 30 items 0.92 to
          0.94, at every age, and 0.91 to 0.93 with staggered ends;
        - 3 and 5 items: 3 cover too often (to 1.00); and in up to 44% of
          data sets with 3 items and 25% with 5 there is no interval at
          the age asked, where items have about one event each, early in
          the watch: ``[0, 0]`` before the first event, NaN with a warning
          where every item had had the same number; besides the data sets
          where every item has left before that age (up to 74% and 60% at
          the latest ages).

        From the first event at which one item alone is still watched
        (``lone_from``) every bound is NaN, the bootstrap's too, with one
        warning saying from which age: that item's events tell nothing of
        how the items' counts differ, which the bounds are told from, and
        an interval would keep its width there while the MCF rises on that
        one item's steps. ``variance='robust'``, asked by name, keeps R's
        ``reda`` numbers there, with a warning that they are too narrow.
        Plots draw no bounds past it.

        The bounds are pointwise, one time at a time: there is no band
        over all ages.
        """
        # Up front, as unknown values: 'both' used to fail as an
        # UnboundLocalError ('stat'), and an unknown interp returned the
        # unselected bounds (#416).
        source = self._bootstrap_source
        if source is None:
            data = event_data(self)
            if data is not None:
                source = (data, NonParametricCounting._point_estimate)
        bootstrap = (
            None
            if source is not None
            else (
                "the bootstrap refits the data the model was fitted to, "
                "which this model does not carry (from_xrd, or from_dict)",
                "method='wald' (the default)",
            )
        )
        method = check_bound_method(
            self,
            "mcf_cb",
            method,
            ("wald",) if bootstrap else ("wald", "bootstrap"),
            lr=NO_LIKELIHOOD,
            bootstrap=bootstrap,
        )
        check_option("bound", bound, BOUNDS)
        check_option("interp", interp, _MCF_INTERP)
        check_alpha_ci(alpha_ci)
        if method == "bootstrap":
            assert source is not None  # refused above
            check_option("bound_type", bound_type, ("log", "plain"))
            if dist is not None:
                check_option("dist", dist, ("z",))
            if variance is not None:
                raise ValueError(
                    "variance chooses the variance of the Wald bounds; "
                    "method='bootstrap' reads its bounds off refits and "
                    "takes none, so leave variance out with it"
                )
            n_boot = check_n_boot(n_boot)
            resampling = (
                source
                if isinstance(source, Resampling)
                else _item_resampling(*source)
            )
            return self._within_support(
                x,
                lambda q: self._alone(
                    q,
                    self._known_bounds(
                        q,
                        self._bootstrap_mcf_cb(
                            q,
                            resampling,
                            bound,
                            interp,
                            alpha_ci,
                            n_boot,
                            random_state,
                        ),
                        interp,
                    ),
                    interp=interp,
                ),
            )
        from surpyval.utils.removed_names import removed_value

        bound_type = removed_value(
            f"{type(self).__name__}.mcf_cb",
            "bound_type",
            bound_type,
            {"exp": "log", "normal": "plain"},
            "0.31",
        )
        var, df = self._wald_variance(variance, dist)
        robust = var is self.var
        return self._within_support(
            x,
            lambda q: self._alone(
                q,
                self._known_bounds(
                    q,
                    self._mcf_cb(
                        q, bound, interp, alpha_ci, bound_type, var, df
                    ),
                    interp,
                    var,
                ),
                keep=robust and variance == "robust",
                interp=interp,
            ),
        )

    def _alone(
        self,
        x: npt.ArrayLike,
        out: npt.NDArray,
        keep: bool = False,
        interp: str = "step",
    ) -> npt.NDArray:
        """The bounds ``out`` at ``x``, NaN, with a warning, from the
        first event at which one item alone was at risk (``lone_from``):
        from there its events tell nothing of how the items' counts
        differ, the MCF rises and an interval would keep its width (the
        bootstrap's too: the lone item's steps are the same in every
        resample that has it). ``keep``: ``variance='robust'`` asked by
        name, whose numbers, R's ``reda``'s, stay, with a warning of their
        own. Joined linearly (``interp='linear'``), from just after the
        time before ``lone_from`` on the grid, where the line to its
        bounds starts."""
        lone = self.lone_from
        if lone is None:
            return out
        q = np.atleast_1d(np.asarray(x, dtype=float))
        past = q >= lone
        joined, stop = "", f"before {lone:g}"
        if interp == "linear":
            grid, _ = self._curve_from_origin(self.mcf_hat)
            before = grid[grid < lone]
            if before.size:
                past = q > before[-1]
                joined = (
                    f" (joined linearly, from just after {before[-1]:g}, "
                    "where the line to it starts)"
                )
                stop = f"at {before[-1]:g}"
        if not past.any():
            return out
        shown = f"{lone:g}"
        if keep:
            warnings.warn(
                f"From {shown} on, where one item alone is still watched, "
                "variance='robust' keeps R's reda bounds, as asked: they are "
                "told from that one item's own steps, and are too narrow, "
                f"for nothing is known there of how the items differ "
                f"({int(past.sum())} of the {past.size} time(s)). Leave "
                "variance out for NaN there, or stop before "
                f"{shown}.",
                stacklevel=caller_stacklevel(),
            )
            return out
        out = np.array(out, dtype=float)
        out[past] = np.nan
        warnings.warn(
            f"{_FLAT} from {shown} on ({int(past.sum())} of the "
            f"{past.size} time(s)){joined}: from that event one item alone is "
            "still watched, so nothing is known of how the items' counts "
            f"differ, which the bounds are told from. Stop {stop}, the "
            "end of the last stretch with two items or more, or, if "
            "the events follow a Poisson process, fit one (HPP or "
            "CrowAMSAA) and read its cif_cb.",
            stacklevel=caller_stacklevel(),
        )
        return out

    def _wald_variance(
        self, variance: str | None, dist: str | None
    ) -> tuple[npt.NDArray | None, npt.NDArray | None]:
        """The variance of the Wald bounds and the degrees of freedom of
        their t quantile at each time (``None`` for z): the jackknife one
        on its count, ``df_jackknife``, where the model has it (the
        default), else the stored variance (Lawless-Nadeau, or
        ``from_xrd``'s per step) with z."""
        if variance is not None:
            check_option("variance", variance, ("jackknife", "robust"))
        if dist is not None:
            check_option(
                "dist",
                dist,
                ("z",),
                "The 't' option (Student-t with the at-risk count as "
                "degrees of freedom) was removed: it had no justification "
                "and was undefined once the risk set fell to one item. The "
                "default bounds (variance='jackknife') use Student's t on "
                "its count (df_jackknife); dist='z' asks for the normal "
                "quantile.",
            )
        count = self.df_jackknife
        have = self.var_jackknife is not None and count is not None
        if variance == "jackknife" and not have:
            raise ValueError(
                "variance='jackknife' needs the per-item data the model was "
                "fitted to, which this one does not carry (from_xrd, a "
                "simulation, or a dict saved before 0.36). Use "
                "variance='robust', the variance it holds."
            )
        if variance == "robust" or not have:
            return self.var, None
        if dist == "z":
            return self.var_jackknife, None
        # (no count before the first event, where the bounds are [0, 0],
        # nor from lone_from on, where they are NaN: any will do there)
        count = np.asarray(count, dtype=float)
        return self.var_jackknife, np.where(np.isfinite(count), count, 1.0)

    def _drawn_bounds(self, alpha_ci: float) -> npt.NDArray | None:
        """The bounds a plot draws, at each of the model's times: without
        the warning where some are not known, and ``None`` where none is."""
        if self.var is None:
            return None
        with ignoring_warnings(message=_FLAT):
            cb = np.asarray(self.mcf_cb(self.x, alpha_ci=alpha_ci))
        return None if np.isnan(cb).all() else cb

    def _known_bounds(
        self,
        x: npt.ArrayLike,
        out: npt.NDArray,
        interp: str,
        var: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """The bounds ``out`` at ``x``, NaN (with a warning) where the
        items do not differ and so tell nothing of the MCF's variance
        (``var``, the stored one by default)."""
        var = self.var if var is None else var
        if var is None:
            return out
        flat = without_spread(np.asarray(var), self.mcf_hat).astype(float)
        if not flat.any():
            return out
        q = np.atleast_1d(np.asarray(x, dtype=float))
        if interp == "linear":
            grid, flat = self._curve_from_origin(flat)
            unknown = np.interp(q, grid, flat) > 0
        else:
            at = np.searchsorted(self.x, q, side="right") - 1
            unknown = (at >= 0) & (flat[np.clip(at, 0, None)] > 0)
        unknown &= ~np.isnan(self._mcf(q, interp))
        if not unknown.any():
            return out
        out = np.array(out, dtype=float)
        out[unknown] = np.nan
        warnings.warn(
            f"{_FLAT} at {int(unknown.sum())} of the "
            f"{unknown.size} time(s): by then every item had had the same "
            "number of events (as a single item always has), so the "
            "variance, which is told from how the items differ, is 0, and "
            "the MCF is not known exactly. Use more items, or, if the "
            "events follow a Poisson process, fit one (HPP or CrowAMSAA) "
            "and read its cif_cb.",
            stacklevel=caller_stacklevel(),
        )
        return out

    def _bootstrap_mcf_cb(
        self,
        x: npt.ArrayLike,
        resampling: Resampling,
        bound: str,
        interp: str,
        alpha_ci: float,
        n_boot: int,
        random_state: Any,
    ) -> npt.NDArray:
        """``mcf_cb(method='bootstrap')`` without the support (see
        :func:`_bootstrap_mcf_bounds`), NaN where this estimate's MCF is
        (past its last time, before its origin, at a missing ``x``)."""
        q = np.atleast_1d(np.asarray(x, dtype=float))
        out = _bootstrap_mcf_bounds(
            resampling, q, bound, interp, alpha_ci, n_boot, random_state
        )
        undefined = np.isnan(self._mcf(q, interp))
        return np.where(
            undefined[:, None] if bound == "two-sided" else undefined,
            np.nan,
            out,
        )

    def _mcf_cb(
        self,
        x: npt.ArrayLike,
        bound: str,
        interp: str,
        alpha_ci: float,
        bound_type: str,
        var: npt.NDArray | None,
        df: npt.NDArray | None,
    ) -> npt.NDArray:
        # ``mcf_cb`` without the bounds (see ``set_support``): the variance
        # ``var`` with Student's t on ``df`` degrees of freedom at each of
        # the model's times, or the normal quantile where ``df`` is None.
        check_option("bound_type", bound_type, ("log", "plain"))
        x = np.atleast_1d(np.asarray(x, dtype=float))

        def quantile(p: float) -> Any:
            if df is None:
                return float(norm.ppf(p))
            return student.ppf(p, np.asarray(df, dtype=float))

        stat: float | npt.NDArray
        if bound in ["upper", "lower"]:
            stat = quantile(alpha_ci)
            if bound == "upper":
                stat = -stat
        elif bound == "two-sided":
            stat = quantile(alpha_ci / 2)
            # Row 0 carries the negative multiplier (lower bound), row 1
            # the positive one, so two-sided output is [lower, upper] —
            # it used to be [upper, lower], inconsistent with the
            # parametric cif_cb (#285).
            stat = np.array([1, -1]).reshape(2, 1) * stat

        if var is None:
            raise ValueError(
                "This model carries no variance (a simulated MCF), so "
                "confidence bounds are unavailable."
            )
        # (rounding can leave a variance of 0 just below it)
        se = np.sqrt(np.maximum(var, 0.0))
        if bound_type == "log":
            # Log-scale (exponential) bounds
            # Before the first event (possible for one cause of a
            # cause-specific MCF) the estimate and its variance are both
            # 0, and so are the bounds -- not 0/0.
            positive = self.mcf_hat > 0
            ratio = np.divide(
                se,
                self.mcf_hat,
                out=np.zeros_like(self.mcf_hat, dtype=float),
                where=positive,
            )
            mcf_cb = self.mcf_hat * np.exp(stat * ratio)
        else:
            # Normal (Wald) bounds: estimate +- z * standard error. This
            # used to scale the standard error by the estimate again
            # (sqrt(var * mcf**2)), giving far too wide, negative bounds.
            mcf_cb = self.mcf_hat + se * stat
        # Let's not assume we can predict above the highest measurement
        # ... nor at a missing time (see ``_mcf``).
        invalid = (x > self.x.max()) | (x < self._origin()) | np.isnan(x)
        if interp == "step":
            # Select by query position FIRST, then mask the query-length
            # result: the masks used to be applied to the grid-length
            # array, which zeroed whole bound rows, wrapped out-of-range
            # queries to the last grid value, and crashed with an
            # IndexError for more queries than bounds (#285).
            idx = np.searchsorted(self.x, x, side="right") - 1
            safe_idx = np.clip(idx, 0, None)
            below = idx < 0
            if bound == "two-sided":
                mcf_cb = mcf_cb[:, safe_idx].T
                mcf_cb[below, :] = 0
                mcf_cb[invalid, :] = np.nan
            else:
                mcf_cb = mcf_cb[safe_idx]
                mcf_cb[below] = 0
                mcf_cb[invalid] = np.nan
        elif interp == "linear":
            # From 0 at the origin, as the linear MCF itself is: before the
            # first event the bounds used to be held at the first event's,
            # so they did not contain the interpolated MCF.
            grid, bounds = self._curve_from_origin(mcf_cb)
            if bound == "two-sided":
                R1 = np.interp(x, grid, bounds[0, :])
                R2 = np.interp(x, grid, bounds[1, :])
                mcf_cb = np.vstack([R1, R2]).T
            else:
                mcf_cb = np.interp(x, grid, bounds)
            mcf_cb[invalid] = np.nan
        return mcf_cb

    def plot(
        self,
        *,
        alpha_ci: float = 0.05,
        plot_bounds: bool = True,
        ax: Axes | None = None,
        start: float = 0.0,
    ) -> Axes:
        """
        Plot the MCF as a step function, with its confidence bounds.
        The arguments are keyword only.

        Parameters
        ----------
        alpha_ci : float, optional
            The total tail probability of the two-sided bounds: a
            ``1 - alpha_ci`` interval. Defaults to 0.05.
        plot_bounds : bool, optional
            Whether to draw the bounds (skipped if the model has no
            variance, and at the times where :meth:`mcf_cb` has none
            because every item had had the same number of events, so
            always for a single item). Defaults to :code:`True`.
        ax : matplotlib Axes, optional
            The axes to draw on. Defaults to the current axes.
        start : float, optional
            The time the step plot starts from, at an MCF of 0. Defaults
            to 0.

        Returns
        -------
        matplotlib Axes
        """
        check_alpha_ci(alpha_ci)
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        # Prepend the start point so the step plot always begins from it
        # (the MCF is 0 before the first observed event).
        if start is not None and start < self.x.min():
            x = np.hstack([[start], self.x])
            mcf_hat = np.hstack([[0.0], self.mcf_hat])
        else:
            x = self.x
            mcf_hat = self.mcf_hat

        themed = plotting.theme_enabled()
        (line,) = ax.step(
            x,
            mcf_hat,
            where="post",
            label="MCF",
            color=plotting.next_color(ax),
            linewidth=plotting.LINE_WIDTH if themed else None,
        )
        if plot_bounds:
            cb = self._drawn_bounds(alpha_ci)
            if cb is not None:
                if start is not None and start < self.x.min():
                    cb = np.vstack([[0.0, 0.0], cb])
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
        label_axes(ax, self.unit, "Mean cumulative function")
        plotting.style_axes(ax)
        return ax

    @classmethod
    def from_xrd(
        cls, x: npt.ArrayLike, r: npt.ArrayLike, d: npt.ArrayLike
    ) -> NonParametricCounting:
        """Build the Nelson-Aalen MCF from an ``(x, r, d)`` triple; the
        single home of the estimator.

        An ``(x, r, d)`` triple does not say which item each event came
        from, so the variance here is the per-step (naive) one, which
        assumes that the ``d`` events at a time all happened to different
        items (so ``d <= r``; a step with more events than items at risk
        makes the variance NaN from there on). Each of the ``r`` items at
        risk then contributes 1 or 0 events, and the step's increment
        ``d / r`` has estimated variance

        .. math::

            \\frac{1}{r^2} \\sum_k \\Big(n_k - \\frac{d}{r}\\Big)^2
            = \\frac{d (r - d)}{r^3},

        the squared deviations of the items' counts from the step's mean
        :math:`d/r`. Steps are treated as independent of one another. That
        is right for a Poisson process but understates the variance when
        items differ in their rates, because it has no within-item
        covariance. :meth:`fit` (and ``CauseSpecificMCF``) have the per-item
        data and replace it with the Lawless-Nadeau robust variance.

        Examples
        --------
        Two events at a time when three items are at risk:

        >>> from surpyval.recurrent import NonParametricCounting
        >>> model = NonParametricCounting.from_xrd([1.0], [3], [2])
        >>> model.mcf_hat, model.var
        (array([0.66666667]), array([0.07407407]))
        """
        out = cls()
        x, r, d = np.asarray(x), np.asarray(r), np.asarray(d)
        out.x, out.r, out.d = x, r, d
        out.mcf_hat = np.cumsum(d / r)
        # Centred on the step's mean d / r. It used to be centred on 1 / r
        # (the mean only when d == 1), which overstated the variance of
        # tied steps; for d == 1 the two agree. d (r - d) / r^3 is 0 when
        # there are no events, so no masking is needed. More events than
        # items at risk breaks the one-event-per-item assumption, and the
        # triple cannot say how the events were shared out, so the
        # variance from that step on is unknown (NaN), not negative.
        step_var = np.where(d <= r, d * (r - d) / r**3, np.nan)
        out.var = np.cumsum(step_var)
        return out

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self, data: EventHistoryData
    ) -> NonParametricCounting:
        """
        Fit the MCF from a prepared
        :class:`~surpyval.utils.event_history_data.EventHistoryData`,
        as ``handle_xicn`` builds it. :meth:`fit` builds one from
        its arrays and calls this; the same restrictions on censoring and
        truncation apply.

        Returns
        -------
        NonParametricCounting
            The fitted estimate.
        """
        out = self._point_estimate(data)
        out.var = _lawless_nadeau_var(data, out.x, out.r, out.d)
        set_jackknife(out, data)
        return out

    def _point_estimate(self, data: EventHistoryData) -> NonParametricCounting:
        """:meth:`_fit_from_recurrent_data` without the Lawless-Nadeau
        variance, which costs about (items x distinct times) and which the
        simulations, returning only the MCF, discard."""
        reject_unsupported_nonparametric(data, "NonParametricCounting")
        out = type(self).from_xrd(*data.to_xrd())
        out.data = data
        out.origin = _observation_origin(data)
        return out

    @ambiguous_item_ids("fit(x, c, n, t)")
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        self,
        x: npt.ArrayLike,
        i: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | float | None = None,
        tr: npt.ArrayLike | float | None = None,
        windows: dict | None = None,
    ) -> NonParametricCounting:
        """
        Fit a nonparametric (Nelson-Aalen) MCF.

        Parameters
        ----------
        x : array like
            Event (and censoring) times.
            Or a ``SurpyvalData`` with each row's unit ``i``, which
            holds the data: ``fit(data)``, with the other data
            arguments left out. Its rows are read as each unit's
            history (gaps as ``windows``, covariates that change
            within a unit by ``fit_tvc`` where the model has one),
            and the model's ``notes`` say what was made of the
            terminal flags ``a``.
        i : array like, optional
            Item / subject id for each row. Defaults to a single item.
        c : array like, optional
            Censoring flag for each row: 0 an observed event, 1 the
            right-censored end of an item's observation. Left- (-1) and
            interval- (2) censored rows are not supported and raise a
            ``ValueError``.
        n : array like, optional
            The number of events each row stands for. This model takes exact
            events (``c=0``) and end-of-observation rows (``c=1``), each of
            which stands for one, so every ``n`` is 1 (``n > 1`` is refused:
            repeat the row for simultaneous events). Defaults to 1.
        tl : array like or scalar, optional
            Left-truncation (delayed-entry) time of each item: a scalar for
            every item, one value per row (the same on every row of an
            item), or one value per item, in the sorted order of the item
            ids (``np.unique(i)``; read per row when there are as many rows
            as items). An item is observed over ``(tl, T]``: it joins the
            at-risk set just after ``tl``, so earlier event times are
            estimated over a smaller risk set, and an event exactly at its
            ``tl`` is refused.
        tr : array like or scalar, optional
            Accepted for a uniform interface; a finite value (right
            truncation) is refused: give the end of an item's observation
            as a ``c=1`` row.
        windows : dict, optional
            Gapped (multi-window) observation: a mapping ``{item: [(start,
            end), ...]}`` giving each item's disjoint observation windows.
            When given, every row in ``x`` must be an observed event (``c=0``).
            Each window becomes its own at-risk period, so an item is correctly
            absent from the risk set during a gap. Mutually exclusive with
            ``tl``/``tr``.

        Returns
        -------
        NonParametricCounting
            The fitted estimate.

        Examples
        --------
        Two systems observed to t = 60 (the ``c=1`` rows):

        >>> from surpyval.recurrent import NonParametricCounting
        >>> x = [3, 9, 20, 35, 56, 60, 11, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 1]
        >>> model = NonParametricCounting.fit(x, i=i, c=c)
        >>> model.mcf([10, 30, 60])
        array([1. , 2. , 3.5])
        >>> bounds = model.mcf_cb([10, 30, 60])
        >>> bounds[2]  # [lower, upper] at t = 60
        ConfidenceBounds(lower=0.01510464, upper=811.00910749, level=95%)

        Two systems say little about how systems differ, and the default
        interval (the jackknife variance, Student's t on one degree of
        freedom) says so. The robust variance with z, R's ``reda::mcf``,
        is far narrower, and with so few items far too narrow:

        >>> bounds = model.mcf_cb([10, 30, 60], variance="robust")
        >>> bounds.lower
        array([0.25009765, 1.00019529, 1.93248007])
        >>> bounds.upper
        array([3.99843816, 3.999219  , 6.33900458])
        """
        data = handle_xicn(x, i, c, n, tl=tl, tr=tr, windows=windows)
        return self._fit_from_recurrent_data(data)


def _observation_origin(data: EventHistoryData) -> float:
    """Where the MCF starts: time 0, or the earliest entry ``tl`` when an
    item enters before 0 (its negative times are then observed; the MCF
    used to be NaN there)."""
    tl = np.asarray(data.tl, dtype=float)
    finite = tl[np.isfinite(tl)]
    return float(min(0.0, finite.min())) if finite.size else 0.0


# The blocks the Lawless-Nadeau sum is centred in (see there).
_LN_BLOCKS = 64


def count_items(data: EventHistoryData) -> int:
    """The items of ``data``, an item split into observation windows
    counted once (as the variance's clusters are)."""
    window_map = getattr(data, "window_map", None) or {}
    return len({window_map[k][0] if k in window_map else k for k in data.ids})


def set_jackknife(
    model: Any, data: EventHistoryData, counted: npt.NDArray | None = None
) -> None:
    """Give a fitted MCF ``model`` its jackknife variance, its count of
    degrees of freedom at each time, its items and the first event at
    which one item alone was at risk (``lone_from``); ``counted`` as for
    :func:`_lawless_nadeau_var`."""
    var, count, at_risk = _lawless_nadeau_var(
        data,
        model.x,
        model.r,
        model.d,
        counted=counted,
        jackknife=True,
        moments=True,
    )
    model.var_jackknife = var
    model.df_jackknife = count
    model.n_items = count_items(data)
    lone = np.flatnonzero((np.asarray(model.d) > 0) & (at_risk == 1))
    model.lone_from = float(model.x[lone[0]]) if lone.size else None


def _lawless_nadeau_var(
    data: EventHistoryData,
    x: npt.NDArray,
    r: npt.NDArray,
    d: npt.NDArray,
    counted: npt.NDArray | None = None,
    jackknife: bool = False,
    moments: bool = False,
) -> Any:
    """The Lawless-Nadeau robust variance of the Nelson-Aalen MCF, or
    (``jackknife=True``) its jackknife variance; with ``moments=True``,
    ``(variance, count, at_risk)``: also the degrees of freedom of the
    variance at each time (:func:`_risk_set_count`) and the number of
    items (clusters) at risk at each time.

    With :math:`\\delta_k(t)` item ``k``'s at-risk indicator,
    :math:`n_k(t)` its events at ``t`` and :math:`\\hat{m}(t) = d(t)/r(t)`
    the MCF increment,

    .. math::

        \\widehat{Var}\\,\\hat{M}(t) = \\sum_k \\Big[ \\sum_{t_j \\le t}
        \\frac{\\delta_k(t_j)}{r(t_j)} \\big(n_k(t_j) -
        \\hat{m}(t_j)\\big) \\Big]^2 .

    Each item's deviations are summed over time *before* squaring, so
    an item with a high rate throughout adds its covariance across
    steps; that is what makes the variance robust to items differing in
    their rates (it does not assume a Poisson process). Items split
    into observation windows are regrouped under their original item.
    With a single item there is nothing to compare it with, and the
    variance is zero.

    The jackknife variance leaves out one item (cluster) at a time: the
    MCF without item ``k`` changes by its sum above with :math:`1 / (r -
    1)` in place of :math:`1 / r` (0 where it is the only item at risk,
    whose step is then kept), those changes sum to 0 over the items, and
    the variance is :math:`(n - 1) / n` times the sum of their squares,
    :math:`n` the items. With every item at risk throughout it is
    :math:`n / (n - 1)` times the Lawless-Nadeau variance.

    ``counted`` is an optional row mask restricting which events count
    (``n_k``); ``d`` must count the same events. The cause-specific MCF
    passes the rows of one cause, so the other causes' events count as
    non-events while the risk set stays shared.

    The sum is formed without a pass over the time grid per item, which
    was O(items x times) (#521). With :math:`W(t) = \\sum_{t_j \\le t}
    \\hat{m}(t_j) / r(t_j)`, a cluster's (an item's, or a windowed item's
    windows') running sum is :math:`C(t) = D(t) - \\alpha(t) W(t)`: its
    events' :math:`n / r` and its windows' :math:`W` at entry and exit
    make up :math:`D`, and :math:`\\alpha` counts its windows open at
    :math:`t`. Both change only at its own rows and window ends, so
    :math:`\\sum C^2 = \\sum D^2 - 2 W \\sum \\alpha D + W^2 \\sum
    \\alpha^2` is accumulated from the changes, in O(rows + times), with
    :math:`D` and :math:`W` measured from the start of each of a few
    blocks of the time grid so that the three sums do not cancel (the
    result agrees with the sum over items to about 1e-13).
    """
    x_out = data.midpoints if data.x.ndim == 2 else data.x
    is_event = (data.c == 0) | (data.c == 2) | (data.c == -1)
    if counted is not None:
        is_event = is_event & counted
    m = len(x)
    if m == 0:
        return np.zeros(0)
    col = np.searchsorted(x, x_out)
    dm = np.where(r > 0, d / np.where(r > 0, r, 1), 0.0)
    if jackknife:
        inv_r = np.where(r > 1, 1.0 / np.where(r > 1, r - 1, 1), 0.0)
    else:
        inv_r = np.where(r > 0, 1.0 / np.where(r > 0, r, 1), 0.0)
    W = np.cumsum(inv_r * dm)
    window_map = getattr(data, "window_map", None) or {}
    # The same windows the risk set ``r`` was built from, so each item's
    # at-risk indicator agrees with its share of ``r`` (including a
    # right-truncation close past its last row).
    entry, exit_ = data.item_observation_windows()
    # Each item's at-risk run of the grid, lo..hi (empty when lo > hi):
    # the grid times in its window (entry, exit].
    lo = np.searchsorted(x, entry, side="right")
    hi = np.searchsorted(x, exit_, side="right") - 1
    # Items split into observation windows are regrouped under their
    # original item, as one cluster.
    keys: dict = {}
    cluster = np.array(
        [
            keys.setdefault(
                window_map[item][0] if item in window_map else item, len(keys)
            )
            for item in data.ids
        ],
        dtype=np.intp,
    )
    # Each row's item, as its position in ``data.ids``.
    row_item = data.item_rows()[1]
    # An event counts where its item is at risk, as the at-risk indicator
    # multiplied it before.
    ev = is_event & (col >= lo[row_item]) & (col <= hi[row_item])
    open_ = lo <= hi
    closes = open_ & (hi + 1 < m)
    W_before = np.where(lo > 0, W[np.maximum(lo - 1, 0)], 0.0)
    # The changes to (D, alpha) of each cluster, and the grid time from
    # which each holds: its events, its windows opening and closing.
    where = np.concatenate([col[ev], lo[open_], hi[closes] + 1])
    owner = np.concatenate(
        [
            cluster[row_item[ev]],
            cluster[open_],
            cluster[closes],
        ]
    )
    d_D = np.concatenate(
        [
            np.asarray(data.n, dtype=float)[ev] * inv_r[col[ev]],
            W_before[open_],
            -W[hi[closes]],
        ]
    )
    d_alpha = np.concatenate(
        [
            np.zeros(int(ev.sum())),
            np.ones(int(open_.sum())),
            -np.ones(int(closes.sum())),
        ]
    )
    if where.size == 0:
        empty = np.zeros(m)
        return (empty, np.ones(m), empty) if moments else empty
    # Each cluster's state after each of its changes, in time order: a
    # running sum within each cluster, taken a step at a time across all
    # clusters at once (a cumsum over every cluster, less its value at
    # the cluster's start, loses the digits the clusters before it carry).
    order = np.lexsort((where, owner))
    where, owner = where[order], owner[order]
    D, alpha = d_D[order], d_alpha[order]
    first = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    length = np.diff(np.r_[first, owner.size])
    D_prev, alpha_prev = np.zeros_like(D), np.zeros_like(alpha)
    for step in range(1, int(length.max())):
        at = first[length > step] + step
        D_prev[at], alpha_prev[at] = D[at - 1], alpha[at - 1]
        D[at] += D[at - 1]
        alpha[at] += alpha[at - 1]
    # Summed over the clusters, C^2 = D^2 - 2 W alpha D + W^2 alpha^2
    # loses to cancellation what D^2 and W^2 are larger than C^2: much,
    # where the items' counts are alike. So the time grid is cut into
    # blocks of equal growth in W, and in block b each cluster is centred
    # on the block's start, g = D - alpha W(s_b), with u = W(t) - W(s_b):
    # C = g - alpha u, with g and u no larger than C and W's growth over
    # the block.
    starts = np.unique(
        np.searchsorted(W, W[-1] * np.arange(_LN_BLOCKS) / _LN_BLOCKS)
    )
    starts = np.unique(np.r_[0, starts[starts < m]])
    block = np.searchsorted(starts, np.arange(m), side="right") - 1
    W_start = W[starts]
    # Each change, centred on its own block: what it adds to the sums.
    W_b = W_start[block[where]]
    g_new = D - alpha * W_b
    g_old = D_prev - alpha_prev * W_b
    diff = [
        np.bincount(where, g_new * g_new - g_old * g_old, minlength=m),
        np.bincount(where, alpha * g_new - alpha_prev * g_old, minlength=m),
        np.bincount(
            where, alpha * alpha - alpha_prev * alpha_prev, minlength=m
        ),
    ]
    # (the clusters at risk: those with a window open)
    at_risk = np.cumsum(
        np.bincount(
            where,
            (alpha > 0).astype(float) - (alpha_prev > 0).astype(float),
            minlength=m,
        )
    )
    if starts.size > 1:
        # Each cluster's state carried into a block (after its last
        # change before the block starts) moves to the new centre there.
        n_clusters = len(keys)
        key = owner.astype(np.int64) * (m + 1) + where
        b = np.arange(1, starts.size)
        query = (
            np.arange(n_clusters, dtype=np.int64)[:, None] * (m + 1)
            + starts[b][None, :]
        )
        last = np.searchsorted(key, query, side="left") - 1
        carried = (last >= 0) & (
            owner[np.maximum(last, 0)] == np.arange(n_clusters)[:, None]
        )
        last = last[carried]
        b = np.broadcast_to(b, carried.shape)[carried]
        D_c, alpha_c = D[last], alpha[last]
        g_to = D_c - alpha_c * W_start[b]
        g_from = D_c - alpha_c * W_start[b - 1]
        at = starts[b]
        diff[0] += np.bincount(at, g_to * g_to - g_from * g_from, minlength=m)
        diff[1] += np.bincount(at, alpha_c * (g_to - g_from), minlength=m)
    s_gg, s_ag, s_aa = (np.cumsum(v) for v in diff)
    u = W - W_start[block]
    total = s_gg - 2.0 * u * s_ag + u * u * s_aa
    if jackknife:
        n = len(keys)
        total = total * ((n - 1) / n if n > 1 else 0.0)
    if moments:
        count = _risk_set_count(dm, at_risk, lo, hi, cluster, open_, len(keys))
        return total, count, at_risk
    return total


def _risk_set_count(
    dm: npt.NDArray,
    at_risk: npt.NDArray,
    lo: npt.NDArray,
    hi: npt.NDArray,
    cluster: npt.NDArray,
    open_: npt.NDArray,
    n: int,
) -> npt.NDArray:
    """The degrees of freedom of the jackknife variance at each time:
    Bell and McCaffrey's count under a working Poisson model, a number of
    the risk sets alone (Bell and McCaffrey 2002, Pustejovsky and Tipton
    2018).

    With :math:`Y_s` the items (clusters) at risk at the event time
    :math:`s`, :math:`d\\hat{M}_s` the MCF's step there and :math:`P_s`
    the centring matrix on the items at risk (:math:`I - 11'/Y_s` on
    them, 0 elsewhere), the items' summed deviations have, under a
    Poisson process common to the items, a covariance proportional to
    :math:`\\Omega(t) = \\sum_{s \\le t} w_s P_s`,
    :math:`w_s = d\\hat{M}_s / (Y_s - 1)^2`, and the count is
    :math:`(\\operatorname{tr} \\Omega)^2 / \\operatorname{tr}(\\Omega^2)`:
    with :math:`o` the items at risk at both :math:`s` and :math:`u`,
    :math:`\\operatorname{tr}(P_s P_u) = o - o/Y_s - o/Y_u + o^2 / (Y_s
    Y_u)`, which is :math:`\\min(Y_s, Y_u) - 1` where the risk sets are
    nested (no item enters after the first event): one pass then. It is
    ``n - 1`` exactly where every item is watched throughout, at least 1
    (taken so where it is less) and at most ``n - 1``, whatever the events
    (``1`` is a null vector of :math:`\\Omega`). 1 where there is none:
    before the first event, where the bounds are ``[0, 0]``, and from the
    first event with one item alone at risk on, where they are NaN (kept
    finite so that a saved model needs no non-finite values)."""
    m = dm.size
    count = np.ones(m)
    events = np.flatnonzero(dm > 0)
    if events.size == 0:
        return count
    Y = at_risk[events]
    lone = np.flatnonzero(Y < 1.5)
    stop = lone[0] if lone.size else events.size
    E, Y = events[:stop], Y[:stop]
    if E.size:
        w = dm[E] / (Y - 1.0) ** 2
        T1 = np.cumsum(w * (Y - 1.0))
        if not np.any(lo[open_] > E[0]):
            # nested: tr(P_s P_u) = Y_later - 1
            before = np.cumsum(w) - w
            T2 = np.cumsum(w * (Y - 1.0) * (2.0 * before + w))
        else:
            runs = _runs_at_events(E, lo[open_], hi[open_], cluster[open_])
            if runs is not None:
                T2 = _interval_tr2(Y, w, *runs)
            else:
                T2 = _overlap_tr2(E, Y, w, lo, hi, cluster, open_, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.clip(T1**2 / T2, 1.0, max(n - 1, 1))
        at = np.searchsorted(E, np.arange(m), side="right") - 1
        count = np.where(at >= 0, k[np.maximum(at, 0)], 1.0)
    if lone.size:
        count[events[lone[0]] :] = 1.0
    return count


def _runs_at_events(
    E: npt.NDArray, lo: npt.NDArray, hi: npt.NDArray, cluster: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray] | None:
    """Each item's (cluster's) run of the events ``E`` it is at risk at,
    ``a <= s < x`` in the events' numbering, its windows that meet joined;
    ``None`` where an item is at risk over two runs or more (a gap
    between windows with an event in it)."""
    a = np.searchsorted(E, lo, side="left")
    x = np.searchsorted(E, hi, side="right")
    keep = a < x
    a, x, cl = a[keep], x[keep], cluster[keep]
    order = np.lexsort((a, cl))
    a, x, cl = a[order], x[order], cl[order]
    same = cl[1:] == cl[:-1]
    if not same.any():
        return a, x
    # (windows of one item that meet are one run: each start against the
    # furthest end of that item's windows before it)
    lift = cl.astype(np.int64) * (int(E.size) + 1)
    reach = np.maximum.accumulate(x + lift) - lift
    if np.any(same & (a[1:] > reach[:-1])):
        return None
    first = np.r_[True, ~same]
    start = np.flatnonzero(first)
    return a[start], np.maximum.reduceat(x, start)


def _interval_tr2(
    Y: npt.NDArray, w: npt.NDArray, a: npt.NDArray, x: npt.NDArray
) -> npt.NDArray:
    """:math:`\\operatorname{tr}(\\Omega^2)` after each event (as
    :func:`_risk_set_count`) where each item is at risk over one run of
    the events, ``a <= s < x``, entering after the first event or not:
    in :math:`O(N \\log N)` for ``N`` items.

    With :math:`v = w / Y` and the sums of ``w`` and ``v`` before each
    event, the items at risk at both of two events are counted through
    each item's run: :math:`\\sum_{u < s} c_u o_{us} = Y_s C_s -
    \\sum_{k \\in R_s} C_{a_k}` (``C`` the sum of ``c`` before an event)
    and :math:`\\sum_{u < s} v_u o_{us}^2 = Y_s^2 V_s - \\sum_{k, l \\in
    R_s} V_{\\max(a_k, a_l)}`, the last summed in the order of entry
    (each item's place among those at risk), a sweep over the entries
    and exits with two Fenwick trees."""
    E = w.size
    v = w / Y
    W_ex = np.cumsum(w) - w
    V_ex = np.cumsum(v) - v

    def over_risk_set(values: npt.NDArray) -> npt.NDArray:
        # the sum of each at-risk item's value, at each event
        diff = np.bincount(a, values, minlength=E + 1)
        diff -= np.bincount(x, values, minlength=E + 1)
        return np.cumsum(diff)[:E]

    rank = np.empty(a.size, dtype=np.intp)
    rank[np.argsort(a, kind="stable")] = np.arange(a.size)
    f = V_ex[a]
    L_w = Y * W_ex - over_risk_set(W_ex[a])
    L_v = Y * V_ex - over_risk_set(f)
    # Z: the sum over the items at risk of f times the number of items
    # entered before each that have left (from which its place follows)
    ops = np.r_[x, a]
    kind = np.r_[np.zeros(x.size, dtype=np.intp), np.ones(a.size, np.intp)]
    who = np.r_[np.arange(x.size), np.arange(a.size)]
    order = np.lexsort((kind, ops))
    ops, kind, who = ops[order], kind[order], who[order]
    n = a.size
    active = [0.0] * (n + 1)
    gone = [0] * (n + 1)
    total = 0.0
    Z = 0.0
    after = np.empty(ops.size)
    rank_l, f_l = rank.tolist(), f.tolist()
    for j, (k, item) in enumerate(zip(kind.tolist(), who.tolist())):
        o, fk = rank_l[item], f_l[item]
        # the items entered before it that have left
        i, D = o, 0
        while i > 0:
            D += gone[i]
            i -= i & -i
        if k:  # enters
            Z += fk * D
            i = o + 1
            while i <= n:
                active[i] += fk
                i += i & -i
            total += fk
        else:  # leaves
            Z -= fk * D
            i = o + 1
            while i <= n:
                active[i] -= fk
                i += i & -i
            total -= fk
            i, below = o + 1, 0.0
            while i > 0:
                below += active[i]
                i -= i & -i
            Z += total - below
            i = o + 1
            while i <= n:
                gone[i] += 1
                i += i & -i
        after[j] = Z
    at = np.searchsorted(ops, np.arange(E), side="right") - 1
    Zs = np.where(at >= 0, after[np.maximum(at, 0)], 0.0)
    S = over_risk_set(f * (2.0 * rank + 1.0)) - 2.0 * Zs
    Q = Y * Y * V_ex - S
    cross = (1.0 - 1.0 / Y) * L_w - L_v + Q / Y
    return np.cumsum(2.0 * w * cross + w * w * (Y - 1.0))


def _overlap_tr2(
    E: npt.NDArray,
    Y: npt.NDArray,
    w: npt.NDArray,
    lo: npt.NDArray,
    hi: npt.NDArray,
    cluster: npt.NDArray,
    open_: npt.NDArray,
    n: int,
) -> npt.NDArray:
    """:math:`\\operatorname{tr}(\\Omega^2)` after each event ``E`` (as
    :func:`_risk_set_count`) where items enter after the first event
    (late entry, windows): the events grouped by stretches of one risk
    set, the items at risk at both of two stretches counted from the
    items' at-risk indicators, a block of stretches at a time."""
    changes = np.unique(np.r_[lo[open_], hi[open_] + 1])
    stretch = np.searchsorted(changes, E, side="right")
    first = np.flatnonzero(np.r_[True, stretch[1:] != stretch[:-1]])
    h_of = np.cumsum(np.r_[True, stretch[1:] != stretch[:-1]]) - 1
    p = E[first]
    G = p.size
    # Each stretch's items at risk (a stretch has no change within it).
    a = np.searchsorted(p, lo[open_], side="left")
    b = np.searchsorted(p, hi[open_], side="right")
    cl = cluster[open_]
    mark = np.zeros((G + 1, n))
    np.add.at(mark, (a, cl), 1.0)
    np.add.at(mark, (b, cl), -1.0)
    risk = (np.cumsum(mark[:-1], axis=0) > 0.5).astype(float)
    Yh = Y[first]
    Wh = np.bincount(h_of, w, minlength=G)
    # past[h] = sum over the earlier stretches g of W_g tr(P_g P_h)
    past = np.zeros(G)
    step = max(1, int(4e6 // max(G, 1)))
    for c0 in range(0, G, step):
        c1 = min(G, c0 + step)
        o = risk @ risk[c0:c1].T
        tr = o - o / Yh[:, None] - o / Yh[None, c0:c1]
        tr += o * o / (Yh[:, None] * Yh[None, c0:c1])
        earlier = np.arange(G)[:, None] < np.arange(c0, c1)[None, :]
        past[c0:c1] = Wh @ np.where(earlier, tr, 0.0)
    # within a stretch, its own earlier events: W_before (Y - 1)
    cum = np.cumsum(w)
    start = (cum - w)[first]
    within = (cum - w) - start[h_of]
    Yi = Yh[h_of]
    return np.cumsum(
        2.0 * w * (past[h_of] + within * (Yi - 1.0)) + w * w * (Yi - 1.0)
    )
