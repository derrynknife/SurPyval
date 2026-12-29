from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd.numpy.numpy_boxes import ArrayBox

from surpyval.utils.dataframe import RecurrentDataFrameMixin
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.numeric import solve_increasing
from surpyval.utils.own_law import ALaw, drop_formulas, formula, own_law

# The NHPP likelihoods differentiate these functions with autograd, so a
# parameter (and hence any value computed from one) may be a plain array,
# a float, or an autograd ArrayBox -- the same union the univariate
# distributions use. ``ArrayLike`` would be a trap here: it admits str
# and bytes, so the concrete models' arithmetic would not type check.
Boxable = npt.NDArray | float | ArrayBox


#: The functions that are a process's law, for ``drop_formulas``.
_LAW = ("iif", "cif", "log_iif")

#: What a process of the package works out for its own law, and a subclass of
#: the user's that changes the law does not take over (#2360): estimates and
#: bounds in closed form, and which data have no best fit. (``HPP`` reads
#: from ``_exact_bounds_of`` whether its rate is still the whole law.)
_FORMULAS = (
    "_exact_bounds_of",
    "_closed_form_mle",
    "_likelihood_edge",
    "_limits_to_beat",
    "_log_intensity_line",
    "_curve_edges",
    "_limit_power",
    "_reciprocal_limit",
    "_mean_time_decides",
    "_excess_decides",
    "total_parameter",
    "inv_cif",
)

#: And what others ask it whether it has: a curve next to each of its limits.
_ASKED_FOR = ("_near_limits", "projection")


class CountingProcess(ALaw, FitterRepr, RecurrentDataFrameMixin, ABC):
    """
    Abstract base class for parametric counting-process intensity models.

    A counting process ``N(t)`` counts the number of events observed up to
    time ``t``. Every parametric counting process in surpyval is described
    by functions of time and its parameters:

    - ``iif`` the instantaneous intensity function (the rate of events),
    - ``cif`` the cumulative intensity function (the expected number of
      events by ``t``, i.e. the integral of ``iif`` from the origin), and
    - ``log_iif`` the natural logarithm of the instantaneous intensity,
      used directly in the log-likelihood.

    Concrete subclasses also expose a ``parameter_names`` attribute listing
    the names of the model's parameters. This shared base lets fitters such as
    :class:`ProportionalIntensityNHPP` verify, with a simple ``isinstance``
    check, that the intensity model handed to them really is a counting
    process.

    Examples
    --------
    It is abstract; the intensity models (``HPP``, ``CrowAMSAA``,
    ``Duane``, ``CoxLewis`` ...) are instances of it:

    >>> import numpy as np
    >>> from surpyval.recurrent import CountingProcess, CrowAMSAA
    >>> isinstance(CrowAMSAA, CountingProcess)
    True
    >>> CrowAMSAA.parameter_names
    ['alpha', 'beta']
    >>> x = [10, 19, 27, 34, 40, 45, 49, 52, 54]
    >>> model = CrowAMSAA.fit(x)
    >>> CrowAMSAA.cif(np.array([30.0, 60.0]), *model.params).round(4)
    array([ 2.7808, 11.1094])
    """

    #: The ``repr`` (#614)
    fitter_kind = "counting process fitter"

    #: Names of the model's parameters (see the class docstring).
    parameter_names: list

    #: ``(low, high)`` bounds per parameter, ``None`` for unbounded.
    bounds: tuple

    #: Whether the cumulative intensity times any positive constant is the
    #: same model with other parameters (it has a free scale, as ``HPP``'s
    #: rate, ``Duane``'s ``b``, ``CrowAMSAA``'s ``alpha`` and
    #: ``CoxLewis``'s ``alpha`` are). A proportional-intensity regression
    #: on it then has an intercept, so a constant covariate column is
    #: aliased (#502). False unless a model says so.
    has_scale: bool = False

    _functions_of_the_law = _LAW
    _asked_of_the_law = ("inv_cif",)

    #: The process whose exact bounds hold for this one: ``"HPP"``,
    #: ``"CrowAMSAA"``, or ``None``.
    _exact_bounds_of: str | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._settle_the_law()

    @classmethod
    def _finish_the_law(cls) -> None:
        drop_formulas(cls, _LAW, _FORMULAS, cls._general_methods, _ASKED_FOR)

    @classmethod
    def _general_methods(cls) -> "tuple[type, ...]":
        """The classes with the methods that hold for any law."""
        return (_FromTheLaw, CountingProcess)

    def _for_events(self, times: npt.NDArray) -> "CountingProcess":
        """The process to fit to data with events at ``times``: itself,
        unless something of it is placed by the data (``SplineNHPP``'s
        knots)."""
        return self

    def _warn_beyond(self, latest: npt.ArrayLike) -> None:
        """Say what a forecast to the ages ``latest`` rests on, where that
        is not the process fitted as a whole (``SplineNHPP`` past its last
        knot)."""

    #: What a printed model adds of its process: a line, or nothing.
    _printed_note: str = ""

    def _is_flat(self, params: npt.NDArray) -> bool:
        """Whether the parameters are on their way to a limit that no
        parameters reach (``SplineNHPP``)."""
        return False

    def _other_peaks(self, data: Any) -> list:
        """More parameters to search from where a search over this baseline
        ended on its way to that limit (``SplineNHPP``)."""
        return []

    def _ran_to_its_limit(self, params: npt.NDArray, passed: bool) -> bool:
        """Whether another model's search over this baseline ended on its way
        to a limit of the process that no parameters reach, which is then
        warned of (``SplineNHPP``); refused where it stopped at the edge of
        the parameters that are of a process. ``passed`` says whether it
        passed the checks of a maximum."""
        return False

    @abstractmethod
    def iif(self, x: Boxable, *params: Boxable) -> Boxable:
        """Instantaneous intensity function (event rate) at ``x``."""
        ...

    @abstractmethod
    def cif(self, x: Boxable, *params: Boxable) -> Boxable:
        """Cumulative intensity (expected event count) by ``x``."""
        ...

    @abstractmethod
    def log_iif(self, x: Boxable, *params: Boxable) -> Boxable:
        """Natural logarithm of the instantaneous intensity at ``x``."""
        ...


class _FromTheLaw:
    """What is found from the functions of a law of the user's own, where
    the formula of the model it is built on is not its (#2360)."""

    cif: Any

    def inv_cif(self, N: Any, *params: Any) -> Any:
        """The time by which ``N`` events are expected, solved for from
        ``cif``: 0 for none, infinite for more than there will be."""
        target = np.asarray(N, dtype=float)
        flat = target.ravel()
        out = np.where(flat == 0, 0.0, np.where(flat > 0, np.inf, np.nan))
        todo = np.flatnonzero((flat > 0) & np.isfinite(flat))
        out[todo] = solve_increasing(
            lambda t, sel: self.cif(t, *params) - flat[todo[sel]], todo.size
        )
        return out.reshape(target.shape)[()]


def has_own_law(process: Any) -> bool:
    """Whether the law of ``process`` is one of the user's own."""
    return own_law(process, _LAW)


def exact_bounds_of(process: Any) -> str | None:
    """``"HPP"`` or ``"CrowAMSAA"`` where ``process`` has that model's law,
    for which its closed forms and exact bounds are built; ``None`` for any
    other, a subclass of theirs that changes the law among them."""
    return formula(process, _LAW, "_exact_bounds_of")


def law_name(process: Any) -> str:
    """The name by which the package may take ``process`` for one of its
    own models, in a saved model and where a closed form is kept by name: a
    subclass of the user's that changes the law has the name of its class,
    as it can still have the ``name`` of the model it is built on."""
    if has_own_law(process):
        own = type(process).__name__
        return own if own != process.name else f"{own} (changed)"
    return process.name


class IntensityModel(CountingProcess):
    """
    Contract shared by the closed-form NHPP intensity baselines
    (``CrowAMSAA``, ``Duane``, ``CoxLewis``).

    These models are mathematically distinct but expose the *same* four
    functions of time and their parameters, plus a parameter initialiser. The
    contract -- and the docstrings describing each function -- lives here once
    so the concrete models only have to supply the maths:

    - ``cif(x, *params)`` cumulative intensity (expected event count) by ``x``,
      the integral of ``iif`` from the origin, with ``cif(0) == 0``;
    - ``iif(x, *params)`` instantaneous intensity (event rate) at ``x``;
    - ``log_iif(x, *params)`` natural logarithm of ``iif``, used directly in
      the log-likelihood for numerical stability;
    - ``inv_cif(N, *params)`` the time at which ``N`` events are expected to
      have occurred, i.e. the inverse of ``cif``;
    - ``parameter_initialiser(x)`` a starting parameter vector for the
      optimiser given the event times ``x``.

    All array arguments are evaluated elementwise.
    """

    @abstractmethod
    def inv_cif(self, N: Boxable, *params: Boxable) -> Boxable:
        """Time by which ``N`` events are expected; the inverse of ``cif``."""
        ...

    def parameter_initialiser(self, x: npt.ArrayLike) -> npt.NDArray:
        """Starting parameter vector for the optimiser given event times.

        All three baselines start the search from a vector of ones, so
        that is the default; a subclass whose parameters need a data-
        driven start overrides this.
        """
        return np.ones(len(self.parameter_names), dtype=float)
