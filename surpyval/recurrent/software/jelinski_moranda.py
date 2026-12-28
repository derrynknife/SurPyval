"""The Jelinski-Moranda model of software failures: a whole number of
faults, each found at the same rate.

The software starts testing with ``N`` faults. Each causes failures at
the rate ``phi`` until it is found and removed, so the time from failure
``i - 1`` to failure ``i`` is exponential with rate ``phi (N - i + 1)``.
With ``n`` failures seen in a total test time ``T`` (the last failure's
time, or the end of testing after it), the log-likelihood is

.. math::
    \\ell(N, \\phi) = n \\log \\phi + \\sum_{i=1}^{n} \\log(N - i + 1)
    - \\phi\\, (N T - K), \\qquad
    K = \\sum_{i=1}^{n} (i - 1)\\, x_i + n\\, x_c,

with ``x_i`` the times between failures and ``x_c`` the time tested
since the last one. For a given ``N`` it is greatest at ``phi = n / (N T
- K)``, which leaves the profile likelihood of ``N``, a function of whole
numbers ``N >= n``.

Expanding the profile in ``1 / N`` gives ``const + n (K / T - (n - 1) /
2) / N``: it comes down to its limit (a constant rate ``n / T``) where
``K / T > (n - 1) / 2``, and climbs to it for ever otherwise. So the
maximum-likelihood ``N`` is finite exactly when

.. math::
    \\frac{K}{T} > \\frac{n - 1}{2},

which in the failure times ``t_i`` reads ``mean(t) < (n + 1) T / (2 n)``:
the failures come early enough in the test. (Littlewood and Verrall
1981 give the condition for a test that ends at a failure.)
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval.recurrent.inference import check_alpha_ci
from surpyval.serialisation import (
    FLOAT,
    INT,
    Field,
    Maximum,
    SerialisableMixin,
)
from surpyval.utils.certain import asks_a_bound
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    refuse_what_no_recurrent_fit_takes,
)
from surpyval.utils.shapes import numeric_array
from surpyval.utils.surpyval_data import SurpyvalData, notation_as_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.ways_out import names_its_missing_bounds, who_takes

#: The whole numbers of faults past which a profile is read from its
#: limit: the likelihood there is within 1e-9 of the constant rate's.
_FAR = 1e15

#: How many whole numbers of faults the likelihood-ratio sets on ``phi``
#: and the rate take at a time: a longer stretch is narrowed to the pair
#: around its extreme until it is no longer than this.
_WHOLE = 1000

#: Why a single campaign has no case bootstrap bound (DECISIONS, D2, 10
#: Dec 2026), and what to use (#1730).
_NO_BOOTSTRAP = (
    "one campaign is one series of failures, and the case bootstrap "
    "resamples independent units, of which a single series has none: its "
    "failures are one dependent sequence (Efron and Tibshirani 1993, ch. "
    "8; Davison and Hinkley 1997, section 8.2)",
    "method='parametric_bootstrap' (campaigns simulated from the fit and "
    "refitted, conditional on the model), method='lr' (the default), "
    "whose upper bound says when N is unbounded, or method='wald'",
)

#: Why one campaign has no BCa bound (``LittlewoodVerrall`` reads it too).
_NO_BCA = (
    "BCa's acceleration is the jackknife over the units the case "
    "bootstrap resamples, and one campaign is one series of failures with "
    "no independent units to leave out; the parametric bootstrap simulates "
    "campaigns instead, and its interval is the percentile one (the "
    "jackknife of a simulation is not defined)"
)

#: Why a model without its failure times has no parametric bootstrap.
_NO_SIMULATION = (
    "it simulates the campaign again as it was run (to its last failure, "
    "or to the end of testing), and this model does not hold its failure "
    "times (it was built from its parameters or restored with from_dict "
    "/ from_json)",
    "method='lr' (the default) or method='wald', or refit it to the data",
)


def _log_falling(N: Any, n: int) -> Any:
    """``sum(log(N - i + 1) for i in 1..n)``, the log of ``N! / (N -
    n)!``."""
    # Summed term by term: a difference of two log-gammas loses the sum
    # for a large N (they are of order N log N, the sum of order n log N).
    N = np.asarray(N, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum(np.log(N[..., None] - np.arange(n)), axis=-1)


class _Campaign:
    """One campaign's sufficient statistics: ``n`` failures in a total
    test time ``T``, with ``K = sum((i - 1) x_i) + n x_c``, and the failure
    times themselves, where they are held."""

    def __init__(
        self, n: int, T: float, K: float, times: "np.ndarray | None" = None
    ) -> None:
        self.n, self.T, self.K = int(n), float(T), float(K)
        self.times = times

    def _sum(self) -> Fraction:
        """The exact sum of the failure times: ``K`` is ``n T`` less it."""
        assert self.times is not None
        return sum((Fraction(float(t)) for t in self.times), Fraction(0))

    def _close(self) -> bool:
        """Whether ``K / T`` is so near ``(n - 1) / 2`` that rounding could
        decide between them, or lose the best ``N``, which is then large."""
        off = self.K / self.T - (self.n - 1) / 2.0
        return self.times is not None and abs(off) < 1e-6 * self.n

    def exposure(self, N: Any) -> Any:
        """``sum((N - i + 1) x_i) + (N - n) x_c``: the fault-time tested
        if there were ``N`` faults."""
        return np.asarray(N, dtype=float) * self.T - self.K

    def log_likelihood(self, N: Any, phi: Any) -> Any:
        return (
            self.n * np.log(phi)
            + _log_falling(N, self.n)
            - phi * self.exposure(N)
        )

    def phi_given(self, N: Any) -> Any:
        """The rate that maximises the likelihood for ``N`` faults."""
        return self.n / self.exposure(N)

    def profile(self, N: Any) -> Any:
        """The log-likelihood at ``N`` faults, maximised over the rate."""
        return self.log_likelihood(N, self.phi_given(N))

    @property
    def limit(self) -> float:
        """The profile as ``N`` grows without bound: the log-likelihood
        of a constant rate ``n / T``."""
        return self.n * np.log(self.n / self.T) - self.n

    @property
    def finite(self) -> bool:
        """Whether the profile has its maximum at a finite ``N``: decided in
        fractions where it is close."""
        if self._close():
            return (self.n + 1) * Fraction(self.T) > 2 * self._sum()
        return self.K / self.T > (self.n - 1) / 2.0

    def best_N(self) -> int:
        """The whole number of faults with the greatest profile
        likelihood (the smaller of two that tie). The profile rises and
        then falls, so the first ``N`` whose successor is no better."""
        n = self.n

        def gain(N: float) -> float:
            # profile(N + 1) - profile(N), written as one difference
            return float(
                np.log((N + 1.0) / (N + 1.0 - n))
                - n * np.log1p(self.T / self.exposure(N))
            )

        if self._close():
            return self._best_exactly()
        if gain(float(n)) <= 0.0:
            return n
        lo, hi = float(n), float(2 * n + 1)
        while gain(hi) > 0.0:
            lo, hi = hi, 2.0 * hi
        while hi - lo > 1.0:
            mid = np.floor((lo + hi) / 2.0)
            if gain(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return int(hi)

    def _best_exactly(self) -> int:
        """:meth:`best_N` in whole numbers. The profile rises from ``N`` to
        ``N + 1`` where ``(N + 1) / (N + 1 - n)`` is above ``(1 + T / E)**n``,
        ``E`` the exposure at ``N``."""
        n, T, seen = self.n, Fraction(self.T), self._sum()

        def rises(N: int) -> bool:
            E = (N - n) * T + seen
            return (N + 1) * E**n > (N + 1 - n) * (E + T) ** n

        if not rises(n):
            return n
        lo, hi = n, 2 * n + 1
        while rises(hi):
            lo, hi = hi, 2 * hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if rises(mid) else (lo, mid)
        return hi


def _from_data(
    data: SurpyvalData, c: Any, model: str = "Jelinski-Moranda"
) -> tuple:
    """The times and censoring flags of a campaign given as a
    ``SurpyvalData`` without units; what ``model`` has no place for is
    refused, not dropped."""
    if c is not None:
        raise TypeError(
            "x is a SurpyvalData, which holds the data: leave out 'c' "
            "(or pass arrays rather than a SurpyvalData)."
        )
    refuse_what_no_recurrent_fit_takes(data)
    held = [
        (what, name)
        for what, name, has in (
            ("covariates", "covariates", data.Z is not None),
            ("event types", "event_types", data.e is not None),
            (
                "truncation",
                "truncation",
                bool(np.isfinite(data.tl).any() or np.isfinite(data.tr).any()),
            ),
        )
        if has
    ]
    if held:
        raise ValueError(
            f"The {model} model takes one campaign's failure times "
            "and the end of testing; the SurpyvalData holds "
            + " and ".join(what for what, _ in held)
            + ", which it has no place for. To fit without them, use "
            + "data.without("
            + ", ".join(repr(name) for _, name in held)
            + "). "
            + " ".join(
                who_takes(letter, "recurrent")
                for letter, has in (
                    ("Z", data.Z is not None),
                    ("e", data.e is not None),
                    ("tl", bool(np.isfinite(data.tl).any())),
                    ("tr", bool(np.isfinite(data.tr).any())),
                )
                if has
            )
        )
    x = np.asarray(data.x, dtype=float)
    if x.ndim != 1 or np.any(np.asarray(data.n) != 1):
        raise ValueError(
            f"The {model} model takes each failure's time: the "
            "SurpyvalData has interval rows or counts above 1. For "
            "failures counted in periods fit GoelOkumoto."
        )
    return x, np.asarray(data.c)


def _campaign(
    x: ArrayLike, c: ArrayLike | None, gaps: bool, least: int = 2
) -> tuple:
    """Read one campaign: ``(statistics, failure times, end of test)``."""
    values = numeric_array(x, "x")
    if values.ndim == 2 and values.shape[1] == 2:
        raise ValueError(
            "x holds pairs [left, right], failures counted in periods "
            "(c = 2), and this model takes each failure's own time. Fit "
            "GoelOkumoto to them, or another intensity model such as "
            "CrowAMSAA."
        )
    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "x must be one campaign's failure times (or, with gaps=True, "
            "its times between failures) as a flat array of at least one "
            "value; got shape {}".format(values.shape)
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(
            "x has {} missing or infinite value(s); the Jelinski-Moranda "
            "model needs every failure's time, in order. Remove the rows "
            "or supply the times.".format(int(np.sum(~np.isfinite(values))))
        )
    flags = np.zeros(values.size, dtype=int)
    if c is not None:
        flags = np.asarray(c)
        if flags.shape != values.shape:
            raise ValueError(
                "c must have one value for each value of x ({}); got "
                "{}".format(values.size, flags.size)
            )
        if not np.all(np.isin(flags, (0, 1))):
            raise ValueError(
                "c must be 0 (a failure) or 1 (the end of testing, with "
                "no failure then); got {}. The model takes each failure's "
                "time: for failures counted in periods (c=2) fit "
                "GoelOkumoto.".format(np.unique(flags).tolist())
            )
    if gaps:
        if np.any(values < 0):
            raise ValueError(
                "With gaps=True, x is the times between failures, which "
                "cannot be negative; got {}".format(values[values < 0][:5])
            )
        if np.any(flags[:-1] == 1):
            raise ValueError(
                "With gaps=True only the last value of x can be the end "
                "of testing (c=1): the time tested since the last "
                "failure."
            )
        times = np.cumsum(values)
    else:
        order = np.argsort(values, kind="stable")
        times, flags = values[order], flags[order]
        if np.any(times < 0):
            raise ValueError(
                "x is the failure times from the start of testing, which "
                "cannot be negative; got {}".format(times[times < 0][:5])
            )
    ended = flags == 1
    if ended.sum() > 1:
        raise ValueError(
            "c marks {} rows as the end of testing (c=1); one campaign "
            "has one end. Fit each campaign on its own.".format(
                int(ended.sum())
            )
        )
    failures = times[~ended]
    end = float(times[ended][0]) if ended.any() else None
    if end is not None and failures.size and end < failures[-1]:
        raise ValueError(
            "The end of testing (c=1) at {:g} is before the last failure "
            "at {:g}.".format(end, failures[-1])
        )
    n = failures.size
    if n < least:
        raise ValueError(
            "The Jelinski-Moranda model needs at "
            "least {} failure{}; the data have {}. Test for longer, or fit "
            "HPP (a constant rate).".format(least, "s" * (least > 1), n)
        )
    T = float(failures[-1]) if end is None else end
    if not T > 0:
        raise ValueError(
            "Every failure is at time 0, so there is no test time to "
            "estimate a rate from."
        )
    gap = np.diff(failures, prepend=0.0)
    K = float(np.sum(np.arange(n) * gap) + n * (T - failures[-1]))
    return _Campaign(n, T, K, failures), failures, T


@singleton_fitter
class JelinskiMoranda(FitterRepr):
    """
    The Jelinski-Moranda software reliability model: the software holds
    ``N`` faults, a whole number, and each is found at the same rate
    ``phi``, so the time between failure ``i - 1`` and failure ``i`` is
    exponential with rate ``phi (N - i + 1)``. Fitted to one test
    campaign's failure times it estimates ``N`` and ``phi``, and so the
    faults left, ``N - n``, and the failure rate now, ``phi (N - n)``.

    It is not a Poisson process: the rate steps down at each failure, and
    ``N`` is a whole number, estimated as one. Its likelihood is known to
    have no finite maximum for data that show no growth, and to say
    little about how large ``N`` may be even when it has one, so ``fit``
    refuses the first case and the bounds (by the likelihood ratio)
    report an unbounded ``N`` as ``inf``.

    ``JelinskiMoranda`` is an instance of this class; ``fit`` and
    ``from_params`` return a
    :class:`~surpyval.recurrent.JelinskiMorandaModel`.

    References
    ----------
    Jelinski, Z. and Moranda, P. B. (1972), "Software reliability
    research", in Statistical Computer Performance Evaluation (ed. W.
    Freiberger), Academic Press, 465-484.

    Littlewood, B. and Verrall, J. L. (1981), "Likelihood function of a
    debugging model for computer software reliability", IEEE Transactions
    on Reliability R-30(2), 145-148.

    Examples
    --------
    Twelve failures of a program under test, at these days:

    >>> from surpyval.recurrent import JelinskiMoranda
    >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
    >>> model = JelinskiMoranda.fit(x)
    >>> model.N, round(model.phi, 5)
    (15, 0.01511)
    >>> model.remaining_faults()
    3
    >>> model.remaining_faults_cb(alpha_ci=0.5)
    array([1., 8.])
    >>> model.remaining_faults_cb(alpha_ci=0.05)
    array([ 0., inf])
    """

    #: The ``repr`` (#614)
    fitter_kind = "fault-count model fitter"
    name = "Jelinski-Moranda"
    parameter_names = ["N", "phi"]

    @takes_unit
    @accepts_recurrent_surpyval_data
    def fit(
        self,
        x: ArrayLike,
        c: ArrayLike | None = None,
        *,
        gaps: bool = False,
    ) -> JelinskiMorandaModel:
        """
        Fit the model to one test campaign by maximum likelihood.

        Parameters
        ----------
        x : array_like
            The failure times, from the start of testing (in any order);
            or, with ``gaps=True``, the times between failures in the
            order they happened. At least one failure.
        c : array_like, optional
            0 for a failure and 1 for the end of testing: one ``c=1``
            row, at or after the last failure (with ``gaps=True`` the
            last value of ``x``, the time tested since the last
            failure). Without one the test is taken to end at the last
            failure. Default: every row a failure.
        gaps : bool, optional
            Whether ``x`` is the times between failures. Default False:
            the failure times. Keyword only.

        Returns
        -------
        JelinskiMorandaModel
            The fitted model.

        Raises
        ------
        ValueError
            Where the data show no reliability growth, so that the
            likelihood rises for ever as ``N`` grows and there is no
            estimate; the message gives the condition and says what to
            fit instead.

        Examples
        --------
        A campaign as times between failures, with 21 more days of
        testing after the twelfth failure and none found:

        >>> from surpyval.recurrent import JelinskiMoranda
        >>> gaps = [3, 5, 4, 8, 5, 8, 8, 6, 11, 12, 11, 18, 21]
        >>> model = JelinskiMoranda.fit(gaps, c=[0] * 12 + [1], gaps=True)
        >>> model.N, round(model.phi, 5)
        (12, 0.02414)
        """
        x = notation_as_data(x)
        if isinstance(x, SurpyvalData):
            x, c = _from_data(x, c)
        stats, failures, T = _campaign(x, c, gaps, least=1)
        if not stats.finite:
            raise _NoGrowth(_no_growth(stats, failures))
        N = stats.best_N()
        model = JelinskiMorandaModel()
        model.dist = self
        model.N = N
        model.phi = float(stats.phi_given(N))
        model.params = np.array([float(N), model.phi])
        model.n = stats.n
        model.T = T
        model.K = stats.K
        model.how = "MLE"
        # (the best whole number of faults, with the best rate for it)
        model.maximum, model.maximum_gap = "verified", 0.0
        model.x = failures
        # (the design: tested to a c = 1 row, or to the last failure)
        model._ended = c is not None and bool(np.any(np.asarray(c) == 1))
        return model

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str = "x",
        c_col: str | None = None,
        *,
        gaps: bool = False,
    ) -> JelinskiMorandaModel:
        """
        Fit the model to one campaign held in a ``pandas.DataFrame``.

        Parameters
        ----------
        df : pandas.DataFrame
            One row per failure (and one for the end of testing, if it
            is given).
        x_col : str, optional
            The column of failure times (or of times between failures,
            with ``gaps=True``). Default ``"x"``.
        c_col : str, optional
            The column of 0 (a failure) and 1 (the end of testing).
            Default None: every row a failure.
        gaps : bool, optional
            As for :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> df = pd.DataFrame({"day": [3, 8, 12, 20, 25, 33, 41, 47, 58]})
        >>> JelinskiMoranda.fit_from_df(df, x_col="day").N
        14
        """
        return fit_from_columns(self, locals())

    @takes_unit
    @accepts_recurrent_surpyval_data
    def fit_bayes(
        self,
        x: ArrayLike,
        c: ArrayLike | None = None,
        *,
        gaps: bool = False,
        priors: Any = None,
        method: str = "auto",
    ) -> Any:
        """
        Fit the model to one test campaign by Bayes' rule: priors on
        ``N`` and ``phi`` times the likelihood :meth:`fit` maximises.

        The data say little about how many faults there are in all, so
        the maximum-likelihood ``N`` often has an upper bound of ``inf``,
        or no value. With what is believed of ``N`` beforehand stated as a
        prior, the posterior answers in every case, data with no growth
        among them, and is exact: a sum over the whole numbers of faults,
        with the rate integrated at each.

        Parameters
        ----------
        x, c, gaps
            The campaign, as for :meth:`fit`.
        priors : dict
            ``{"N": ..., "phi": ...}``. **N needs a proper prior**, on any
            data: as ``N`` grows with ``phi`` falling the likelihood
            tends to a constant, so without one the posterior would have
            no finite mass, and the fit is refused. A density on ``N`` is
            read at the whole numbers (those of at least the failures
            found). ``phi`` given none is flat on its log, with which the
            posterior is proper.
        method : ('auto', 'grid'), str, optional
            Both are the exact posterior.

        Returns
        -------
        surpyval.recurrent.software.bayes.BayesianJelinskiMoranda
            With ``remaining_faults_cri``, ``remaining_faults_cdf``,
            ``next_failure_sf`` and its ``cri``, ``current_rate_cri``,
            ``param_cri``, ``waic``, ``loo`` and ``ppc``.

        Examples
        --------
        Between 12 and 40 faults, it was believed before the test:

        >>> import surpyval as sp
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> model = JelinskiMoranda.fit_bayes(
        ...     x, priors={"N": sp.prior.between(12, 40)})
        >>> model.remaining_faults(), model.remaining_faults_cri()
        (9, array([ 1., 30.]))
        """
        from surpyval.recurrent.software.bayes import fit_jelinski_moranda

        return fit_jelinski_moranda(
            x, c, gaps=gaps, priors=priors, method=method
        )

    @takes_unit
    def fit_bayes_from_df(
        self,
        df: Any,
        x_col: str = "x",
        c_col: str | None = None,
        *,
        gaps: bool = False,
        priors: Any = None,
        method: str = "auto",
    ) -> Any:
        """
        :meth:`fit_bayes` on one campaign held in a
        ``pandas.DataFrame``, the columns as for :meth:`fit_from_df`.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> df = pd.DataFrame({"day": [3, 8, 12, 20, 25, 33, 41, 47, 58]})
        >>> model = JelinskiMoranda.fit_bayes_from_df(
        ...     df, x_col="day", priors={"N": sp.prior.between(9, 30)})
        >>> model.n
        9
        """
        return fit_from_columns(self, locals(), "fit_bayes")

    @takes_unit
    def from_params(
        self, params: ArrayLike, n: int = 0
    ) -> JelinskiMorandaModel:
        """
        The model at given parameters, without data.

        Parameters
        ----------
        params : array_like
            ``[N, phi]``: the whole number of faults and the rate of
            each.
        n : int, optional
            The failures already found (and removed): the model then
            answers for the software as it is now. Default 0.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> model = JelinskiMoranda.from_params([20, 0.01], n=15)
        >>> model.remaining_faults(), round(model.current_rate(), 3)
        (5, 0.05)
        """
        values = np.asarray(params, dtype=float)
        if values.shape != (2,):
            raise ValueError(
                f"params must be [N, phi]; got shape {values.shape}"
            )
        N, phi = float(values[0]), float(values[1])
        if not (N >= 1 and N == np.floor(N) and np.isfinite(N)):
            raise ValueError(
                "N is the number of faults, a whole number of at least 1; "
                f"got {values[0]!r}"
            )
        if not (phi > 0 and np.isfinite(phi)):
            raise ValueError(
                f"phi is each fault's rate, which is positive; got {phi!r}"
            )
        if not (isinstance(n, (int, np.integer)) and 0 <= n <= N):
            raise ValueError(
                "n is the number of failures already found, a whole "
                f"number from 0 to N = {int(N)}; got {n!r}"
            )
        model = JelinskiMorandaModel()
        model.dist = self
        model.N = int(N)
        model.phi = phi
        model.params = np.array([N, phi])
        model.n = int(n)
        model.how = "from_params"
        return model


class _NoGrowth(ValueError):
    """The fit's refusal of data with no reliability growth: the
    likelihood rises for ever as ``N`` grows (``N`` runs off)."""


class _RunOff:
    """A parametric bootstrap refit whose ``N`` runs off (no growth in
    the simulated campaign): the refit has no value of any parameter, so
    every quantity is ``nan``, left out of each bound and counted, and a
    bound refused past half (DECISIONS, #1684 (b))."""

    def __init__(self, n: int) -> None:
        self.N = self.phi = np.nan
        self.params = np.array([np.nan, np.nan])
        self.n = int(n)


def _no_growth(stats: _Campaign, failures: np.ndarray) -> str:
    n, T = stats.n, stats.T
    return (
        "The data show no reliability growth that the Jelinski-Moranda "
        "model can fit: {which}, {mean:.6g}, is not "
        "earlier than (n + 1) T / (2 n) = {edge:.6g} (T = {T:.6g}, the "
        "test's length). The likelihood then keeps rising as the number "
        "of faults N grows without bound and each one's rate phi falls "
        "to 0, so N has no estimate. Fit HPP (a constant rate) or an "
        "NHPP growth model such as GoelOkumoto or CrowAMSAA and compare "
        "them with aic(); or test for longer, until the failures "
        "slow.".format(
            which=(
                "the one failure's time"
                if n == 1
                else f"the {n} failures' mean time"
            ),
            mean=float(np.mean(failures)),
            edge=(n + 1) * T / (2.0 * n),
            T=T,
        )
    )


@names_its_missing_bounds
class JelinskiMorandaModel(SerialisableMixin):
    """
    A fitted Jelinski-Moranda model: ``N`` faults in all, each found at
    the rate ``phi``, with ``n`` of them found so far.

    Attributes
    ----------
    N : int
        The estimated number of faults at the start of testing.
    phi : float
        The rate at which each fault causes failures.
    params : numpy.ndarray
        ``[N, phi]``.
    n : int
        The failures found (the data's, or ``from_params``'s ``n``).
    T : float
        The length of the test (a fitted model only).

    Bounds are by the likelihood ratio (``method="lr"``, the default):
    the values whose profile likelihood is within the chi-squared
    quantile of the maximum. The number of faults is a whole number, so
    its bounds are whole numbers, and an upper bound of ``inf`` says that
    the data do not rule out any number of faults, however large (a
    constant rate fits them nearly as well). ``method="wald"`` gives the
    delta method's (:meth:`covariance`), and
    ``method="parametric_bootstrap"`` the refits to campaigns simulated
    from the fit; one campaign has no case bootstrap.

    Examples
    --------
    >>> from surpyval.recurrent import JelinskiMoranda
    >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
    >>> model = JelinskiMoranda.fit(x)
    >>> model
    Jelinski-Moranda SurPyval Model
    ===============================
    Fitted by           : MLE
    Failures            : 12 in a test of 99
    Parameters          :
             N: 15
           phi: 0.015113350125944584
    Faults left         : 3
    Rate now            : 0.04534005037783375
    >>> model.param_cb("N", alpha_ci=0.5)
    array([13., 20.])
    >>> model.current_rate_cb(alpha_ci=0.5).round(4)
    array([0.0175, 0.0804])
    """

    #: What the fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``): a fit is the exact maximum over
    #: the whole numbers, so ``"verified"``; ``"not applicable"`` for a
    #: model built from its parameters.
    maximum: str = "not applicable"
    #: The most the log-likelihood can be below its maximum: 0 for a fit
    maximum_gap: "float | None" = None

    dist: Any
    N: int
    phi: float
    params: np.ndarray
    n: int
    how: str
    T: float
    K: float
    x: np.ndarray
    _ended: bool

    @property
    def parameter_names(self) -> list[str]:
        return ["N", "phi"]

    def __repr__(self) -> str:
        lines = [
            "Jelinski-Moranda SurPyval Model",
            "===============================",
            "Fitted by           : "
            + (
                "MLE" if self.how == "MLE" else "given parameters (not fitted)"
            ),
        ]
        if hasattr(self, "T"):
            lines.append(
                f"Failures            : {self.n} in a test of {self.T:g}"
            )
        else:
            lines.append(f"Failures            : {self.n}")
        lines += [
            "Parameters          :",
            f"{'N':>10}: {self.N}",
            f"{'phi':>10}: {self.phi}",
            f"Faults left         : {self.remaining_faults()}",
            f"Rate now            : {self.current_rate()}",
        ]
        return "\n".join(lines)

    # -- serialisation -------------------------------------------------

    _model_tag = "JelinskiMorandaModel"
    _model_kind = "a Jelinski-Moranda model"
    _dict_notes = """
        The parameters, the failures found, and for a fitted model the two
        statistics of the campaign that the likelihood (and so every
        bound) is a function of. The failure times are not stored.
    """
    _fields = (
        Field("params", get=lambda model: [float(model.N), float(model.phi)]),
        Field("n", INT),
        Field("how", default="from_params"),
        Maximum(),
        Field("test_time", FLOAT, attr="T", optional=True),
        Field("weighted_time", FLOAT, attr="K", optional=True),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> JelinskiMorandaModel:
        return JelinskiMoranda.from_params(
            values.pop("params"), n=values.pop("n")
        )

    # -- the fitted likelihood ------------------------------------------

    def _stats(self, what: str) -> _Campaign:
        if not hasattr(self, "T") or self.how != "MLE":
            raise ValueError(
                "{} needs the likelihood of a fitted model; this one was "
                "built from its parameters. Fit it with "
                "JelinskiMoranda.fit.".format(what)
            )
        return _Campaign(self.n, self.T, self.K)

    @property
    def log_likelihood(self) -> float:
        """The log-likelihood at the fitted parameters.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> round(JelinskiMoranda.fit(x).log_likelihood, 4)
        -36.1986
        """
        stats = self._stats("log_likelihood")
        return float(stats.log_likelihood(self.N, self.phi))

    def neg_ll(self) -> float:
        """The negative log-likelihood at the fitted parameters."""
        return -self.log_likelihood

    def aic(self) -> float:
        """Akaike's criterion, ``2 * 2 + 2 neg_ll()``, comparable with
        the ``aic()`` of an NHPP model fitted to the same failure times
        (the two likelihoods are densities of the same data)."""
        return 4.0 + 2.0 * self.neg_ll()

    def aic_c(self) -> float:
        """The small-sample AIC, with the failures as the sample size:
        ``aic() + 12 / (n - 3)`` (``nan`` with three failures or fewer,
        where it is undefined, as on every other model)."""
        from surpyval.univariate.information_criteria import corrected_aic

        return corrected_aic(self.aic(), 2, self.n)

    def bic(self) -> float:
        """The Bayesian criterion, ``2 log(n) + 2 neg_ll()``, with the
        failures as the sample size."""
        return 2.0 * float(np.log(self.n)) + 2.0 * self.neg_ll()

    def _parameter_bounds(self) -> list:
        """The range of each parameter (``N`` is also a whole number of
        at least the failures found)."""
        return [(0, None), (0, None)]

    def profile_likelihood(self, N: ArrayLike) -> np.ndarray:
        """
        The log-likelihood at each number of faults ``N``, maximised over
        ``phi``: the curve the estimate and the bounds on ``N`` are read
        from. ``inf`` gives its limit, a constant rate's log-likelihood.

        Parameters
        ----------
        N : array_like
            Whole numbers of faults, each at least the failures found
            (below that the data are impossible: ``-inf``).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> model = JelinskiMoranda.fit(x)
        >>> model.profile_likelihood([12, 15, 20, np.inf]).round(3)
        array([-36.697, -36.199, -36.39 , -37.323])
        """
        stats = self._stats("profile_likelihood")
        values = np.asarray(N, dtype=float)
        out = np.full(values.shape, -np.inf)
        far = values >= _FAR
        ok = (values >= self.n) & ~far
        out[far] = stats.limit
        out[ok] = stats.profile(values[ok])
        return out

    # -- the answers ------------------------------------------------------

    def remaining_faults(self) -> int:
        """The faults left in the software, ``N - n``."""
        return int(self.N - self.n)

    def current_rate(self) -> float:
        """The failure rate now, after the ``n`` failures found: ``phi
        (N - n)`` (0 when no fault is left)."""
        return float(self.phi * (self.N - self.n))

    def mtbf(self) -> float:
        """The mean time to the next failure, ``1 / current_rate()``
        (``inf`` when no fault is left)."""
        rate = self.current_rate()
        return float(np.inf) if rate == 0 else 1.0 / rate

    def next_failure_mean(self) -> float:
        """
        The mean time to the next failure, :math:`1 / (\\phi (N - n))`
        before the last fault is found, and ``inf`` after it (no fault
        left): :meth:`mtbf`, by the name the other models use.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> JelinskiMoranda.from_params([20, 0.01], n=15).next_failure_mean()
        20.0
        >>> JelinskiMoranda.from_params([20, 0.01], n=20).next_failure_mean()
        inf
        """
        return self.mtbf()

    def next_failure_mean_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`next_failure_mean`: :meth:`mtbf_cb`,
        by the name the other models use (its arguments and methods). A
        time is a life: the lower bound is the cautious one, and the upper
        bound is ``inf`` where no fault left is inside the bounds.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> model = JelinskiMoranda.fit(x)
        >>> model.next_failure_mean_cb(bound="lower").round(2)
        np.float64(6.78)
        """
        check_alpha_ci(alpha_ci)
        # (mtbf_cb, called from here, leaves the warning to its caller,
        # which refuses a wrong method or side first)
        self._check_method(method, "next_failure_mean_cb")
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        return self.mtbf_cb(
            alpha_ci,
            bound,
            method,
            n_boot=n_boot,
            random_state=random_state,
        )

    def next_failure(
        self,
        within: float | None = None,
        quantiles: ArrayLike = (0.1, 0.5, 0.9),
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> dict:
        """
        What the model says of the next failure, as plain data: the
        dictionary of ``ParametricRecurrenceModel.next_failure``'s units,
        for the one campaign. The time to the next failure is exponential
        at the rate :meth:`current_rate`, so each quantile is
        :math:`-\\log(1 - p)` times :meth:`mtbf`, and its bounds are those
        of :meth:`mtbf_cb` (``method``, ``'lr'`` by default), scaled.

        The bounds are two-sided by default (95%), each as ``[lower,
        upper]``. With ``bound="lower"`` the times are lower bounds and
        the chance of a failure within ``within`` an upper bound;
        ``"upper"`` gives the other side. The chance of no
        further failure is 1 once every fault is found, else 0.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> answer = JelinskiMoranda.fit(x).next_failure(
        ...     within=10.0, quantiles=[0.5], alpha_ci=0.1, bound="lower"
        ... )
        >>> round(answer["mean"], 2), round(answer["mean_bound"], 2)
        (22.06, 8.29)
        """
        check_alpha_ci(alpha_ci)
        self._check_method(method, "next_failure")
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        probs = np.atleast_1d(np.asarray(quantiles, dtype=float)).reshape(-1)
        outside = warn_outside_unit_interval(probs, "next_failure")
        probs = np.where(outside, np.nan, probs)
        mean = self.mtbf()
        cb = np.asarray(
            self.mtbf_cb(
                alpha_ci,
                bound,
                method,
                n_boot=n_boot,
                random_state=random_state,
            ),
            dtype=float,
        )
        with np.errstate(invalid="ignore"):
            level = -np.log1p(-probs)

        def plain(value: Any) -> Any:
            array = np.asarray(value, dtype=float)
            return array.tolist() if array.ndim else float(array)

        def time(m: Any, h: float) -> Any:
            # (a time of 0 asked of an infinite mean is 0)
            with np.errstate(invalid="ignore"):
                return np.where(h == 0, 0.0, h * np.asarray(m, dtype=float))

        out: dict[str, Any] = {}
        out["within"] = None if within is None else float(within)
        out["p_within"] = None
        out["p_within_bound"] = None
        if within is not None:
            ahead = float(within)
            with np.errstate(divide="ignore"):
                out["p_within"] = float(-np.expm1(-ahead / mean))
                # the chance falls as the mean rises: its sides swap
                chance = -np.expm1(-ahead / cb)
            out["p_within_bound"] = plain(
                chance[::-1] if chance.ndim else chance
            )
        out["quantiles"] = {
            float(p): float(time(mean, h)) for p, h in zip(probs, level)
        }
        out["quantile_bounds"] = {
            float(p): plain(time(cb, h)) for p, h in zip(probs, level)
        }
        out["mean"] = float(mean)
        out["mean_bound"] = plain(cb)
        out["p_no_further_failure"] = 1.0 if self.N == self.n else 0.0
        out["alpha_ci"] = float(alpha_ci)
        out["bound"] = bound
        out["method"] = method
        return out

    def next_failure_sf(self, x: ArrayLike) -> np.ndarray:
        """
        The chance that the software runs a further ``x`` without a
        failure: ``exp(-phi (N - n) x)``, the survival function of the
        time to the next failure (the name the NHPP models use).

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> model = JelinskiMoranda.from_params([20, 0.01], n=15)
        >>> model.next_failure_sf([0.0, 10.0]).round(4)
        array([1.    , 0.6065])
        """
        values = np.asarray(x, dtype=float)
        if np.any(values < 0):
            raise ValueError(
                "x is time ahead of now, so it cannot be negative; got "
                "{}".format(values[values < 0][:5])
            )
        rate = self.current_rate()
        # (no fault left: no failure, however long the time)
        if not rate:
            return np.where(np.isnan(values), np.nan, 1.0)
        return np.exp(-rate * values)

    def cif(self, x: ArrayLike) -> np.ndarray:
        """
        The expected number of failures by the test time ``x`` from the
        start, ``N (1 - exp(-phi x))`` (each fault is found by ``x`` with
        that chance): the same curve as a Goel-Okumoto process with ``a =
        N`` and ``b = phi``.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> JelinskiMoranda.from_params([20, 0.01]).cif([0, 50, 1e6])
        array([ 0.        ,  7.86938681, 20.        ])
        """
        x = numeric_array(x, "x")
        return -self.N * np.expm1(-self.phi * x)

    def iif(self, x: ArrayLike) -> np.ndarray:
        """
        The expected failure rate at the test time ``x`` from the start,
        ``N phi exp(-phi x)``: the slope of :meth:`cif`. (The rate after
        the failures actually found is :meth:`current_rate`.)

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> JelinskiMoranda.from_params([20, 0.01]).iif([0, 50]).round(4)
        array([0.2   , 0.1213])
        """
        x = numeric_array(x, "x")
        return self.N * self.phi * np.exp(-self.phi * x)

    # -- bounds -------------------------------------------------------------

    def _check_method(self, method: str, what: str) -> str:
        offered: tuple[str, ...] = ("lr", "wald")
        refusals: dict[str, Any] = {
            "bootstrap": _NO_BOOTSTRAP,
            "bca": (_NO_BCA, _NO_BOOTSTRAP[1]),
        }
        if self._can_simulate():
            offered += ("parametric_bootstrap",)
        else:
            # (the case bootstrap's refusal names only what this model has)
            refusals["bootstrap"] = (_NO_BOOTSTRAP[0], _NO_SIMULATION[1])
            refusals["bca"] = (_NO_BCA, _NO_SIMULATION[1])
            refusals["parametric_bootstrap"] = _NO_SIMULATION
        return check_bound_method(self, what, method, offered, **refusals)

    def _can_simulate(self) -> bool:
        return self.how == "MLE" and hasattr(self, "x")

    def _simulation(self) -> Any:
        """The parametric bootstrap's draw (Efron and Tibshirani 1993,
        section 6.5; Davison and Hinkley 1997, section 2.2): the campaign
        run again under the fitted model, ``N`` faults each found at the
        rate ``phi``, so the ``i``-th gap is exponential with rate
        ``phi (N - i + 1)`` (Jelinski and Moranda 1972). A campaign that
        ended at its last failure is run to the same number of failures;
        one tested to a ``c = 1`` row, to the same end of testing, where
        each of the ``N`` faults has been found, independently, at an
        exponential time of rate ``phi``: the count found is Binomial(``N``,
        ``1 - exp(-phi T)``) and its times are that many such times given
        that they fall before ``T``, in order. Each is refitted by
        :meth:`JelinskiMoranda.fit`. A simulated campaign with no
        reliability growth has no estimate of ``N`` (it runs off): its
        refit has no value of any quantity (:class:`_RunOff`), left out
        of each bound and counted, and past half a bound is refused, as
        the engine has any other run-off (#1684). One with fewer than 2
        failures cannot be fitted, and is left out and counted."""
        from surpyval._bootstrap import Simulation

        N, phi, n, T = int(self.N), float(self.phi), int(self.n), self.T
        timed = bool(getattr(self, "_ended", T > self.x[-1]))
        rates = phi * (N - np.arange(n, dtype=float))
        found = -np.expm1(-phi * T)

        def simulate(rng: np.random.Generator) -> tuple:
            if not timed:
                return np.cumsum(rng.exponential(size=n) / rates), None
            count = int(rng.binomial(N, found))
            times = np.sort(-np.log1p(-found * rng.uniform(size=count)) / phi)
            return np.append(times, T), np.r_[np.zeros(count), 1]

        def refit(data: tuple) -> Any:
            try:
                return JelinskiMoranda.fit(data[0], c=data[1])
            except _NoGrowth:
                return _RunOff(
                    int(np.sum(data[1] == 0)) if data[1] is not None else n
                )

        return Simulation(simulate, refit)

    def _parametric_bootstrap(
        self,
        g: Any,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        what: str,
    ) -> Any:
        """The parametric bootstrap's percentile bound(s) on ``g`` of the
        fit (``what``, its name in a refusal), from the refits to the
        campaigns :meth:`_simulation` draws: an array ``[lower, upper]``,
        or a number for one side."""
        from surpyval.recurrent.parametric._bounds import interval

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        out = interval(
            self._simulation(),
            lambda m: np.atleast_1d(np.asarray(g(m), dtype=float)),
            self,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            False,
            "method='lr'",
            why="a simulated campaign that shows no reliability growth, "
            "whose N has no estimate (it runs off)",
            names=[what],
        )
        out = np.asarray(out, dtype=float)[0]
        return out if bound == "two-sided" else float(out)

    def covariance(self) -> np.ndarray:
        """
        The covariance of ``[N, phi]``: the inverse of the observed
        information at the estimate, with ``N`` read as a real number in
        the log-likelihood (``log(N - i + 1)`` summed), as the delta method
        takes it:

        .. math::
            I = \\begin{pmatrix} \\sum_{i=1}^{n} (N - i + 1)^{-2} & T \\\\
            T & n / \\phi^2 \\end{pmatrix}.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> JelinskiMoranda.fit(x).covariance().round(6)
        array([[ 3.0513325e+01, -5.7500000e-02],
               [-5.7500000e-02,  1.2700000e-04]])
        """
        return self._covariance("covariance")

    def standard_errors(self) -> np.ndarray:
        """
        The standard errors of ``[N, phi]``: the square roots of the
        diagonal of :meth:`covariance`.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> JelinskiMoranda.fit(x).standard_errors().round(4)
        array([5.5239, 0.0113])
        """
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self._covariance("standard_errors")))

    def _covariance(self, what: str) -> np.ndarray:
        """:meth:`covariance`, for the method ``what`` (which a model with
        no data names in its refusal)."""
        stats = self._stats(what)
        left = self.N - np.arange(stats.n)
        info = np.array(
            [
                [float(np.sum(1.0 / left**2)), stats.T],
                [stats.T, stats.n / self.phi**2],
            ]
        )
        det = info[0, 0] * info[1, 1] - info[0, 1] ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array(
                [
                    [info[1, 1], -info[0, 1]],
                    [-info[1, 0], info[0, 0]],
                ]
            ) / float(det)

    def _wald(
        self,
        value: float,
        gradient: Any,
        lower: float,
        alpha_ci: float,
        bound: str,
        what: tuple[str, str],
    ) -> np.ndarray:
        """The delta-method bound(s) on the quantity ``what`` at ``value``,
        bounded below by ``lower``, with ``gradient`` its gradient in ``[N,
        phi]``: on the log scale of its distance above ``lower``, so the
        bounds stay above it (``nan`` with a warning where the estimate is
        on that edge, or the variance is not positive)."""
        from surpyval.utils.linalg import (
            wald_bound_on_support,
            wald_undefined,
            warn_wald_undefined,
        )

        method, quantity = what
        g = np.asarray(gradient, dtype=float)
        var = float(g @ self._covariance(method) @ g)
        reason = wald_undefined(value, var, lower, None)
        if reason is not None:
            warn_wald_undefined(
                quantity,
                reason,
                advice="method='lr' (the default) needs no variance",
            )
            return np.full(2 if bound == "two-sided" else 1, np.nan)
        return wald_bound_on_support(value, var, lower, None, alpha_ci, bound)

    def _wald_N(
        self, alpha_ci: float, bound: str, what: tuple[str, str]
    ) -> np.ndarray:
        """The delta-method bound(s) on ``N``: of the whole numbers ``N``
        takes, those inside the interval, as its likelihood-ratio set is
        the whole numbers inside the likelihood-ratio interval."""
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        N = float(self.N)
        out = self._wald(N, [1.0, 0.0], self.n, alpha_ci, bound, what)
        # Below the estimate up, above it down, to the whole numbers
        # inside (a one-sided bound at an alpha_ci above one half is on the
        # far side of the estimate)
        return np.where(out < N, np.ceil(out), np.floor(out))

    def _N_lr(self, alpha_ci: float, bound: str, what: str) -> Any:
        """The likelihood-ratio bound(s) on ``N``: the least and greatest
        whole numbers in its set (a one-sided bound at an ``alpha_ci``
        above one half is the other side's at ``1 - alpha_ci``, as every
        likelihood-ratio bound has it)."""
        from surpyval._likelihood_ratio.search import (
            critical_value,
            signed_side,
        )

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        self._stats(what)
        level, side = signed_side(alpha_ci, bound)
        pair = self._N_bounds(0.5 * critical_value(level, side))
        if bound == "two-sided":
            return np.array(pair, dtype=float)
        return float(pair[0] if side == "lower" else pair[1])

    def _N_bounds(self, drop: float) -> tuple[float, float]:
        """The least and greatest whole ``N`` whose profile likelihood is
        within ``drop`` of the maximum (the greatest ``inf`` where the
        limit is)."""
        # Each side has one crossing: the profile rises and then falls.
        # Its slope in N, sum(1 / (N - i)) - n T / (N T - K), is above 0
        # where N less the harmonic mean of the N - i (i from 0 to n - 1)
        # is above K / T, and that difference falls as N grows: the
        # harmonic mean's own slope is mean(a^2) / mean(a)^2 >= 1, a = 1 /
        # (N - i).
        stats = self._stats("A bound")
        floor = float(stats.profile(self.N)) - drop

        def inside(N: float) -> bool:
            return float(stats.profile(N)) >= floor

        lo, hi = float(self.n), float(self.N)
        if not inside(lo):
            while hi - lo > 1.0:  # lo outside, hi inside
                mid = np.floor((lo + hi) / 2.0)
                lo, hi = (lo, mid) if inside(mid) else (mid, hi)
            lower = hi
        else:
            lower = lo
        if stats.limit >= floor:
            return lower, np.inf
        lo, hi = float(self.N), float(2 * self.N + 1)
        while inside(hi):
            lo, hi = hi, 2.0 * hi
        while hi - lo > 1.0:  # lo inside, hi outside
            mid = np.floor((lo + hi) / 2.0)
            lo, hi = (mid, hi) if inside(mid) else (lo, mid)
        return lower, lo

    def _lr_hull(
        self, rate: bool, alpha_ci: float, bound: str, what: str
    ) -> Any:
        """The likelihood-ratio bound(s) on ``phi`` (``rate`` false) or on
        the rate now, ``phi (N - n)`` (``rate`` true).

        With ``N`` a whole number the likelihood-ratio set of either is
        the union over whole ``N`` of each ``N``'s set: the values at which
        the log-likelihood at that ``N`` is within half the chi-squared(1)
        quantile of the maximum (Cox and Hinkley 1974, section 9.3). In
        ``u``, the log of the quantity, each ``N``'s log-likelihood is
        ``n u - c exp(u) + d`` (``c = NT - K`` for ``phi``, ``(NT - K) /
        (N - n)`` for the rate), so its two crossings are closed form, on
        the two real branches of Lambert's W. Only the ``N`` whose own
        maximum is within the quantile, the whole numbers of
        :meth:`param_cb`'s bounds on ``N``, have any. Where those run to
        ``inf`` the union takes the limit of many faults too: ``phi``
        falls to 0, and the rate to that of a constant-rate process,
        ``n log r - r T``. At ``N = n`` the rate is exactly 0.

        The union need not be an interval (the profile over whole ``N`` is
        a sawtooth, and the rate's point 0 stands apart from its positive
        values), so its hull is returned: it is monotone in the level.

        Over a long run of ``N`` the hull's ends are found without taking
        every ``N`` (:meth:`_furthest_N`), as each has one turning point
        in ``N``. Where an end ``v(N)`` turns, the likelihood at ``v``
        does not change with ``N``, which is ``v = v*(N)`` with

        - ``v* = sum(1 / (N - i)) / T`` for ``phi`` (``i`` from 0 to ``n -
          1``), which falls as ``N`` grows;
        - ``v* = sum((n - i) (N - n) / (N - i)) / (n T - K)`` for the
          rate, which rises.

        The likelihood at ``v`` falls with ``N`` on one side of ``v*`` and
        rises on the other, so ``v(N)`` moves one way while it is on one
        side of ``v*`` and the other way after it crosses. Where they
        cross ``v`` is level and ``v*`` is not, so they cross one way
        only, and once: the upper end rises and then falls, and the lower
        end falls and then rises."""
        from surpyval._likelihood_ratio.search import (
            critical_value,
            signed_side,
        )

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        stats = self._stats(what)
        level, side = signed_side(alpha_ci, bound)
        crit = critical_value(level, side)
        floor = float(stats.profile(self.N)) - 0.5 * crit
        first, last = self._N_bounds(0.5 * crit)
        n = float(stats.n)
        zero = rate and first == n
        low = max(first, n + 1.0 if rate else n)
        # (where N is unbounded, to where the likelihood is the limit's)
        far = min(last, _FAR)

        def ends(N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return self._ends_given(N, rate, floor)

        pair = (np.inf, -np.inf)
        if low <= far:
            pair = (
                self._furthest_N(lambda N: ends(N)[0], low, far, -1.0),
                self._furthest_N(lambda N: ends(N)[1], low, far, 1.0),
            )
        if rate and not np.isfinite(last):
            # The constant rate: n log r - r T
            at = ends(np.array([np.inf]))
            pair = (min(pair[0], at[0][0]), max(pair[1], at[1][0]))
        if not np.isfinite(pair[1]):
            # Only the rate's point 0 (N = n) is in the set.
            pair = (0.0, 0.0)
        elif zero or (not rate and not np.isfinite(last)):
            pair = (0.0, pair[1])
        if bound == "two-sided":
            return np.array(pair)
        return pair[0] if side == "lower" else pair[1]

    def _ends_given(
        self, N: np.ndarray, rate: bool, floor: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The least and the greatest ``phi`` (or rate now, ``rate``) at
        which the log-likelihood with ``N`` faults is ``floor`` or more
        (``inf`` and ``-inf`` where it is at none), for each of ``N``; an
        infinite ``N`` is the constant rate."""
        from scipy.special import lambertw

        stats = self._stats("A bound")
        n = float(stats.n)
        limit = np.isinf(N)
        at = np.where(limit, n + 1.0, N)
        k = at - n if rate else np.ones_like(at)
        c = np.where(limit, stats.T, stats.exposure(at) / k)
        d = np.where(limit, 0.0, _log_falling(at, stats.n) - n * np.log(k))
        # n u - c e^u = h at v = e^u = -(n / c) W(-(c / n) exp(h / n))
        h = floor - d
        with np.errstate(over="ignore", under="ignore"):
            z = -np.exp(np.log(c / n) + h / n)
        # (N-hat is always in: its own maximum is the maximum, which the
        # comparison can miss by a rounding when crit is 0)
        inside = (n * np.log(n / c) - n + d >= floor) | (N == self.N)
        # At the branch point, -1/e (the N whose maximum is on the floor),
        # both crossings are that maximum, v = n / c (lambertw gives nan
        # there).
        peak = z <= -np.exp(-1.0)
        z = np.where(peak, -0.25, z)
        lows = np.where(peak, 1.0, -lambertw(z, 0).real) * n / c
        highs = np.where(peak, 1.0, -lambertw(z, -1).real) * n / c
        return (
            np.where(inside, lows, np.inf),
            np.where(inside, highs, -np.inf),
        )

    @staticmethod
    def _furthest_N(
        end: Callable[[np.ndarray], np.ndarray],
        low: float,
        high: float,
        sign: float,
    ) -> float:
        """The greatest (``sign`` 1) or least (-1) ``end(N)`` over the
        whole ``N`` from ``low`` to ``high``, for an ``end`` with one
        turning point in ``N``: the extreme is then between the
        neighbours of the most extreme of any points tried, and the
        stretch is narrowed to them until every ``N`` in it is taken."""
        while high - low >= _WHOLE:
            N = np.unique(np.round(np.geomspace(low, high, _WHOLE)))
            N[0], N[-1] = low, high
            k = int(np.argmax(sign * end(N)))
            low = float(N[max(k - 1, 0)])
            high = float(N[min(k + 1, N.size - 1)])
        return float(sign * np.max(sign * end(np.arange(low, high + 1.0))))

    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on ``N`` or ``phi``.

        Parameters
        ----------
        name : {'N', 'phi'}
            The parameter.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are an array ``[lower, upper]``; a one-sided
            bound a number.
        method : {'lr', 'wald', 'parametric_bootstrap'}, optional
            ``"lr"`` (the default), the likelihood ratio: the values whose
            profile likelihood is within the chi-squared(1) quantile of
            the maximum (Cox and Hinkley 1974, section 9.3). For ``N``,
            a whole number, the whole numbers that are. For ``phi`` the
            set is the union over whole ``N`` of each ``N``'s set, which
            need not be an interval: the bounds are its hull, which is
            monotone in the level.

            ``"wald"``, the delta method: the normal interval from the
            observed information (:meth:`covariance`, ``N`` read as a
            real number), on the log scale of ``N - n`` and of ``phi`` so
            the bounds stay in their ranges; for ``N`` the whole numbers
            inside the interval. Where every fault has been found (``N =
            n``, the edge of its range) ``N``'s is ``nan`` with a warning.
            The likelihood is far from quadratic in ``N``, so the Wald
            bound misstates it; compare it with ``"lr"``.

            ``"parametric_bootstrap"``: the percentile interval of the
            refits to campaigns simulated from the fit (Efron and
            Tibshirani 1993, section 6.5; Davison and Hinkley 1997,
            section 2.2), each run as the data's was (to its last
            failure, or to the end of testing) and refitted. It is
            conditional on the fitted model: its upper bound on ``N`` can
            be finite where the likelihood ratio's is ``inf``, as it
            reads the refits of campaigns simulated from that model. A
            simulated campaign that shows no growth has no estimate of
            ``N`` (it runs off): its refit has no value of any quantity,
            is left out and counted in one warning, and past half of the
            refits the bound is refused (``nan``) (DECISIONS, #1684).
            ``"bootstrap"`` (the case bootstrap) is refused: one campaign
            is one series of failures, with no independent units to
            resample.
        n_boot : int, optional
            Keyword only: the parametric bootstrap's refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            Keyword only: the parametric bootstrap's seed.

        Returns
        -------
        numpy.ndarray or float
            For ``N`` whole numbers, the likelihood ratio's upper one
            ``inf`` where the data do not bound the number of faults; for
            ``phi`` its lower one 0 where they do not bound it away from
            0 (the same case).

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> model = JelinskiMoranda.fit(x)
        >>> model.param_cb("N")
        array([12., inf])
        >>> model.param_cb("N", alpha_ci=0.25, bound="upper")
        20.0
        >>> model.param_cb("phi").round(5)
        array([0.     , 0.03788])
        >>> model.param_cb("phi", method="wald").round(5)
        array([0.0035 , 0.06532])

        On the NTDS data (Jelinski and Moranda 1972), 26 failures and
        ``N = 31``, the Wald bound on ``N`` is much narrower than the
        likelihood ratio's:

        >>> ntds = [9, 12, 11, 4, 7, 2, 5, 8, 5, 7, 1, 6, 1, 9, 4, 1, 3, 3,
        ...         6, 1, 11, 33, 7, 91, 2, 1]
        >>> model = JelinskiMoranda.fit(ntds, gaps=True)
        >>> model.param_cb("N", method="wald"), model.param_cb("N")
        (array([27., 68.]), array([26., 94.]))
        """
        check_option("name", name, ("N", "phi"))
        method = self._check_method(method, "param_cb")
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "parametric_bootstrap":
            return self._parametric_bootstrap(
                lambda m: m.N if name == "N" else m.phi,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                name,
            )
        if method == "wald":
            if name == "N":
                out = self._wald_N(alpha_ci, bound, ("param_cb", "N"))
                return self._sided_array(out, bound)
            check_option("bound", bound, BOUNDS)
            out = self._wald(
                self.phi, [0.0, 1.0], 0.0, alpha_ci, bound, ("param_cb", "phi")
            )
            return self._sided_array(out, bound)
        if name == "N":
            return self._N_lr(alpha_ci, bound, "param_cb")
        return self._lr_hull(False, alpha_ci, bound, "param_cb")

    @staticmethod
    def _sided_array(out: np.ndarray, bound: str) -> Any:
        """A Wald bound shaped as the likelihood-ratio ones: an array for
        two sides, a number for one."""
        return out if bound == "two-sided" else float(out[0])

    def remaining_faults_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on the faults left, ``N - n``: by the likelihood
        ratio or the delta method, the bounds on ``N`` less the failures
        found. By the parametric bootstrap, the percentile interval of
        each refit's own ``N - n``: a campaign tested to an end of
        testing finds a random number of failures, so this is not
        ``param_cb("N")`` less ``n`` there, and that bound on ``N`` (of
        refits to campaigns with fewer failures, some of them) can fall
        below the ``n`` found. The likelihood
        ratio's upper bound is ``inf`` where the data do not bound the
        number of faults. See :meth:`param_cb` for the arguments.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> JelinskiMoranda.fit(x).remaining_faults_cb()
        array([ 0., inf])
        """
        method = self._check_method(method, "remaining_faults_cb")
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "parametric_bootstrap":
            return self._parametric_bootstrap(
                lambda m: m.N - m.n,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                "the faults left",
            )
        if method == "wald":
            return self._sided_array(
                self._wald_N(
                    alpha_ci, bound, ("remaining_faults_cb", "the faults left")
                )
                - self.n,
                bound,
            )
        return self._N_lr(alpha_ci, bound, "remaining_faults_cb") - self.n

    def current_rate_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on the failure rate now, ``phi (N - n)``.

        By the likelihood ratio (the default): the rates whose likelihood
        at some whole number of faults (or at their limit, a constant
        rate) is within the chi-squared quantile of the maximum. That set
        is the union over ``N`` of each ``N``'s set, and need not be an
        interval, so the bounds are its hull, which is monotone in the
        level. The lower bound is 0 where ``N = n``, no fault left (a
        rate of exactly 0), is inside the bounds on ``N``. By the delta
        method (``"wald"``): on the log scale, from :meth:`covariance`;
        ``nan`` with a warning where every fault has been found, a rate
        of 0 on the edge of its range. See :meth:`param_cb` for the
        arguments.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> JelinskiMoranda.fit(x).current_rate_cb().round(4)
        array([0.    , 0.1709])

        On the NTDS data at ``alpha_ci=0.4`` the set is not an interval:
        it is the rates from 0.0162 to about 0.019 (at ``N = 28``) and,
        past a gap, from about 0.0209 to 0.0606 around the estimate,
        0.0347 (a brute force over every ``N`` finds the same). The hull
        is returned:

        >>> ntds = [9, 12, 11, 4, 7, 2, 5, 8, 5, 7, 1, 6, 1, 9, 4, 1, 3, 3,
        ...         6, 1, 11, 33, 7, 91, 2, 1]
        >>> JelinskiMoranda.fit(ntds, gaps=True).current_rate_cb(0.4).round(4)
        array([0.0162, 0.0606])
        """
        method = self._check_method(method, "current_rate_cb")
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "parametric_bootstrap":
            return self._parametric_bootstrap(
                lambda m: m.phi * (m.N - m.n),
                alpha_ci,
                bound,
                n_boot,
                random_state,
                "the failure rate now",
            )
        if method == "wald":
            what = ("current_rate_cb", "the failure rate now")
            return self._sided_array(
                self._rate_wald(alpha_ci, bound, what), bound
            )
        return self._lr_hull(True, alpha_ci, bound, "current_rate_cb")

    def _rate_wald(
        self, alpha_ci: float, bound: str, what: tuple[str, str]
    ) -> np.ndarray:
        """The delta-method bound(s) on the rate now, ``phi (N - n)``."""
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        left = float(self.N - self.n)
        return self._wald(
            self.phi * left, [self.phi, left], 0.0, alpha_ci, bound, what
        )

    @asks_a_bound
    def next_failure_sf_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_sf`, the chance of a
        further ``x`` without a failure: ``exp(-r x)`` at the bounds ``r``
        of :meth:`current_rate_cb` (by any method), the sides swapped, as
        the chance falls where the rate rises. The upper bound is 1 where
        no fault left is inside the bounds.

        Two-sided bounds put ``[lower, upper]`` on the last axis.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> model = JelinskiMoranda.fit(x)
        >>> model.next_failure_sf_cb([5.0, 20.0], bound="lower").round(3)
        array([0.478, 0.052])
        """
        check_alpha_ci(alpha_ci)
        method = self._check_method(method, "next_failure_sf_cb")
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        ahead = np.asarray(x, dtype=float)
        self.next_failure_sf(ahead)  # (refuses a time before now)
        swapped = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        what = ("next_failure_sf_cb", "the chance of no further failure")
        if method == "wald":
            rate = self._sided_array(
                self._rate_wald(alpha_ci, swapped, what), swapped
            )
        else:
            rate = self.current_rate_cb(
                alpha_ci,
                swapped,
                method,
                n_boot=n_boot,
                random_state=random_state,
            )
        ends = np.atleast_1d(np.asarray(rate, dtype=float))[::-1]
        with np.errstate(invalid="ignore"):
            out = np.exp(-ends * ahead[..., None])
        # (at x = 0 nothing has had time to fail)
        out = np.where(ahead[..., None] == 0, 1.0, out)
        return out if bound == "two-sided" else out[..., 0]

    def mtbf_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on the mean time to the next failure: the
        reciprocals of :meth:`current_rate_cb`'s (by any method), so a
        lower bound here is an upper bound on the rate, and the upper
        bound is ``inf`` where no fault left is inside the bounds.

        Examples
        --------
        >>> from surpyval.recurrent import JelinskiMoranda
        >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
        >>> JelinskiMoranda.fit(x).mtbf_cb(bound="lower").round(2)
        np.float64(6.78)
        """
        method = self._check_method(method, "mtbf_cb")
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "parametric_bootstrap":

            def mtbf(m: Any) -> float:
                rate = m.phi * (m.N - m.n)
                return np.inf if rate == 0 else 1.0 / rate

            return self._parametric_bootstrap(
                mtbf,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                "the mean time to the next failure",
            )
        opposite = {
            "two-sided": "two-sided",
            "lower": "upper",
            "upper": "lower",
        }
        check_option("bound", bound, BOUNDS)
        if method == "wald":
            what = ("mtbf_cb", "the mean time to the next failure")
            rate = self._rate_wald(alpha_ci, opposite[bound], what)
            if bound != "two-sided":
                rate = rate[0]
        else:
            rate = np.asarray(
                self.current_rate_cb(alpha_ci, opposite[bound], method),
                dtype=float,
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            out = 1.0 / rate
        return out[::-1] if bound == "two-sided" else out
