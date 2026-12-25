"""Sensitivity (go/no-go) tests: each unit is tried once at a stress (a
drop height, a firing voltage, a dose) and either responds (goes) or does
not, and the test estimates the distribution of the stress at which a
unit responds: its mean, its spread and the stress at which a given share
responds (the "all-fire" level at 0.999, say).

A unit responds when the stress reaches its threshold ``T``, so a
response at stress ``x`` says ``T <= x`` (left censored at ``x``) and no
response says ``T > x`` (right censored at ``x``). A probit fit is the
maximum-likelihood fit of a normal distribution to these thresholds, and a
logit fit that of a logistic one; on log stress, of a lognormal or
log-logistic. :func:`sensitivity_fit` returns that fitted model, with every
bound the model has.

Two sequential designs choose each stress from the results so far:

- **Up-and-down** (Dixon and Mood 1948, the "Bruceton" test of
  MIL-STD-331): a step down after a response, a step up after none
  (:func:`up_and_down_next_level`), analysed by Dixon and Mood's
  estimates (:func:`dixon_mood`) or by the fit.
- **Neyer's D-optimal test** (Neyer 1994): a search that brackets the
  thresholds from guesses of the range of the mean and of the spread, and
  then the stress that most increases the determinant of the fit's
  information (:func:`neyer_next_level`).

References
----------
Dixon, W. J. and Mood, A. M. (1948). A method for obtaining and analyzing
sensitivity data. *Journal of the American Statistical Association* 43,
109-126.

Neyer, B. T. (1994). A D-optimality-based sensitivity test.
*Technometrics* 36, 61-70.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, special, stats

from surpyval.test_planning._checks import check_positive
from surpyval.test_planning._serialise import dataclass_dict
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

# The distributions of the threshold stress each function takes, by name:
# whether it works on log stress, and its standard family.
_FAMILIES = {
    "Normal": (False, "normal"),
    "Logistic": (False, "logistic"),
    "LogNormal": (True, "normal"),
    "LogLogistic": (True, "logistic"),
}
_NAMES = "surpyval.Normal, Logistic, LogNormal or LogLogistic"


def _family(distribution: Any, allowed: tuple[str, ...]) -> tuple[bool, str]:
    """Whether ``distribution`` works on log stress, and its family."""
    name = getattr(distribution, "name", None)
    if name not in allowed:
        names = ", ".join(f"surpyval.{a}" for a in allowed)
        raise ValueError(
            f"distribution must be one of {names}, got {distribution!r}."
        )
    return _FAMILIES[name]


def _responses(
    stress: Any, response: Any, n: Any, log: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stresses (logs, for a log distribution), the responses as 0
    and 1, and the counts, checked."""
    x = np.asarray(stress, dtype=float).ravel()
    y = np.asarray(response).ravel()
    if x.size != y.size:
        raise ValueError(
            f"stress and response must have one entry per test, got "
            f"{x.size} stresses and {y.size} responses."
        )
    if not np.all(np.isfinite(x)):
        raise ValueError(
            "stress must be finite numbers; remove the tests with no stress."
        )
    if y.dtype == bool:
        y = y.astype(int)
    if y.size and not (
        np.issubdtype(y.dtype, np.number) and np.all((y == 0) | (y == 1))
    ):
        raise ValueError(
            "response must be 1 (or True) for a response (go) and 0 (or "
            f"False) for none (no-go), got {np.unique(y)!r}."
        )
    if n is None:
        counts = np.ones(x.size, dtype=int)
    else:
        counts = np.asarray(n).ravel()
        if counts.size != x.size or not (
            np.issubdtype(counts.dtype, np.number)
            and np.all(counts >= 1)
            and np.all(counts == np.round(counts))
        ):
            raise ValueError(
                "n must hold one whole number of at least 1 per stress "
                "(the units tested at it with that response)."
            )
        counts = counts.astype(int)
    if log:
        if np.any(x <= 0):
            raise ValueError(
                "stress must be positive for a distribution of log stress "
                "(LogNormal, LogLogistic); use Normal or Logistic for a "
                "stress that can be 0 or less."
            )
        x = np.log(x)
    return x, y.astype(int), counts


# --------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------


def _no_overlap(x: np.ndarray, y: np.ndarray, log: bool) -> str | None:
    """Why go/no-go data leave the fit no maximum, or None if they do
    not: both outcomes, and a response at a lower stress than some unit
    that did not respond."""
    show = np.exp if log else (lambda v: v)
    if not (y == 1).any() or not (y == 0).any():
        outcome = "responded" if (y == 1).all() else "did not respond"
        return (
            f"every unit {outcome}, so the data say nothing about where "
            "the responses start"
        )
    lowest_go = x[y == 1].min()
    highest_no_go = x[y == 0].max()
    if lowest_go > highest_no_go:
        return (
            f"every response (the lowest at {show(lowest_go):.6g}) is at a "
            f"higher stress than every unit that did not respond (the "
            f"highest at {show(highest_no_go):.6g}), so a spread ever "
            "closer to 0 explains the data ever better"
        )
    if lowest_go == highest_no_go:
        return (
            f"the responses and non-responses meet only at the stress "
            f"{show(lowest_go):.6g}, so a spread ever closer to 0 explains "
            "the data ever better"
        )
    return None


def _fit(
    x: np.ndarray, y: np.ndarray, n: np.ndarray, fitter: Any
) -> tuple[Any, str | None]:
    """``fitter`` fitted to the thresholds, or None, and why it has no
    finite maximum (None if it has one)."""
    c = np.where(y == 1, -1, 1)
    try:
        with ignoring_warnings():
            model = fitter.fit(x=x, c=c, n=n)
        if getattr(model, "maximum", "verified") != "no finite maximum":
            return model, None
    except NoFiniteMaximumError:
        pass
    # The stresses overlap here (``_no_overlap``), so what is left is a
    # mean stress of the responses no higher than the others'
    return None, (
        "the responses are not more frequent at the higher stresses "
        "(the fitted spread runs off to infinity): a share responding "
        "that does not rise with the stress, which no distribution of "
        "a threshold gives. Check that response is 1 for a response"
    )


#: Why a sensitivity fit refuses the case bootstrap's bounds (the
#: alternative, the Wald or likelihood-ratio bound, is named with it).
SEQUENTIAL = (
    "a sensitivity test may choose each stress from the responses before "
    "it (an up-and-down or Neyer test), and this fit cannot tell: then "
    "its units are not independent draws and a resample of them is not a "
    "run of the test, which the case bootstrap assumes; the likelihood "
    "does not depend on such a rule, so the likelihood-ratio and Wald "
    "bounds can be computed (their level is asymptotic)"
)


def sensitivity_fit(
    stress: Any,
    response: Any,
    n: Any = None,
    distribution: Any = None,
) -> Any:
    r"""Fit the distribution of the stress at which a unit responds to
    go/no-go data: the probit fit (``surpyval.Normal``, the default) or
    the logit fit (``surpyval.Logistic``), or either on log stress
    (``surpyval.LogNormal``, ``surpyval.LogLogistic``).

    A unit that responds at stress ``x`` has its threshold at or below
    ``x``, and one that does not, above it, so the fit is the
    distribution's maximum-likelihood fit to those left and right censored
    thresholds, and the returned model is that fitted distribution:
    ``ff(x)`` is the share of units that respond at stress ``x``,
    ``qf(p)`` the stress at which a share ``p`` respond, and its bounds
    are the model's own (``param_cb``, ``quantile_cb`` and ``cb``, by the
    Wald or the likelihood-ratio method; the likelihood-ratio bounds,
    ``method="lr"``, are the ones to use for the small samples of a
    sensitivity test, where the Wald bounds' quadratic approximation is
    poor). The bootstrap bounds are refused: a sensitivity test may
    choose each stress from the responses before it (the up-and-down
    test, Neyer's), and this fit cannot tell. Its units are then not
    independent draws, and a resample of them is not a run of the test,
    as the case bootstrap assumes. The likelihood does not depend on
    such a rule (it depends on the data only through the responses at the
    stresses tested), so the Wald and likelihood-ratio bounds can be
    computed; their level is asymptotic.

    A parametric bootstrap (each unit's response redrawn at its recorded
    stress from the fit, and refitted) is not offered either, because it
    errs on the unsafe side. The fitted spread is too small in a small
    test, and refits to data drawn from it repeat that. In simulations of
    28 to 100 units, at fixed stresses and up-and-down, its 95% interval
    held the stress at which 99.9% respond 86 to 92% of the time, and that
    stress lay above the upper bound in 8 to 14% of the tests, where 2.5%
    is meant; the likelihood-ratio interval held it 93.5 to 96% of the
    time. For go/no-go data at stresses fixed in advance, the distribution
    fitted to the censored thresholds directly, as above, has the case
    bootstrap.

    Parameters
    ----------
    stress : array like
        The stress each unit (or group of units, with ``n``) was tested
        at.
    response : array like
        1 (or True) where the unit responded (went), 0 (or False) where it
        did not.
    n : array like, optional
        The number of units tested at each stress with that response;
        one each by default.
    distribution : surpyval distribution, optional
        ``surpyval.Normal`` (the probit fit, the default),
        ``surpyval.Logistic`` (the logit fit), ``surpyval.LogNormal`` or
        ``surpyval.LogLogistic`` (the same on log stress).

    Returns
    -------
    model : Parametric
        The fitted distribution of the threshold stress.

    Raises
    ------
    ValueError
        When the data leave the fit no maximum: every unit gave the same
        result, or every response is at a higher stress than every unit
        that did not respond (no zone of mixed results), or responses are
        not more frequent at higher stresses. Test more units at stresses
        between the highest no-go and the lowest go
        (:func:`neyer_next_level` chooses them), or, for an up-and-down
        test, use :func:`dixon_mood`.

    Examples
    --------
    >>> import surpyval
    >>> from surpyval.test_planning import sensitivity_fit
    >>> stress = [5.5, 16.5, 11.0, 13.8, 10.1, 14.7, 10.4, 11.7, 9.7, 7.3,
    ...           7.8, 8.1, 12.2, 8.5, 11.8]
    >>> response = [0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1]
    >>> model = sensitivity_fit(stress, response)
    >>> model.params.round(3)
    array([10.223,  1.162])
    >>> model.qf(0.999).round(2)
    np.float64(13.81)
    >>> model.quantile_cb(0.999, method="lr").round(1)
    array([11.6, 22.2])
    """
    import surpyval

    if distribution is None:
        distribution = surpyval.Normal
    log, _ = _family(distribution, tuple(_FAMILIES))
    x, y, counts = _responses(stress, response, n, log)
    reason = _no_overlap(x, y, log)
    if reason is None:
        x_fit = np.exp(x) if log else x
        model, reason = _fit(x_fit, y, counts, distribution)
        if reason is None:
            model._bootstrap_refusal = SEQUENTIAL
            return model
    raise ValueError(
        f"The {distribution.name} fit of the threshold stress has no "
        f"maximum on these data: {reason}. Test more units at stresses "
        "between the highest no-go and the lowest go (neyer_next_level "
        "chooses them), or estimate an up-and-down test with dixon_mood."
    )


# --------------------------------------------------------------------------
# The up-and-down test
# --------------------------------------------------------------------------


def up_and_down_next_level(
    stress: Any,
    response: Any,
    start: float,
    step: float,
    distribution: Any = None,
) -> float:
    """The next stress of an up-and-down (Bruceton) test: ``start`` for
    the first unit, then one ``step`` below the last stress after a
    response and one ``step`` above it after none (Dixon and Mood 1948).

    The stresses then stay on the grid ``start + k * step`` and gather
    about the median threshold; a step near the spread of the thresholds
    is best (Dixon and Mood suggest one between half and twice the
    standard deviation). For a distribution of log stress
    (``surpyval.LogNormal``) the steps are equal on the log scale:
    ``step`` is in log units, and each stress is the last one times or
    divided by ``exp(step)``.

    Parameters
    ----------
    stress : array like
        The stresses tested so far, in order (empty for the first unit).
    response : array like
        1 (or True) where the unit responded, 0 (or False) where it did
        not.
    start : float
        The first stress: a guess of the median threshold.
    step : float
        The step between stresses (in log units for a log distribution).
    distribution : surpyval distribution, optional
        ``surpyval.Normal`` (the default: equal steps in stress) or
        ``surpyval.LogNormal`` (equal steps in log stress).

    Returns
    -------
    level : float
        The stress at which to test the next unit.

    Examples
    --------
    >>> from surpyval.test_planning import up_and_down_next_level
    >>> float(up_and_down_next_level([], [], start=3.6, step=0.2))
    3.6
    >>> float(up_and_down_next_level([3.6, 3.4], [1, 0], 3.6, 0.2))
    3.6
    >>> float(up_and_down_next_level([3.6, 3.4, 3.6], [1, 0, 0], 3.6, 0.2))
    3.8
    """
    import surpyval

    if distribution is None:
        distribution = surpyval.Normal
    log, _ = _family(distribution, ("Normal", "LogNormal"))
    step = check_positive(step, "step")
    if log:
        start = check_positive(start, "start")
    elif not np.isfinite(start):
        raise ValueError(f"start must be a finite number, got {start!r}.")
    x, y, _ = _responses(stress, response, None, log)
    if x.size == 0:
        return np.float64(start)
    level = x[-1] - step if y[-1] == 1 else x[-1] + step
    return np.float64(np.exp(level) if log else level)


@dataclass(frozen=True, repr=False)
class DixonMoodEstimate:
    r"""Dixon and Mood's estimates of the mean and standard deviation of
    the threshold stress from an up-and-down test, from
    :func:`dixon_mood`.

    The estimates use only the less frequent outcome (the responses or
    the non-responses). With its stresses numbered ``i = 0, 1, ...`` up
    the grid from the lowest at which it occurred, ``y0``, and ``n_i`` of
    it at stress ``i``, :math:`N = \sum n_i`, :math:`A = \sum i n_i` and
    :math:`B = \sum i^2 n_i`, and

    .. math::

        m = y_0 + d\left(\frac{A}{N} \pm \frac{1}{2}\right), \qquad
        s = 1.620\, d \left(\frac{NB - A^2}{N^2} + 0.029\right),

    with :math:`+` when the non-responses are used and :math:`-` for the
    responses. The formula for ``s`` holds when :math:`(NB - A^2)/N^2`
    is above 0.3 (a step no wider than about twice the standard
    deviation).

    Attributes
    ----------
    distribution : str
        ``"Normal"``, or ``"LogNormal"`` for estimates on log stress.
    mu : float
        The estimated mean threshold, ``m`` (of log stress for a
        LogNormal).
    sigma : float
        The estimated standard deviation of the thresholds, ``s``.
    outcome : str
        The outcome the estimates use: ``"response"`` or
        ``"non-response"``.
    y0 : float
        The lowest stress at which that outcome occurred (its log for a
        LogNormal).
    step : float
        The step ``d`` between stresses.
    N, A, B : int
        The sums of the outcome's counts above.
    spread : float
        :math:`(NB - A^2)/N^2`; below 0.3 ``s`` is unreliable.

    Examples
    --------
    >>> from surpyval.test_planning import dixon_mood
    >>> stress = [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0]
    >>> response = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
    >>> n = [1, 2, 1, 9, 2, 7, 10, 1, 7, 1]
    >>> dixon_mood(stress, response, n=n)
    Dixon-Mood Estimate
    ===================
    Distribution : Normal
    Outcome used : response (N = 20, A = 35, B = 77)
    Lowest level : 3.2, step 0.2
    Mean         : 3.45
    Std deviation: 0.264546
    """

    distribution: str
    mu: float
    sigma: float
    outcome: str
    y0: float
    step: float
    N: int
    A: int
    B: int
    spread: float

    @property
    def params(self) -> np.ndarray:
        """``[mu, sigma]``.

        Examples
        --------
        >>> from surpyval.test_planning import dixon_mood
        >>> stress = [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0]
        >>> response = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
        >>> n = [1, 2, 1, 9, 2, 7, 10, 1, 7, 1]
        >>> est = dixon_mood(stress, response, n=n)
        >>> est.params.round(3)
        array([3.45 , 0.265])
        """
        return np.array([self.mu, self.sigma])

    def qf(self, p: Any) -> Any:
        """The stress at which a share ``p`` of units respond,
        ``mu + z_p sigma`` (``exp`` of it for a LogNormal), from the
        estimates.

        Examples
        --------
        >>> from surpyval.test_planning import dixon_mood
        >>> stress = [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0]
        >>> response = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
        >>> n = [1, 2, 1, 9, 2, 7, 10, 1, 7, 1]
        >>> est = dixon_mood(stress, response, n=n)
        >>> est.qf([0.5, 0.999]).round(3)
        array([3.45 , 4.268])
        """
        z = stats.norm.ppf(np.asarray(p, dtype=float))
        value = self.mu + z * self.sigma
        return np.exp(value) if self.distribution == "LogNormal" else value

    def ff(self, x: Any) -> Any:
        """The share of units that respond at stress ``x``, from the
        estimates.

        Examples
        --------
        >>> from surpyval.test_planning import dixon_mood
        >>> stress = [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0]
        >>> response = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
        >>> n = [1, 2, 1, 9, 2, 7, 10, 1, 7, 1]
        >>> est = dixon_mood(stress, response, n=n)
        >>> est.ff(3.45).round(3)
        np.float64(0.5)
        """
        x = np.asarray(x, dtype=float)
        if self.distribution == "LogNormal":
            with np.errstate(divide="ignore"):
                x = np.log(x)
        return stats.norm.cdf((x - self.mu) / self.sigma)

    def quantile_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refused: Dixon and Mood's estimates have no bounds here.

        Their large-sample standard errors are read from charts in the
        paper, and are poor in the small samples of a sensitivity test.
        Bound the quantities with the maximum-likelihood fit of the same
        data, :func:`sensitivity_fit`, whose likelihood-ratio bounds
        (``quantile_cb(p, method="lr")``, ``param_cb``) hold in small
        samples.

        Examples
        --------
        >>> from surpyval.test_planning import dixon_mood
        >>> stress = [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0]
        >>> response = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
        >>> n = [1, 2, 1, 9, 2, 7, 10, 1, 7, 1]
        >>> est = dixon_mood(stress, response, n=n)
        >>> est.quantile_cb(0.5)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: Dixon and Mood's estimates have no confidence bounds ...
        """
        raise ValueError(
            "Dixon and Mood's estimates have no confidence bounds in "
            "SurPyval: their standard errors are read from the paper's "
            "charts and are poor in small samples. Fit the same data with "
            "sensitivity_fit(stress, response) and use its "
            "likelihood-ratio bounds, quantile_cb(p, method='lr') or "
            "param_cb(name, method='lr')."
        )

    def to_dict(self) -> dict:
        """The estimates as a dict of native Python values, strict JSON:
        every attribute, under ``"result": "DixonMoodEstimate"``.

        Examples
        --------
        >>> from surpyval.test_planning import dixon_mood
        >>> stress = [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0]
        >>> response = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
        >>> n = [1, 2, 1, 9, 2, 7, 10, 1, 7, 1]
        >>> est = dixon_mood(stress, response, n=n)
        >>> d = est.to_dict()
        >>> d["result"], d["outcome"], d["N"]
        ('DixonMoodEstimate', 'response', 20)
        """
        return dataclass_dict(self)

    def __repr__(self) -> str:
        header = "Dixon-Mood Estimate"
        return "\n".join(
            [
                header,
                "=" * len(header),
                f"Distribution : {self.distribution}",
                f"Outcome used : {self.outcome} (N = {self.N}, A = "
                f"{self.A}, B = {self.B})",
                f"Lowest level : {self.y0:.6g}, step {self.step:.6g}",
                f"Mean         : {self.mu:.6g}",
                f"Std deviation: {self.sigma:.6g}",
            ]
        )


def dixon_mood(
    stress: Any,
    response: Any,
    n: Any = None,
    step: float | None = None,
    distribution: Any = None,
) -> DixonMoodEstimate:
    r"""Dixon and Mood's (1948) estimates of the mean and standard
    deviation of the threshold stress from an up-and-down (Bruceton)
    test, the pencil-and-paper analysis of MIL-STD-331's Bruceton test.

    The estimates assume normally distributed thresholds (on log stress
    for ``surpyval.LogNormal``) and stresses on an evenly spaced grid, and
    use only the less frequent outcome (the non-responses when the two
    are equally frequent); see :class:`DixonMoodEstimate`. They have no
    bounds: bound the quantities with the likelihood-ratio bounds of
    :func:`sensitivity_fit` on the same data, which is also the better
    estimate where Dixon and Mood's approximation is poor (a warning says
    when).

    Parameters
    ----------
    stress : array like
        The stress each unit (or group of units, with ``n``) was tested
        at; the order does not matter.
    response : array like
        1 (or True) where the unit responded, 0 (or False) where it did
        not.
    n : array like, optional
        The number of units tested at each stress with that response;
        one each by default.
    step : float, optional
        The step between stresses (in log units for a LogNormal); by
        default the smallest gap between the stresses tested. Every
        stress must be a whole number of steps from the others.
    distribution : surpyval distribution, optional
        ``surpyval.Normal`` (the default) or ``surpyval.LogNormal``.

    Returns
    -------
    DixonMoodEstimate

    Warns
    -----
    UserWarning
        When :math:`(NB - A^2)/N^2` is below 0.3, where the formula for
        the standard deviation does not hold (the step is too wide for
        the spread).

    Examples
    --------
    The second test of the up-and-down method's well-known worked
    examples, with a step of 0.2:

    >>> from surpyval.test_planning import dixon_mood
    >>> stress = [3.8, 3.6, 3.6, 3.4, 3.4, 3.2]
    >>> response = [1, 1, 0, 1, 0, 0]
    >>> n = [2, 14, 2, 1, 13, 1]
    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     est = dixon_mood(stress, response, n=n)
    >>> est.outcome, est.N, est.A, round(est.mu, 4)
    ('non-response', 16, 17, 3.5125)

    Its ``(NB - A^2)/N^2`` is 0.18, so it warns that the standard
    deviation's formula does not hold there.
    """
    import surpyval

    if distribution is None:
        distribution = surpyval.Normal
    log, _ = _family(distribution, ("Normal", "LogNormal"))
    x, y, counts = _responses(stress, response, n, log)
    if not (y == 1).any() or not (y == 0).any():
        raise ValueError(
            "dixon_mood needs both responses and non-responses; every unit "
            "gave the same result. Continue the up-and-down test "
            "(up_and_down_next_level) until both occur."
        )
    levels = np.unique(x)
    if step is None:
        if levels.size < 2:
            raise ValueError(
                "Every unit was tested at one stress, so the step cannot "
                "be found from the data: give step=."
            )
        d = float(np.diff(levels).min())
    else:
        d = check_positive(step, "step")
    index = (x - levels[0]) / d
    scale = max(1.0, float(np.abs(index).max()))
    if np.any(np.abs(index - np.round(index)) > 1e-6 * scale):
        raise ValueError(
            f"The stresses are not on one grid with step {d:.6g}: Dixon "
            "and Mood's estimates need evenly spaced stresses. Give the "
            "test's step with step=, or fit the data with sensitivity_fit, "
            "which takes any stresses."
        )
    index = np.round(index).astype(int)
    responses = int(counts[y == 1].sum())
    non_responses = int(counts[y == 0].sum())
    use = 1 if responses < non_responses else 0
    i = index[y == use]
    w = counts[y == use]
    i0 = int(i.min())
    i = i - i0
    N = int(w.sum())
    A = int((i * w).sum())
    B = int((i * i * w).sum())
    spread = (N * B - A * A) / N**2
    y0 = float(levels[0] + i0 * d)
    sign = -0.5 if use == 1 else 0.5
    mu = y0 + d * (A / N + sign)
    sigma = 1.620 * d * (spread + 0.029)
    if spread < 0.3:
        warnings.warn(
            f"(NB - A^2)/N^2 = {spread:.3g} is below 0.3, where Dixon and "
            f"Mood's formula for the standard deviation does not hold (the "
            f"step, {d:.6g}, is wide for the spread of the thresholds), so "
            f"sigma = {sigma:.6g} is unreliable. Use sensitivity_fit on "
            "the same data, or a smaller step in the next test.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return DixonMoodEstimate(
        distribution=distribution.name,
        mu=float(mu),
        sigma=float(sigma),
        outcome="response" if use == 1 else "non-response",
        y0=y0,
        step=d,
        N=N,
        A=A,
        B=B,
        spread=float(spread),
    )


# --------------------------------------------------------------------------
# Neyer's D-optimal test
# --------------------------------------------------------------------------


def _weight(k: np.ndarray, family: str) -> np.ndarray:
    """The information weight ``f(k)^2 / (F(k) (1 - F(k)))`` of a test
    at the standardised stress ``k``."""
    if family == "normal":
        return np.exp(
            2.0 * stats.norm.logpdf(k)
            - special.log_ndtr(k)
            - special.log_ndtr(-k)
        )
    p = special.expit(k)
    return p * (1.0 - p)


def _information(
    x: np.ndarray, n: np.ndarray, mu: float, sigma: float, family: str
) -> np.ndarray:
    """The (scale-free) information matrix of tests at ``x`` about the
    location and scale, at ``mu`` and ``sigma``."""
    k = (x - mu) / sigma
    g = n * _weight(k, family)
    return np.array(
        [
            [g.sum(), (g * k).sum()],
            [(g * k).sum(), (g * k * k).sum()],
        ]
    )


def _d_optimal_k(b: np.ndarray, family: str) -> float:
    """The standardised stress ``k`` whose test most increases the
    determinant of the information ``b``: the maximum of
    ``G(k) (b11 k^2 - 2 b12 k + b22)``."""

    def gain(k: Any) -> Any:
        return _weight(np.asarray(k, dtype=float), family) * (
            b[0, 0] * k * k - 2.0 * b[0, 1] * k + b[1, 1]
        )

    grid = np.linspace(-10.0, 10.0, 4001)
    best = grid[int(np.argmax(gain(grid)))]
    h = grid[1] - grid[0]
    found = optimize.minimize_scalar(
        lambda k: -gain(k),
        bounds=(best - h, best + h),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(found.x)


@dataclass(frozen=True, repr=False)
class NeyerLevel:
    """The next stress of Neyer's D-optimal sensitivity test, and the rule
    that chose it, from :func:`neyer_next_level`.

    Attributes
    ----------
    level : float
        The stress at which to test the next unit.
    part : int
        The part of the test: 1, finding a response and a non-response
        and closing the gap between them; 2, making them overlap; 3, the
        D-optimal tests on the maximum-likelihood estimates.
    rule : str
        ``"start"`` (the middle of the guessed range of the mean),
        ``"up"`` (no response yet: a larger stress), ``"down"`` (every
        unit responded: a smaller stress), ``"bisect"`` (halfway between
        the lowest response and the highest non-response, while they are
        more than ``sigma_guess`` apart), ``"overlap"`` (the D-optimal
        stress for the gap's middle and ``sigma_guess``) or
        ``"D-optimal"`` (for the fit's estimates).
    mu, sigma : float or None
        The location and scale the D-optimal stress was found for (of
        log stress for a log distribution): the fit's estimates held
        within the range of the stresses tested (part 3), or the gap's
        middle and the spread guess (part 2); None in part 1.
    sigma_guess : float
        The spread guess the next part 2 step will use: the one given,
        times 0.8 for each part 2 test so far.

    Examples
    --------
    >>> from surpyval.test_planning import neyer_next_level
    >>> neyer_next_level([], [], mu_min=0.6, mu_max=1.4, sigma_guess=0.1)
    Neyer Test Level
    ================
    Next stress : 1
    Part        : 1 (start)
    Spread guess: 0.1
    """

    level: float
    part: int
    rule: str
    mu: float | None
    sigma: float | None
    sigma_guess: float

    def to_dict(self) -> dict:
        """The step as a dict of native Python values, strict JSON: every
        attribute, under ``"result": "NeyerLevel"``.

        Examples
        --------
        >>> from surpyval.test_planning import neyer_next_level
        >>> d = neyer_next_level([1.0], [0], 0.6, 1.4, 0.1).to_dict()
        >>> d["result"], d["rule"], round(d["level"], 6)
        ('NeyerLevel', 'up', 1.2)
        """
        return dataclass_dict(self)

    def __repr__(self) -> str:
        header = "Neyer Test Level"
        lines = [
            header,
            "=" * len(header),
            f"Next stress : {self.level:.6g}",
            f"Part        : {self.part} ({self.rule})",
        ]
        if self.mu is not None and self.sigma is not None:
            lines.append(
                f"Designed for: mu = {self.mu:.6g}, sigma = {self.sigma:.6g}"
            )
        lines.append(f"Spread guess: {self.sigma_guess:.6g}")
        return "\n".join(lines)


def neyer_next_level(
    stress: Any,
    response: Any,
    mu_min: float,
    mu_max: float,
    sigma_guess: float,
    n: Any = None,
    distribution: Any = None,
) -> NeyerLevel:
    r"""The next stress of Neyer's (1994) D-optimal sensitivity test,
    from the results so far.

    The test needs guesses of the range of the mean threshold,
    ``[mu_min, mu_max]``, and of its standard deviation, ``sigma_guess``,
    and runs in three parts:

    1. The first unit is tested at the middle of the range. Until a unit
       responds, the next stress is the largest of ``(mu_max +
       x_max) / 2``, ``x_max + 2 sigma_guess`` and ``2 x_max - x_min``
       (``x_min`` and ``x_max`` the lowest and highest stresses tested);
       until a unit does not respond, the smallest of ``(mu_min + x_min)
       / 2``, ``x_min - 2 sigma_guess`` and ``2 x_min - x_max``. Then,
       while the lowest response is more than ``sigma_guess`` above the
       highest non-response, the next stress is halfway between them.
    2. While they do not overlap, the next stress is the D-optimal one
       (below) for a mean at the gap's middle and a standard deviation of
       ``sigma_guess``, which is then multiplied by 0.8.
    3. Once a response lies below a non-response the maximum-likelihood
       estimates exist, and each stress is ``mu + k* sigma``, with
       ``mu`` the estimated mean held within the stresses tested and
       ``sigma`` the estimated standard deviation, at most their range.

    The D-optimal stress is the one whose test most increases the
    determinant of the information matrix about the mean and standard
    deviation, at ``mu`` and ``sigma``: with :math:`k_i = (x_i -
    \mu)/\sigma` and :math:`G(k) = f(k)^2/(F(k)(1 - F(k)))` for the
    standard normal (or logistic) :math:`f` and :math:`F`, the matrix
    :math:`S = \sum G(k_i) [1, k_i; k_i, k_i^2]`, and :math:`k^*`
    maximises :math:`G(k)(S_{11} k^2 - 2 S_{12} k + S_{22})`.

    The test is the same for any history: the rule each step took is
    found again from the results, so the function needs only the
    stresses and responses, in the order tested. Test at the stress
    returned or as near it as the equipment allows, and pass the stress
    actually used. A log distribution runs the test on log stress:
    ``mu_min`` and ``mu_max`` are stresses, ``sigma_guess`` is in log
    units, and the level is a stress. Analyse the finished test with
    :func:`sensitivity_fit`.

    Parameters
    ----------
    stress : array like
        The stresses tested so far, in order (empty for the first unit).
    response : array like
        1 (or True) where the unit responded, 0 (or False) where it did
        not.
    mu_min, mu_max : float
        The guessed range of the mean threshold, ``mu_min < mu_max``.
    sigma_guess : float
        The guessed standard deviation of the thresholds.
    n : array like, optional
        The number of units tested at each stress with that response;
        one each by default.
    distribution : surpyval distribution, optional
        ``surpyval.Normal`` (the default, as in Neyer's paper),
        ``surpyval.Logistic``, ``surpyval.LogNormal`` or
        ``surpyval.LogLogistic``.

    Returns
    -------
    NeyerLevel
        The next stress and the rule that chose it.

    Examples
    --------
    The test of Neyer's (1994) Table 1, with guesses 0.6 to 1.4 for the
    mean and 0.1 for the spread: ten units without a response, then a
    response, then a part 2 test.

    >>> from surpyval.test_planning import neyer_next_level
    >>> stress = [1.0, 1.2, 1.4, 1.8, 2.6, 4.2, 3.4, 3.8, 4.0, 4.1]
    >>> response = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    >>> step = neyer_next_level(stress, response, 0.6, 1.4, 0.1)
    >>> round(step.level, 4), step.part, step.rule
    (4.2806, 2, 'overlap')
    >>> step = neyer_next_level(stress + [4.28], response + [0],
    ...                         0.6, 1.4, 0.1)
    >>> round(step.level, 4), step.part, step.rule
    (4.5227, 3, 'D-optimal')
    """
    import surpyval

    if distribution is None:
        distribution = surpyval.Normal
    log, family = _family(distribution, tuple(_FAMILIES))
    sigma_guess = check_positive(sigma_guess, "sigma_guess")
    for name, value in (("mu_min", mu_min), ("mu_max", mu_max)):
        if not np.isfinite(value) or (log and value <= 0):
            kind = "a positive number" if log else "a finite number"
            raise ValueError(f"{name} must be {kind}, got {value!r}.")
    if not mu_min < mu_max:
        raise ValueError(
            f"mu_min must be below mu_max, got mu_min={mu_min!r} and "
            f"mu_max={mu_max!r}: give the range the mean is guessed to "
            "lie in."
        )
    lo, hi = (np.log(mu_min), np.log(mu_max)) if log else (mu_min, mu_max)
    x, y, counts = _responses(stress, response, n, log)
    fitter = surpyval.Normal if family == "normal" else surpyval.Logistic
    sg = sigma_guess
    step = None
    # Each earlier step's rule is found again from the results before it,
    # so that the spread guess has been reduced at each part 2 test.
    for size in range(x.size + 1):
        step, sg = _neyer_step(
            x[:size], y[:size], counts[:size], lo, hi, sg, family, fitter
        )
    assert step is not None
    level, part, rule, mu, sigma = step
    return NeyerLevel(
        level=float(np.exp(level) if log else level),
        part=part,
        rule=rule,
        mu=mu,
        sigma=sigma,
        sigma_guess=float(sg),
    )


def _neyer_step(
    x: np.ndarray,
    y: np.ndarray,
    n: np.ndarray,
    mu_min: float,
    mu_max: float,
    sg: float,
    family: str,
    fitter: Any,
) -> tuple[tuple[float, int, str, float | None, float | None], float]:
    """The next stress after the tests ``x``, ``y`` (on the scale the test
    runs on), its part, rule and the location and scale it was designed
    for, and the spread guess after it."""
    if x.size == 0:
        return ((mu_min + mu_max) / 2.0, 1, "start", None, None), sg
    x_lo, x_hi = float(x.min()), float(x.max())
    if not (y == 1).any():
        level = max((mu_max + x_hi) / 2.0, x_hi + 2.0 * sg, 2.0 * x_hi - x_lo)
        return (level, 1, "up", None, None), sg
    if not (y == 0).any():
        level = min((mu_min + x_lo) / 2.0, x_lo - 2.0 * sg, 2.0 * x_lo - x_hi)
        return (level, 1, "down", None, None), sg
    lowest_go = float(x[y == 1].min())
    highest_no_go = float(x[y == 0].max())
    gap = lowest_go - highest_no_go
    # A gap equal to the guess up to rounding is not larger than it.
    tol = 1e-12 * max(abs(lowest_go), abs(highest_no_go), sg)
    if gap - sg > tol:
        level = (lowest_go + highest_no_go) / 2.0
        return (level, 1, "bisect", None, None), sg
    if gap >= 0:
        mu = (lowest_go + highest_no_go) / 2.0
        sigma = sg
        part, rule, sg = 2, "overlap", 0.8 * sg
    else:
        model, reason = _fit(x, y, n, fitter)
        if reason is None:
            mu, sigma = (float(v) for v in model.params)
        else:
            # Responses no more frequent at higher stresses: the fit's
            # mean runs off below the stresses and its spread to infinity,
            # which the limits below hold at the lowest stress and the
            # range.
            mu, sigma = -np.inf, np.inf
        part, rule = 3, "D-optimal"
    mu = max(x_lo, min(mu, x_hi))
    if x_hi > x_lo:
        sigma = min(sigma, x_hi - x_lo)
    b = _information(x, n, mu, sigma, family)
    level = mu + _d_optimal_k(b, family) * sigma
    return (level, part, rule, float(mu), float(sigma)), sg
