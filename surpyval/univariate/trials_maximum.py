r"""Whether a regression on trials has reached the maximum of its
likelihood, or has none: both by proof.

The discrete-time models are regressions on trials, one per count at
risk, whose outcomes are survival and one cause of failure or several.
Under each link their log-likelihood is a concave function of the
coefficients (a sum over the rows of concave functions of linear
predictors: :mod:`~surpyval.univariate.binomial_regression` and
:mod:`~surpyval.univariate.competing_risks.regression.
_discrete_time_engine`), so one of two things can be shown.

**The fit is the maximum** (:func:`shortfall`). Let a row's linear
predictors move by at most :math:`\delta_r` for each standard error the
coefficients move, in any direction, and let the third derivative of its
log-likelihood along a line be at most :math:`c_r \delta_r` times the
size of the second. (:math:`c_r` is 1 for a logit; the functions
``*_sharpness`` give it for each link, with the proof.) With :math:`M =
\max_r c_r \delta_r` the curvature, 1 at the fit in these units, falls no
faster than :math:`e^{-Mt}` at ``t`` standard errors, and integrated
twice, from a slope of at most :math:`\lambda`,

.. math::
    \ell(t) - \ell(0) \le \lambda t - \frac{e^{-Mt} + Mt - 1}{M^2}.

:math:`c_r` depends on where the row is, so it is taken as large as it is
anywhere within :data:`REACH` standard errors, and the bound is used there
alone. It is below 0 at that distance, in every direction. A concave
function that has fallen goes on falling: there is a maximum, it is inside,
and it is no higher than the bound's own highest point.
(A row with a chance of failing within 1e-9 of 1 has a third derivative far
greater than its second, both next to nothing: it is bounded as it is, by
:math:`\varepsilon` over all such rows, and lowers the curvature by at most
:math:`\varepsilon t`, which is taken off the curvature at the fit.) (The
bound is that of ``utils.maximum_proof.log_sum_exp_shortfall``, for other
likelihoods than a sum of logs of sums of exponentials.)
It takes one second derivative,
whatever the number of coefficients: a free baseline has one for every
count.

**There is no maximum** (:func:`separation`, and :func:`run_off` with a
baseline that moves with the log of the count). A direction of the coefficients
along which no outcome seen grows less likely than another that was
possible on its row, and one grows more so: Albert and Anderson's (1984)
separation. Along it no row's likelihood falls and one rises, from any
starting point, so no coefficients are the best. A linear programme
suggests the direction, and it counts only once it is worked out again
and tried on every row in exact arithmetic.

References
----------
- Albert & Anderson (1984), "On the existence of maximum likelihood
  estimates in logistic regression models", Biometrika 71(1).
- Bach (2010), "Self-concordant analysis for logistic regression",
  Electronic Journal of Statistics 4.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.trial_newton import (
    mills,
    trial_curvature,
    trial_score,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN, inverse_root
from surpyval.utils.no_maximum import (
    reached,
    warn_no_maximum,
    warn_unverified,
)

__all__: list[str] = []

#: How far from the fit, in standard errors, the bound on the
#: log-likelihood is used.
REACH = 0.01
#: The least the curvature at the fit is taken to be, in standard errors,
#: where it is 1 but for the rounding of the information and its inverse.
_CURVATURE = 0.9
#: The ratio of a row's third derivative to its second above which the third
#: is bounded by itself, under the complementary log-log link.
_FAR_OUT = 20.0
#: The rounding allowed for in a slope or a second derivative summed over
#: trials, in units of the last place of a trial each.
_ROUNDING = 64.0 * float(np.finfo(float).eps)


# ---------------------------------------------------------------------------
# The rows' second derivatives, and how fast they change
# ---------------------------------------------------------------------------


def trial_sharpness(
    y: npt.NDArray, link: str, eta: npt.NDArray, by: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""The most that the third derivative of a row's log-likelihood in
    ``eta`` can be, over the size of the second, within ``by`` of ``eta``.
    Each is a sum over the row's failures and survivals of terms whose
    second derivatives have one sign, so it is at most the greater of the
    two terms' ratios. Under the complementary log-log link that is not
    used of rows far out: what is left of their third derivative beside it is
    the second array returned (:func:`_steep`).

    - *logit*: both terms have the second derivative :math:`-pq`, whose
      derivative is :math:`q - p` times itself: at most 1.
    - *cloglog*: a survival's is :math:`-s`, :math:`s = e^\eta`: 1. A
      failure's is :math:`-\phi A` (``failed_cloglog``), and as
      :math:`\phi' = -\phi A` in :math:`\eta` the ratio is :math:`s / A -
      A - \phi = s / A - s + 1 - 2 \phi`. Now :math:`\phi \le 1` gives
      :math:`A \le s`, and :math:`\phi + s / 2 = (s / 2) \coth(s / 2) \ge
      1` gives :math:`A \ge s / 2`, so it is between :math:`2 - s - 2 \phi
      \ge -s` and :math:`3 - s - 2 \phi \le 1`: at most
      :math:`\max(1, s)`.
    - *probit*: a failure's is :math:`-\lambda B`, :math:`\lambda = \varphi
      / \Phi` and :math:`B = \lambda + \eta`, whose ratio is :math:`(1 -
      \lambda B) / B - B`. :math:`B` is the mean, and :math:`1 - \lambda B`
      the variance, of the distance of a Normal cut off at :math:`\eta`
      from the cut. The distance has a log-concave density on the positive
      numbers, so its standard deviation is at most its mean: the ratio is
      between :math:`-B` and 0. :math:`B` rises with :math:`\eta`. A
      survival's is the same at :math:`-\eta`.
    """
    none = np.zeros_like(eta)
    if link == "logit":
        return np.ones_like(eta), none
    if link == "cloglog":
        most, rest = _steep(y, eta, by)
        return np.maximum(1.0, most), rest
    # (B is 0.8 at 0, and less below)
    ends = [np.maximum(eta + by, 0.0), np.maximum(by - eta, 0.0)]
    return np.maximum(1.0, np.maximum(*[mills(v) + v for v in ends])), none


def _steep(
    y: npt.NDArray, u: npt.NDArray, by: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""The failures' ratio ``s`` of :func:`trial_sharpness`, the
    complementary log-log link's, within ``by`` of ``u = log s``; and for the
    rows where ``s`` can be above :data:`_FAR_OUT`, 0 in its place and the
    most that ``s`` times their second derivative, :math:`y s \phi A`, can
    be. That is at most :math:`y s^3 / (e^s - 1)`, as :math:`A \le s`, which
    falls from :math:`s = 3` on."""
    most = np.where(y > 0, np.exp(np.clip(u + by, -700.0, 700.0)), 0.0)
    least = np.exp(np.clip(u - by, -700.0, 700.0))
    far = (most > _FAR_OUT) & (least > 3.0)
    with np.errstate(over="ignore", invalid="ignore"):
        # (from 700 on the exponential is out of a double's range)
        rest = np.where(least < 700.0, y * least**3 / np.expm1(least), 0.0)
        rest = np.where(least < 700.0, rest, y * 1e-290)
    return np.where(far, 0.0, most), np.where(far, rest, 0.0)


def causes_sharpness(
    y: npt.NDArray, link: str, u: npt.NDArray, by: npt.NDArray, causes: int
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""As :func:`trial_sharpness`, for rows whose failures have several
    ``causes``: over the size of the second derivative along a line, on which
    no cause's predictor moves faster than :math:`\delta`, and in units of it.
    ``y`` are the rows' failures, and ``u`` is the log of the sum of the
    exponentials of the causes' predictors, and moves by at most ``by``.

    - *logit*: a row is linear terms less ``m`` times the log of a sum of
      exponentials, survival's 1 among them. Its second derivative is a
      variance over the outcomes and the third their third central moment,
      at most the variance times the range: 2. On a count that every unit
      failed on the sum is over the causes, and the same holds.
    - *cloglog*: a survival is :math:`-\sum_j e^{\eta_j}`: 1. A failure is
      a linear term and :math:`h(u) = \log((1 - e^{-s}) / s)`, :math:`s =
      e^u`, with :math:`h' = \phi - 1` and :math:`h'' = -\phi A`
      (``failed_cloglog``). Along the line minus the second derivative
      is :math:`\phi A u'^2 + (1 - \phi) u''`, with :math:`u''` a variance
      among the causes, and the third is at most :math:`\max(1, s) |u'|
      \phi A u'^2 + 3 \phi A |u'| u'' + (1 - \phi) 2 \delta u''`. As
      :math:`\phi A \le 1 - \phi` (which is :math:`s \le 2 \sinh(s / 2)`)
      and :math:`|u'| \le \delta`, that is at most :math:`\max(5, s)`;
      with the first term on its own for the rows far out, 5.
    """
    if causes == 1:
        return trial_sharpness(y, link, u, by)
    if link == "logit":
        return np.full(u.shape, 2.0), np.zeros_like(u)
    most, rest = _steep(y, u, by)
    return np.maximum(5.0, most), rest


# ---------------------------------------------------------------------------
# The fit is the maximum
# ---------------------------------------------------------------------------


def shortfall(
    score: npt.NDArray,
    information: npt.NDArray,
    moves: Any,
    sharpness: Any,
    trials: npt.NDArray,
) -> "float | None":
    """The most that the log-likelihood of a regression on trials can be
    above its value at a fit, at any coefficients; ``None`` where it is not
    proven to have a maximum.

    Parameters
    ----------
    score, information : ndarray
        The gradient at the fit, and minus the second derivative there (the
        observed information).
    moves : callable
        ``moves(S)``: the most that a linear predictor of each row moves
        for a move of length 1 along the columns of ``S``.
    sharpness : callable
        ``sharpness(by)``: for each row the ratio of its third derivative
        to its second, where its predictors move by at most ``by``, and
        what the third can be beside that (:func:`trial_sharpness`).
    trials : ndarray
        How many trials each row has.

    Returns
    -------
    float or None

    Examples
    --------
    Three failures in ten trials, and the best chance, 0.3:

    >>> import numpy as np
    >>> from surpyval.univariate.trials_maximum import shortfall
    >>> eta = np.log(np.array([0.3 / 0.7]))
    >>> short = shortfall(
    ...     np.array([0.0]),
    ...     np.array([[10 * 0.3 * 0.7]]),
    ...     lambda S: np.abs(S[0]),
    ...     lambda by: (np.ones(1), np.zeros(1)),
    ...     np.array([10.0]),
    ... )
    >>> 0 <= short < 1e-20
    True
    """
    score = np.asarray(score, dtype=float)
    if score.size == 0:
        return 0.0
    if not (np.all(np.isfinite(score)) and np.all(np.isfinite(information))):
        return None
    with np.errstate(all="ignore"):
        S = inverse_root(information)
        if S is None or not np.all(np.isfinite(S)):
            return None
        off = S.T @ information @ S - np.eye(score.size)
        delta = np.asarray(moves(S), dtype=float)
        c, rest = sharpness(REACH * delta)
        M = float(np.max(c * delta, initial=0.0))
        far = float(np.max(delta, initial=0.0))
        rounding = _ROUNDING * float(np.sum(trials * np.maximum(c, 1.0)))
        slope = float(np.linalg.norm(S.T @ score)) + rounding * far
        level = float(np.linalg.norm(off)) + rounding * far**2
        # The curvature k falls no faster than k' = -M k - e, so it is at
        # least exp(-M t) - e t, and twice integrated the last is e t^3 / 6:
        # at most e REACH / 2 of the rest, where M REACH is at most 1
        beside = float(np.sum(rest * delta**3))
        level += 0.5 * beside * REACH
        if beside > 0 and M * REACH > 1.0:
            return None
    if not (np.isfinite(M) and M > 0 and level < 1.0 - _CURVATURE):
        return None
    # The bound at REACH, below 0: the function falls before it
    x = M * REACH
    fall = x + float(np.expm1(-x)) if x > 1e-4 else 0.5 * x**2 * (1 - x / 3)
    if not slope * REACH < _CURVATURE * fall / M**2:
        return None
    # and its highest point, at 1 - exp(-M t) = slope M / curvature
    ratio = slope / _CURVATURE
    y = ratio * M
    if y < 1e-3:
        # (the closed form loses its digits: 1/5 for the 1/6 of the
        # series' third term covers those left out)
        top = 0.5 * ratio**2 * (1.0 + y / 3.0 + y**2 / 5.0)
    elif y < 1.0:
        top = (y + (1.0 - y) * float(np.log1p(-y))) / M**2
    else:
        # (it is not reached within REACH)
        top = ratio * REACH
    return _CURVATURE * top


def binomial_shortfall(
    y: npt.NDArray,
    m: npt.NDArray,
    X: npt.NDArray,
    link: str,
    b: npt.NDArray,
) -> "float | None":
    """:func:`shortfall` of a binomial regression of ``y`` failures in
    ``m`` trials on the columns ``X``, at the coefficients ``b``."""
    eta = X @ b
    with np.errstate(all="ignore"):
        score = X.T @ trial_score(y, m, link, eta)
        W = trial_curvature(y, m, link, eta)
        information = X.T @ (W[:, None] * X)
    return shortfall(
        score,
        information,
        lambda S: np.linalg.norm(X @ S, axis=1),
        lambda by: trial_sharpness(y, link, eta, by),
        m,
    )


def state(
    gap: "float | None",
    score: npt.NDArray,
    covariance: npt.NDArray,
    separated: Callable[[], bool] = lambda: False,
) -> str:
    """What a fit has reached, for its ``maximum``: by proof, where its
    ``gap`` (:func:`shortfall`) is small enough; else ``"no finite
    maximum"`` where the outcomes look ``separated`` (data on which that is
    proven are refused, so this is for the log baselines of several causes,
    on which not every direction can be worked out in fractions); and else
    by whether the next step of the search promises less of a rise than
    :data:`PROVEN_WITHIN`."""
    if not is_proven(gap) and separated():
        return "no finite maximum"
    rise = 0.5 * float(score @ covariance @ score)
    return reached(bool(0.0 <= rise <= PROVEN_WITHIN), proven=is_proven(gap))


def warn_state(maximum: str, fit: str) -> None:
    """The warning of a ``fit`` that reached ``maximum``, if it needs one."""
    if maximum == "no finite maximum":
        warn_no_maximum(
            "the covariates, or a log baseline's slope, seem to separate the "
            "failures from the other outcomes, so that a coefficient runs "
            "off to infinity",
            "The estimates that ran off, their standard errors and Wald "
            "bounds are meaningless",
            "merge the levels that have no failures with others, or use "
            "baseline='constant'",
        )
    elif maximum == "unverified":
        warn_unverified(fit)


def is_proven(gap: "float | None") -> bool:
    """Whether ``gap`` proves the fit the maximum."""
    return gap is not None and gap <= PROVEN_WITHIN


# ---------------------------------------------------------------------------
# There is no maximum
# ---------------------------------------------------------------------------


def exact_columns(columns: npt.NDArray) -> npt.NDArray:
    """Covariates as fractions, each the decimal it was written as and each
    column less its middle value: with a baseline of its own the model is
    the same, and the linear programme keeps its digits (a calendar year,
    say)."""
    out = np.empty(columns.shape, dtype=object)
    for j in range(columns.shape[1]):
        values, where = np.unique(columns[:, j], return_inverse=True)
        whole = [Fraction(repr(float(v))) for v in values]
        middle = whole[len(whole) // 2] if whole else Fraction(0)
        own = np.empty(len(whole), dtype=object)
        own[:] = [v - middle for v in whole]
        out[:, j] = own[where.ravel()]
    return out


class Outcomes(NamedTuple):
    """The rows of a regression on trials, for :func:`separation`: one for
    each count and covariates that units were at risk with."""

    #: The number of each row's baseline: its count's, for a baseline with a
    #: value of its own on every count, and one number for a constant one.
    group: npt.NDArray
    #: Each row's covariates.
    Z: npt.NDArray
    #: ``(rows, outcomes)``: which outcomes were possible on the row, and
    #: which were seen. Survival is the first, and each cause one more.
    possible: npt.NDArray
    seen: npt.NDArray
    #: The columns of ``Z`` that each cause's predictor has.
    kept: list


def separation(rows: Outcomes) -> "list[npt.NDArray] | None":
    """Which covariates run off for each cause, along a direction that is
    proven in exact arithmetic to separate the outcomes; ``None`` where none
    is proven, which says nothing.

    Survival's linear predictor is 0 and cause ``j``'s ``a_j + g_j z``,
    with an ``a_j`` for every group. A direction ``(a, g)`` separates the
    outcomes if on every row those seen are the highest of those possible,
    ``a_p - a_o <= (g_o - g_p) z`` for ``o`` seen and ``p`` possible, and
    some row has one lower. For a given ``g`` these are bounds on
    differences within a group, which have a solution ``a`` exactly where
    no cycle of them adds up to less than 0. So the ``a`` need not be
    searched for, however many counts there are: the linear programme is
    over ``g`` alone, with the cycles that its last answer breaks added to
    it until none is broken.

    Examples
    --------
    Failures and survivals in the first group, survivals alone in the
    second, on one count:

    >>> import numpy as np
    >>> from surpyval.univariate.trials_maximum import Outcomes, separation
    >>> rows = Outcomes(
    ...     group=np.zeros(2, dtype=int),
    ...     Z=np.array([[0.0], [1.0]]),
    ...     possible=np.ones((2, 2), dtype=bool),
    ...     seen=np.array([[True, True], [True, False]]),
    ...     kept=[np.array([0])],
    ... )
    >>> [col.tolist() for col in separation(rows)]
    [[0]]
    """
    look = _Separation(rows)
    found = look.direction()
    if found is None:
        return None
    return look.by_cause(np.array([v != 0 for v in found]))


def separating_line(
    Z: npt.NDArray, up: npt.NDArray, down: npt.NDArray
) -> "tuple[float, npt.NDArray] | None":
    """``(a, g)``, not both 0, with ``a + g z`` at least 0 on the rows
    ``up`` of ``Z``, at most 0 on those ``down`` (0 on one that is both), and
    not 0 on them all, proven in exact arithmetic; ``None`` where none is.
    ``up`` and ``down`` each have a row.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.trials_maximum import separating_line
    >>> Z = np.array([[0.0], [0.0], [1.0]])
    >>> up, down = np.array([1, 0, 0]) > 0, np.array([0, 1, 1]) > 0
    >>> a, g = separating_line(Z, up, down)
    >>> a, g.tolist()
    (0.0, [-1.0])
    """
    rows = Outcomes(
        np.zeros(len(Z), dtype=int),
        Z,
        np.ones((len(Z), 2), dtype=bool),
        np.column_stack([down, up]),
        [np.arange(Z.shape[1])],
    )
    found = _Separation(rows).direction()
    if found is None:
        return None
    g = np.array([float(v) for v in found])
    height = Z @ g
    return 0.5 * float(-height[up].min() - height[down].max()), g


def separated_columns(
    y: npt.NDArray, m: npt.NDArray, Z: npt.NDArray, group: npt.NDArray
) -> "npt.NDArray | None":
    """The columns of ``Z`` whose coefficients run off (:func:`separation`)
    in a binomial regression of ``y`` failures in ``m`` trials with an
    intercept for each ``group``."""
    found = separation(
        Outcomes(
            group,
            Z,
            np.ones((y.size, 2), dtype=bool),
            np.column_stack([y < m, y > 0]),
            [np.arange(Z.shape[1])],
        )
    )
    return None if found is None else found[0]


class _Separation:
    """The search of :func:`separation`."""

    #: How often cycles are added before the search is given up.
    ROUNDS = 200

    def __init__(self, rows: Outcomes) -> None:
        self.rows = rows
        self.values, self.of = np.unique(rows.Z, axis=0, return_inverse=True)
        self.of = self.of.ravel()
        self.exact = exact_columns(self.values)
        self.near = self.exact.astype(float)
        sd = np.sqrt(np.mean(self.near**2, axis=0)) if len(self.near) else 1.0
        self.scale = np.where(sd > 0, sd, 1.0)
        _, self.group = np.unique(rows.group, return_inverse=True)
        self.groups = int(self.group.max(initial=-1)) + 1
        #: The cause and the column of each coefficient.
        self.places = [
            (j, int(col)) for j, own in enumerate(rows.kept) for col in own
        ]
        self.size = len(self.places)
        self.outcomes = rows.seen.shape[1]
        #: The cycles that a search has added.
        self.cuts: dict[tuple, None] = {}

    def direction(self) -> "list | None":
        """A ``g``, fractions, that separates the outcomes, with as few
        covariates in it as do; ``None`` where none is proven to."""
        P = self.size
        if P == 0:
            return None
        # One that separates them alone, and every other that does
        alone = [Fraction(0)] * P
        for j in range(P):
            for way in (Fraction(1), Fraction(-1)):
                g = [Fraction(0)] * P
                g[j] = way
                if self.proven(g):
                    alone[j] = way
        if any(alone):
            return alone
        use = np.ones(P, dtype=bool)
        found = self.search(use)
        if found is None:
            return None
        # Of several that do only together, those that are needed
        for j in range(P):
            use[j] = False
            without = self.search(use)
            if without is None:
                use[j] = True
            else:
                found = without
        return found

    def by_cause(self, moved: npt.NDArray) -> list[npt.NDArray]:
        out: list[list[int]] = [[] for _ in self.rows.kept]
        for (j, col), runs in zip(self.places, moved):
            if runs:
                out[j].append(col)
        return [np.array(own, dtype=int) for own in out]

    def _heights(self, g: Any, Z: npt.NDArray) -> npt.NDArray:
        """``g_o z`` for each distinct ``z`` and outcome ``o``."""
        out = np.zeros((len(Z), self.outcomes), dtype=Z.dtype)
        if Z.dtype == object:
            out[:] = Fraction(0)
        for (j, col), v in zip(self.places, g):
            if v:
                out[:, j + 1] = out[:, j + 1] + Z[:, col] * v
        return out

    def edges(self, g: Any, exact: bool) -> tuple:
        """For each group and pair of outcomes ``(o, p)`` the least of
        ``(g_o - g_p) z`` over its rows with ``o`` seen and ``p`` possible
        (infinite for none), the row that has it, and the greatest."""
        rows, many = self.rows, self.outcomes
        h = self._heights(g, self.exact if exact else self.near)
        kind: Any = object if exact else float
        least = np.full((self.groups, many, many), np.inf, dtype=kind)
        most = np.full((self.groups, many, many), -np.inf, dtype=kind)
        at = np.full((self.groups, many, many), -1)
        for o in range(many):
            for p in range(many):
                here = np.flatnonzero(rows.seen[:, o] & rows.possible[:, p])
                if o == p or here.size == 0:
                    continue
                # (compared by their ranks, which numbers of any kind have)
                value, rank = np.unique(h[:, o] - h[:, p], return_inverse=True)
                rank = rank.ravel()[self.of[here]]
                order = np.lexsort((rank, self.group[here]))
                own = self.group[here][order]
                first = np.flatnonzero(np.r_[True, own[1:] != own[:-1]])
                last = np.r_[first[1:], own.size] - 1
                least[own[first], o, p] = value[rank[order[first]]]
                most[own[first], o, p] = value[rank[order[last]]]
                at[own[first], o, p] = here[order[first]]
        return least, at, most

    def broken(self, least: npt.NDArray, slack: Any) -> list[tuple]:
        """A cycle of outcomes that adds up to less than ``slack`` in each
        group that has one: ``(group, outcomes in order)``. (Floyd and
        Warshall's shortest paths, group by group.)"""
        many = self.outcomes
        if many == 2:
            total = least[:, 0, 1] + least[:, 1, 0]
            return [(int(r), [0, 1]) for r in np.flatnonzero(total < slack)]
        d = least.copy()
        step = np.tile(np.arange(many), (self.groups, many, 1))
        out: dict[int, list[int]] = {}
        for via in range(many):
            for o in range(many):
                for p in range(many):
                    if o == via or p == via:
                        continue
                    total = d[:, o, via] + d[:, via, p]
                    if o == p:
                        for r in np.flatnonzero(total < slack).tolist():
                            if r not in out:
                                there = self._along(step[r], o, via)
                                back = self._along(step[r], via, o)
                                out[r] = there + back
                        continue
                    shorter = np.array(total < d[:, o, p], dtype=bool)
                    d[shorter, o, p] = total[shorter]
                    step[shorter, o, p] = step[shorter, o, via]
        return list(out.items())

    def _along(self, step: npt.NDArray, o: int, p: int) -> list[int]:
        """The outcomes on the way from ``o`` to ``p``, without ``p``."""
        out = [o]
        while step[o, p] != p and len(out) <= self.outcomes:
            o = int(step[o, p])
            out.append(o)
        return out

    def proven(self, g: list) -> bool:
        """Whether ``g``, fractions, separates the outcomes, exactly."""
        least, _, most = self.edges(g, True)
        if self.broken(least, 0):
            return False
        # Some row moves: with the least of the way back it is above 0
        for o in range(self.outcomes):
            for p in range(self.outcomes):
                has = np.array(most[:, o, p] > -np.inf, dtype=bool)
                has &= np.array(least[:, p, o] < np.inf, dtype=bool)
                if np.any(most[has, o, p] + least[has, p, o] > 0):
                    return True
        return False

    def cut(self, at: npt.NDArray, group: int, cycle: list) -> tuple:
        """The sum round the ``cycle`` as a linear function of ``g``."""
        out = [Fraction(0)] * self.size
        for o, p in zip(cycle, cycle[1:] + cycle[:1]):
            z = self.exact[self.of[at[group, o, p]]]
            for c, (j, col) in enumerate(self.places):
                out[c] += ((j + 1 == o) - (j + 1 == p)) * z[col]
        return tuple(out)

    def gain(self, exact: bool) -> npt.NDArray:
        """The slope in ``g`` of what a direction raises: the cycle of each
        two outcomes in each group, at the mean of its rows each way and
        not the least. It is above 0 for one that separates the outcomes,
        as no row is lower than the least and some is higher. ``exact``, in
        fractions: in doubles a rise of a hair can be lost."""
        rows, many = self.rows, self.outcomes
        kind: Any = object if exact else float
        zero: Any = Fraction(0) if exact else 0.0
        z = self.exact if exact else self.near
        out = np.full(self.size, zero, dtype=kind)
        for o in range(many):
            for p in range(many):
                here = rows.seen[:, o] & rows.possible[:, p]
                back = rows.seen[:, p] & rows.possible[:, o]
                if o == p or not (here.any() and back.any()):
                    continue
                size = np.bincount(self.group[here], minlength=self.groups)
                both = np.bincount(self.group[back], minlength=self.groups)
                use = here & ((size > 0) & (both > 0))[self.group]
                # the rows of each group with each distinct z
                at, many_at = np.unique(
                    np.column_stack([self.group[use], self.of[use]]),
                    axis=0,
                    return_counts=True,
                )
                if exact:
                    share = np.array(
                        [
                            Fraction(int(m), int(size[r]))
                            for m, r in zip(many_at, at[:, 0])
                        ],
                        dtype=object,
                    )
                else:
                    share = many_at / size[at[:, 0]]
                for c, (j, col) in enumerate(self.places):
                    sign = (j + 1 == o) - (j + 1 == p)
                    if sign and len(at):
                        out[c] += sign * np.sum(share * z[at[:, 1], col])
        return out

    def search(self, use: npt.NDArray) -> "list | None":
        """A ``g`` that separates the outcomes, proven, 0 but where
        ``use``; or ``None``, where there is none. The programme over the
        cycles met so far is solved in floating point; where that finds
        nothing, or nothing that holds exactly (rows a hair apart are within
        its tolerance), in fractions."""
        cuts = self.cuts
        if not cuts:
            _, at, _ = self.edges([0.0] * self.size, False)
            for o in range(self.outcomes):
                for p in range(o):
                    both = (at[:, o, p] >= 0) & (at[:, p, o] >= 0)
                    for r in np.flatnonzero(both).tolist():
                        cuts[self.cut(at, r, [o, p])] = None
        some = np.flatnonzero(use).tolist()
        for solve, exact in ((_near_best, False), (_exact_best, True)):
            gain = self.gain(exact)
            if not some or not np.any(gain[some]):
                continue
            for _ in range(self.ROUNDS):
                rows = [[cut[c] for c in some] for cut in cuts]
                rows = [row for row in rows if any(row)]
                scale = [self.scale[self.places[c][1]] for c in some]
                best = solve(gain[some], rows, np.array(scale))
                if best is None:
                    break
                g = [Fraction(0)] * self.size
                for c, v in zip(some, best):
                    g[c] = v
                least, at, _ = self.edges(g, True)
                size = len(cuts)
                for r, cycle in self.broken(least, 0):
                    cuts[self.cut(at, r, cycle)] = None
                if len(cuts) == size:
                    if self.proven(g):
                        return g
                    break
        return None


def _near_best(
    gain: npt.NDArray, rows: list, scale: npt.NDArray
) -> "list | None":
    """The ``g`` with the greatest ``gain`` for which no linear function of
    ``rows`` is below 0, from a linear programme in floating point: the
    fractions next to its answer that leave at 0 the rows it does."""
    from scipy.optimize import linprog

    gain = gain / scale
    A = np.array(rows, dtype=float).reshape(-1, gain.size) / scale
    A = A / np.linalg.norm(A, axis=1)[:, None]
    found = linprog(
        -gain / np.linalg.norm(gain),
        A_ub=-A if rows else None,
        b_ub=np.zeros(len(A)) if rows else None,
        bounds=[(-1.0, 1.0)] * gain.size,
        method="highs",
    )
    if found.status != 0 or not -found.fun > 1e-8:
        return None
    tight = np.flatnonzero(np.abs(A @ found.x) < 1e-7).tolist()
    return _held_to([rows[r] for r in tight], (found.x / scale).tolist())


def _exact_best(
    gain: npt.NDArray, rows: list, scale: npt.NDArray
) -> "list | None":
    """:func:`_near_best` with nothing rounded: the simplex method in
    fractions, by Bland's rule, which does not cycle. ``g`` is the
    difference of two vectors between 0 and 1 (over the ``scale``, a power
    of two next to it), and starts at 0, where every row holds."""
    size = gain.size
    unit = [Fraction(2) ** -round(float(np.log2(v))) for v in scale]
    signs = (1, -1)
    # a row for each constraint, "sum of the columns <= the last"
    table = [
        [-s * v * u for s in signs for v, u in zip(row, unit)] + [Fraction(0)]
        for row in rows
    ]
    for j in range(2 * size):
        bound = [Fraction(int(i == j)) for i in range(2 * size)]
        table.append([*bound, Fraction(1)])
    goal = [s * v * u for s in signs for v, u in zip(gain, unit)] + [
        Fraction(0)
    ]
    # the variable of each column, and of each row: 2 size on are slacks
    outside = list(range(2 * size))
    inside = list(range(2 * size, 2 * size + len(table)))
    while True:
        rising = [j for j in range(2 * size) if goal[j] > 0]
        if not rising:
            break
        j = min(rising, key=outside.__getitem__)
        i = min(
            (i for i, row in enumerate(table) if row[j] > 0),
            key=lambda i: (table[i][-1] / table[i][j], inside[i]),
        )
        pivot = table[i]
        over = 1 / pivot[j]
        pivot = [v * over for v in pivot]
        pivot[j] = over
        for k, row in enumerate(table):
            if k != i and row[j]:
                table[k] = _less(row, pivot, j)
        goal = _less(goal, pivot, j)
        table[i] = pivot
        outside[j], inside[i] = inside[i], outside[j]
    if goal[-1] == 0:
        return None
    at = [Fraction(0)] * (2 * size)
    for variable, row in zip(inside, table):
        if variable < 2 * size:
            at[variable] = row[-1]
    return [(at[j] - at[size + j]) * unit[j] for j in range(size)]


def _less(row: list, pivot: list, j: int) -> list:
    """``row`` with its column ``j`` changed for the variable of ``pivot``."""
    times = row[j]
    out = [v - times * w if w else v for v, w in zip(row, pivot)]
    out[j] = -times * pivot[j]
    return out


def _held_to(rows: list, near: list) -> list:
    """The numbers next to ``near`` at which every linear function of
    ``rows`` is exactly 0, as fractions."""
    size = max((abs(v) for v in near), default=0.0) or 1.0
    out = [Fraction(v / size).limit_denominator(10**6) for v in near]
    pivots: dict[int, list] = {}
    for row in rows:
        row = list(row)
        for j, pivot in pivots.items():
            if row[j]:
                times = row[j]
                row = [v - times * w for v, w in zip(row, pivot)]
        if not any(row):
            continue
        j = max(range(len(row)), key=lambda i: abs(row[i]))
        row = [v / row[j] for v in row]
        for i, pivot in pivots.items():
            if pivot[j]:
                times = pivot[j]
                pivots[i] = [v - times * w for v, w in zip(pivot, row)]
        pivots[j] = row
    for j, pivot in pivots.items():
        out[j] = -sum(
            (w * out[i] for i, w in enumerate(pivot) if i not in pivots),
            Fraction(0),
        )
    return out


def run_off(
    still: npt.NDArray,
    rises: npt.NDArray,
    logs: "tuple[bool, ...] | None" = None,
) -> "npt.NDArray | None":
    """Which coefficients (``True`` for each) run off along a direction
    that leaves every row of ``still`` where it is, moves none of ``rises``
    down and moves one up, proven in exact arithmetic; ``None`` where none
    is proven, which says nothing.

    Both have a column per coefficient, of fractions. A column of ``logs``
    is the log of the numbers given.

    Examples
    --------
    Two groups on one count: some of the first failed, none of the second.
    The second's coefficient runs off to minus infinity.

    >>> from fractions import Fraction
    >>> import numpy as np
    >>> from surpyval.univariate.trials_maximum import run_off
    >>> one, none = Fraction(1), Fraction(0)
    >>> run_off(
    ...     np.array([[one, none]], dtype=object),
    ...     np.array([[-one, -one]], dtype=object),
    ... ).tolist()
    [False, True]
    """
    from surpyval.utils.no_maximum_proof import (
        Model,
        raising_direction,
        rows_of,
    )

    if len(rises) == 0:
        return None
    fixed = _distinct(still)
    exact = np.vstack([fixed, _distinct(rises)])
    held = np.arange(len(exact)) < len(fixed)
    values = exact.astype(float)
    if logs is not None and any(logs):
        at = np.flatnonzero(logs)
        values[:, at] = np.log(values[:, at])
    # A row held still is an exact failure to that module, and one that may
    # not move down a unit found failed.
    rows = rows_of(
        np.where(held, 1.0, 0.0),
        np.ones(len(exact)),
        values,
        exact_Z=exact,
        logs=logs,
    )
    return raising_direction(
        Model(constant=False, spread=False), rows, spread=False
    )


def turned(
    rows: npt.NDArray, logs: "tuple[bool, ...] | None" = None
) -> npt.NDArray:
    """``rows`` of :func:`run_off` with their signs turned (a log's, by
    one over its number): those that may not move up, as rows that may not
    move down."""
    out = -rows
    for j in np.flatnonzero(logs or ()):
        out[:, j] = 1 / rows[:, j]
    return out


def _distinct(rows: npt.NDArray) -> npt.NDArray:
    """Each row once."""
    seen = dict.fromkeys(map(tuple, rows.tolist()))
    out = np.empty((len(seen), rows.shape[1]), dtype=object)
    for r, row in enumerate(seen):
        out[r] = row
    return out
