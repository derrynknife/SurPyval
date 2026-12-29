from typing import Any

import numpy.typing as npt

"""Base class for the discrete lifetime distributions.

The discrete/continuous distinction used to live in scattered per-class
conventions: each discrete distribution individually set
``supports_mpp = False``, and nothing structurally stopped a
continuous-only estimation method from being asked of a discrete model.
This class is now the single home for that distinction.

A discrete distribution here is one whose mass sits on integers: ``df``
is the probability mass function ``P(T = k)`` (not a density), ``hf`` is
the discrete hazard ``P(T = k) / R(k - 1)``, and the survival ``sf(k)``
is ``P(T > k)``. A unit that ran past 2 cycles runs until the third, so
between two counts ``sf``, ``ff`` and ``Hf`` hold steady at the count below
and ``df`` and ``hf`` are 0. Each distribution's formulas need only be right
at whole counts: ``ParametricFitter.__init_subclass__`` sees to the ages
between.
"""

from math import comb

import surpyval.utils.boxed_numpy as np

from .parametric_fitter import ParametricFitter


def eulerian_numbers(m: int) -> list[int]:
    r"""The Eulerian numbers :math:`A(m, i)`, :math:`i = 0, \dots, m - 1`.

    They give the raw moments of the Geometric (and, mixed over a Beta,
    of the Beta-Geometric) exactly: for :math:`T` Geometric on
    :math:`\{1, 2, \dots\}` with :math:`P(T = k) = p (1 - p)^{k - 1}`,

    .. math::
        E[T^{m}] = p^{-m} \sum_{i=0}^{m-1} A(m, i)\,(1 - p)^{i} .
    """
    return [
        sum(
            (-1) ** j * comb(m + 1, j) * (i + 1 - j) ** m for j in range(i + 1)
        )
        for i in range(m)
    ]


def stirling2_numbers(m: int) -> list[int]:
    r"""The Stirling numbers of the second kind :math:`S(m, j)`,
    :math:`j = 0, \dots, m`: :math:`E[X^{m}] = \sum_j S(m, j)\,
    E[(X)_{j}]` turns factorial moments :math:`E[X(X - 1)\cdots(X - j +
    1)]`, which the Poisson and Negative Binomial have in closed form,
    into raw moments."""
    row = [1]  # S(0, 0)
    for n in range(1, m + 1):
        row = [0] + [
            j * (row[j] if j < len(row) else 0) + row[j - 1]
            for j in range(1, n + 1)
        ]
    return row


class DiscreteParametricFitter(ParametricFitter):
    """A :class:`ParametricFitter` for distributions on the integers.

    Centralises what discreteness means for fitting:

    - ``discrete`` is ``True`` (``ParametricFitter`` declares ``False``),
      so callers can branch on the trait instead of keeping a list.
    - Nothing fails between two whole counts: ``sf``, ``ff`` and ``Hf`` of
      2.5 are those of 2, and ``df`` and ``hf`` are 0 there.
    - Probability plotting (``how="MPP"``) is rejected: it assumes a
      continuous, invertible CDF.
    - Maximum product of spacings (``how="MPS"``) is rejected: spacings
      are increments of a continuous CDF, and repeated integer
      observations make them degenerate.

    MLE, MSE (least squares against the nonparametric estimate, which is
    a step function anyway) and MOM (via each distribution's ``moment``)
    remain available.

    Examples
    --------
    The discrete distributions (``Poisson``, ``Geometric``, ``Binomial``
    ...) are instances of it:

    >>> import numpy as np
    >>> from surpyval import Poisson
    >>> from surpyval.univariate.parametric import DiscreteParametricFitter
    >>> isinstance(Poisson, DiscreteParametricFitter)
    True
    >>> x = np.array([0, 1, 1, 2, 2, 2, 3, 3, 4, 6])
    >>> model = Poisson.fit(x)
    >>> model.params.round(4)
    array([2.4])
    >>> model.sf([2]).round(4)
    array([0.4303])
    >>> model.sf([2, 2.5, 3]).round(4), model.df([2, 2.5]).round(4)
    (array([0.4303, 0.4303, 0.2213]), array([0.2613, 0.    ]))
    """

    discrete: bool = True
    _on_counts: bool = True
    fitter_kind = "discrete parametric fitter"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Kept as an instance attribute (not only the class trait) because
        # the shared ``_validate_fit_inputs`` reads it for every fitter.
        self.supports_mpp = False

    def log_df(self, x: npt.NDArray, *params: Any) -> Any:
        # On the integers the mass at k is the hazard there times the
        # survival to just before it:
        #
        #     P(T = k) = h(k) R(k - 1)
        #
        # ``ParametricFitter.log_df`` encodes the continuous identity
        # f = h R(x) instead, which is the same statement with R(k) in
        # place of R(k - 1) and so is wrong by a factor R(k)/R(k - 1) --
        # not a rounding difference. Binomial reached the continuous
        # version and returned values that drifted from 0.88 of the true
        # mass down to 0.15 across k = 1..7.
        #
        # Most discrete distributions here override this with the
        # closed-form log-pmf, which is better conditioned than any
        # identity assembled from hf and sf. This is the fallback for
        # those that do not.
        x_arr = np.asarray(x, dtype=float)
        # hf and log_sf come from the concrete distribution; the
        # base declares them for typing on OptimisedFitMixin only.
        hf = self.hf(x_arr, *params)
        return np.log(hf) + self.log_sf(x_arr - 1.0, *params)
