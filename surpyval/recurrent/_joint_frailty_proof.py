r"""Whether a joint frailty model has a best answer on its data, where every
unit is followed to its terminal event.

As the terminal shape ``k`` runs off with ``alpha``, the log of the terminal
age tells a log-normal frailty exactly. The likelihood tends to a limit: that
of log-normal terminal ages, times that of the recurrent events with the log
of the terminal age ``y`` as a covariate. Let :math:`\mu` be the expected
counts of that second fit. Next to the limit the log-likelihood differs from
it by a positive number over :math:`k^2` times

.. math:: \sum_g [(n_g - \mu_g)^2 - \mu_g] .

So where the counts differ more than Poisson counts about their regression on
``y`` some point is above the limit. The only other way out is a frailty of
the terminal event alone (``theta`` to 0 as ``alpha`` runs off). The
likelihood rises from there with a slope of
:math:`\sum (n_g - A_g) E[z | y_g]`, ``A`` the expected counts without the
covariate and ``z`` the standardised frailty, whose mean is monotone in ``y``.
That is not 0 where the partial sums of :math:`n_g - A_g`, in the order of
``y``, are never of both signs. Then there is a best answer. Nothing is said
otherwise, and no data are refused."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from surpyval.utils.frailty_proof import Gamma, Histories, Windows


def _expected(n: NDArray, ages: NDArray, X: NDArray, S: NDArray) -> Any:
    """The expected counts of the best power law whose rows, but for the
    shape's, are ``X``; ``None`` where there is none."""
    G = n.size
    h = Histories(
        S,
        n,
        Windows(
            np.full(G, -np.inf), ages, X, np.ones(G, dtype=int), np.arange(G)
        ),
    )
    phi = np.zeros(S.size)
    phi[1] = 1.0
    with np.errstate(all="ignore"):
        phi[0] = np.log(n.sum() / h.at(phi[None]).A.sum())
        found = Gamma(h).ceilings(phi[None], np.zeros(1))
        return None if found is None else h.at(found.phi).A[0]


def joint_has_maximum(model: Any) -> "tuple[bool | None, str]":
    """Whether the likelihood of a fitted ``JointFrailtyModel`` has a maximum
    on its data, and why: ``True``, or ``None`` where it is not known."""
    lik = getattr(model, "_lik", None)
    if lik is None:
        return None, "the model was restored without its data"
    units = lik.units
    if (
        lik.family != "lognormal"
        or lik.spline is not None
        or units.time_scale != "calendar"
        or np.asarray(lik.Z).size
        or np.any(units.entry > 0)
    ):
        return None, "nothing is proven of this kind of joint model"
    if not np.all(units.delta == 1):
        return None, "a unit's terminal event is not seen"
    y, n = np.log(units.end), units.n_events
    before = units.event_times < units.end[units.event_unit]
    if not (np.any(before) and np.ptp(y) > 0):
        return None, "no event before the end, or one end for every unit"
    last, spread = y.max(), y.std()
    ages, z = y - last, (y - y.mean()) / spread
    one, none = np.ones(y.size), np.zeros(y.size)
    S = np.array([n.sum(), np.sum(np.log(units.event_times) - last)])
    mu = _expected(n, ages, np.column_stack([one, none, z]), np.r_[S, n @ z])
    A = _expected(n, ages, np.column_stack([one, none]), S)
    if mu is None or A is None:
        return None, "the recurrent events alone may have no best fit"
    room = 1e-6 * max(1.0, float(n.sum()))
    if not np.sum((n - mu) ** 2 - mu) > room:
        return None, (
            "the counts differ no more than Poisson counts about their "
            "regression on the log of the terminal age: the terminal shape "
            "may run off with alpha"
        )
    # (units of the same age count as one)
    _, of = np.unique(y, return_inverse=True)
    part = np.cumsum(np.bincount(of, n - A))[:-1]
    if not (np.all(part > -room) or np.all(part < room)) or not np.any(
        np.abs(part) > room
    ):
        return None, "a frailty of the terminal event alone may be the best"
    return True, (
        "the counts differ more than Poisson counts about their regression "
        "on the log of the terminal age"
    )
