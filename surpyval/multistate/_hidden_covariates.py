r"""Covariates on the probabilities of the hidden Markov panel model
(:mod:`._hidden`): R ``msm``'s ``misccovariates`` and ``initcovariates``.

Each estimated probability has a logit against its reference (a
misclassification probability against its true state read correctly, an
initial probability against the first of the estimated states), and a
covariate acts on the logit:

.. math::

    \log\frac{e_{ro}(z)}{e_{rr}(z)} = \eta_{ro} + \gamma_{ro}^T z

so ``exp`` of a coefficient is the odds ratio of that reading against a
correct one per unit of the covariate. Which columns of ``Z`` act on
which logit is said pair by pair (or state by state).

:class:`Effects` holds one set of such coefficients: the logit and the
column each is for, and the centre and scale its column is searched on.
The softmax over each row's logits is :func:`softmax_rows`, scaled so
that no far logit overflows it (as :func:`._hidden._scaled_exp`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate.transitions import TransitionMatrix

#: How the coefficients of an initial probability are named: "<state>:
#: initial: <covariate>".
INITIAL = "initial"


def named_columns_of(given: Any, names: list, argument: str) -> tuple:
    """The columns of ``Z`` that ``given`` names (one, or a list, each a
    name or a position), in order, each once; refusals name
    ``argument``."""
    if isinstance(given, (str, int, np.integer)):
        given = [given]
    out = []
    for item in given:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            if not 0 <= int(item) < len(names):
                raise ValueError(
                    f"{argument} names column {item}, but Z has {len(names)} "
                    "column(s)."
                )
            out.append(int(item))
        elif item in names:
            out.append(names.index(item))
        else:
            raise ValueError(
                f"{argument} names {item!r}, which is not a covariate; the "
                f"covariates are {names!r}."
            )
    return tuple(sorted(set(out)))


def _checked_columns(given: Any, names: list, argument: str) -> tuple:
    """:func:`named_columns_of` for an argument that must name some."""
    if given is None or not (
        isinstance(given, (str, int, np.integer)) or hasattr(given, "__iter__")
    ):
        raise ValueError(
            f"{argument} takes covariates (names or column numbers of Z), "
            f"one or a list; got {given!r}."
        )
    out = named_columns_of(given, names, argument)
    if not out:
        raise ValueError(
            f"{argument} names no covariate: name at least one, or leave "
            "the entry out."
        )
    return out


@dataclass(frozen=True)
class Effects:
    """The coefficients of covariates on a set of logits.

    ``asked`` is what the fit was asked for: ``(key, columns)``, the key a
    pair ``(true, recorded)`` or a state, as state indices. The rest is
    one entry per estimated coefficient (none before :meth:`fitted_to`):
    the position of its logit among the estimated ones, its column of
    ``Z``, and the column's mean and standard deviation over the rows
    that inform it, on which it is searched."""

    asked: tuple = ()
    columns: tuple = ()  # the name of every column of Z
    on: npt.NDArray = field(default_factory=lambda: np.zeros(0, np.intp))
    col: npt.NDArray = field(default_factory=lambda: np.zeros(0, np.intp))
    mean: npt.NDArray = field(default_factory=lambda: np.zeros(0))
    sd: npt.NDArray = field(default_factory=lambda: np.zeros(0))

    @property
    def n(self) -> int:
        return int(self.on.size)

    def fitted_to(
        self, keys: list, Z: npt.NDArray, informs: Any
    ) -> tuple[Effects, dict]:
        """The coefficients that can be estimated for the logits ``keys``
        from the rows ``Z``, ``informs(key)`` the mask of those that say
        something of the logit ``key``; and the columns that cannot,
        ``{key: columns}`` (constant, or a combination of the others that
        act on the same logit, over those rows)."""
        from surpyval.univariate.regression._aliasing import aliased_columns

        asked = dict(self.asked)
        on, col, mean, sd, aliased = [], [], [], [], {}
        for k, key in enumerate(keys):
            cols = np.asarray(asked.get(key, ()), dtype=np.intp)
            if not cols.size:
                continue
            X = Z[informs(key)][:, cols]
            if X.shape[0] == 0:
                aliased[key] = cols
                continue
            centre = X.mean(axis=0)
            centred = X - centre
            out = aliased_columns(
                centred.T @ centred, X.shape[0], np.ptp(X, axis=0) == 0
            )
            if out.size:
                aliased[key] = cols[out]
            for c in np.setdiff1d(np.arange(cols.size), out):
                on.append(k)
                col.append(int(cols[c]))
                mean.append(float(centre[c]))
                sd.append(float(X[:, c].std()))
        return (
            replace(
                self,
                on=np.asarray(on, dtype=np.intp),
                col=np.asarray(col, dtype=np.intp),
                mean=np.asarray(mean, dtype=float),
                sd=np.asarray(sd, dtype=float),
            ),
            aliased,
        )

    def standardise(self, Z: npt.NDArray) -> npt.NDArray:
        """``(n, coefficients)``: each coefficient's own covariate, on its
        search scale, for the rows ``Z``."""
        return (np.asarray(Z, dtype=float)[:, self.col] - self.mean) / self.sd

    def logits(
        self, base: npt.NDArray, g: npt.NDArray, V: npt.NDArray
    ) -> npt.NDArray:
        """The logits of the rows ``V`` (:meth:`standardise`), one column
        each: ``base`` plus what the coefficients ``g`` add."""
        S = np.zeros((self.n, base.size))
        S[np.arange(self.n), self.on] = 1.0
        return base + (V * g) @ S

    def by_coefficient(self, d: npt.NDArray, V: npt.NDArray) -> npt.NDArray:
        """Derivatives ``d`` ``(n, logits, ...)`` by the logits, followed
        by those by the coefficients."""
        v = V.reshape(V.shape + (1,) * (d.ndim - 2))
        return np.concatenate([d, d[:, self.on] * v], axis=1)

    def betas(self, g: npt.NDArray, shape: tuple) -> npt.NDArray:
        """``(logits, columns)``: each coefficient per unit of its
        covariate, 0 where a covariate does not act and nan where its
        coefficient could not be estimated (``shape`` gives the logits'
        keys and the number of columns)."""
        keys, p = shape
        out = np.zeros((len(keys), p))
        for key, cols in self.asked:
            if key in keys:
                out[keys.index(key), list(cols)] = np.nan
        out[self.on, self.col] = g / self.sd
        return out

    def names(self, keys: list, tm: TransitionMatrix) -> list[str]:
        """The names of the coefficients, their logits being ``keys``."""
        return [
            f"{effect_label(tm, keys[k])}: {self.columns[j]}"
            for k, j in zip(self.on, self.col)
        ]

    def aliased(self, keys: list) -> list[tuple]:
        """The ``(key, column of Z)`` of each coefficient on one of the
        logits ``keys`` that was asked for and could not be estimated."""
        have = {(keys[k], int(j)) for k, j in zip(self.on, self.col)}
        return [
            (key, j)
            for key, cols in self.asked
            for j in cols
            if key in keys and (key, j) not in have
        ]

    # -- saving and loading --------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "asked": [
                [np.atleast_1d(key).tolist(), list(cols)]
                for key, cols in self.asked
            ],
            "on": self.on.tolist(),
            "col": self.col.tolist(),
            "mean": self.mean.tolist(),
            "sd": self.sd.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict | None, columns: list) -> Effects:
        if d is None:
            return cls()
        return cls(
            asked=tuple(
                (tuple(k) if len(k) > 1 else int(k[0]), tuple(cols))
                for k, cols in d["asked"]
            ),
            columns=tuple(columns),
            on=np.asarray(d["on"], dtype=np.intp),
            col=np.asarray(d["col"], dtype=np.intp),
            mean=np.asarray(d["mean"], dtype=float),
            sd=np.asarray(d["sd"], dtype=float),
        )


NO_EFFECTS = Effects()


def check_misclassification_covariates(
    given: Any, pairs: list, held: npt.NDArray, names: list, tm: Any
) -> Effects:
    """The ``misclassification_covariates`` of a fit: columns of ``Z``,
    which act on every estimated pair, or a dict ``{(true, recorded):
    columns}``."""
    argument = "misclassification_covariates"
    if given is None:
        return NO_EFFECTS
    free = [p for p, v in zip(pairs, held) if np.isnan(v)]
    if not free:
        raise ValueError(
            f"'{argument}' is given, but 'misclassification' holds every "
            "probability at a value: a covariate acts on an estimated "
            "probability only. Leave it out, or give None in place of a "
            "pair's value to estimate it."
        )
    if not isinstance(given, dict):
        cols = _checked_columns(given, names, f"'{argument}'")
        return Effects(tuple((p, cols) for p in free), tuple(names))
    if not given:
        raise ValueError(
            f"'{argument}' is an empty dict: leave it out for "
            "misclassification probabilities that are the same for every "
            "visit."
        )
    asked = {}
    for pair, columns in given.items():
        try:
            key = tuple(tm._index[st] for st in pair)
        except (KeyError, TypeError):
            key = ()
        states = tm.states
        known = [(states[r], states[o]) for r, o in pairs]
        if key not in pairs:
            raise ValueError(
                f"'{argument}' names {pair!r}, which is not a pair (true "
                "state, recorded state) of 'misclassification'; its pairs "
                f"are {known!r}."
            )
        if key not in free:
            raise ValueError(
                f"'{argument}' names {pair!r}, whose probability "
                "'misclassification' holds at a value: a covariate acts on "
                "an estimated probability only. Give None in place of the "
                "value to estimate it, or leave the pair out of "
                f"'{argument}'."
            )
        asked[key] = _checked_columns(
            columns, names, f"'{argument}'[{pair!r}]"
        )
    return Effects(tuple(asked.items()), tuple(names))


def check_initial_covariates(given: Any, names: list, tm: Any) -> Effects:
    """The ``initial_covariates`` of a fit: columns of ``Z``, which act on
    every estimated initial probability, or a dict ``{state: columns}``.
    Which states those are the data say (:func:`check_initial_states`)."""
    argument = "initial_covariates"
    if given is None:
        return NO_EFFECTS
    if not isinstance(given, dict):
        cols = _checked_columns(given, names, f"'{argument}'")
        every = tuple((r, cols) for r in range(tm.n_states))
        return Effects(every, tuple(names))
    if not given:
        raise ValueError(
            f"'{argument}' is an empty dict: leave it out for initial "
            "probabilities that are the same for every unit."
        )
    asked = {}
    for state, columns in given.items():
        try:
            key = tm._index[state]
        except (KeyError, TypeError):
            raise ValueError(
                f"'{argument}' names {state!r}, which is not a state: each "
                f"must be one of {list(tm.states)!r}."
            ) from None
        asked[key] = _checked_columns(
            columns, names, f"'{argument}'[{state!r}]"
        )
    return Effects(tuple(asked.items()), tuple(names))


def check_initial_states(given: Any, free: Any, tm: Any) -> None:
    """Refuse ``initial_covariates`` that name a state whose initial
    probability is not estimated on these data against another's:
    ``free`` are the states some unit's first row could be a reading of,
    the first of them the reference."""
    states = [tm.states[r] for r in free]
    if len(states) < 2:
        raise ValueError(
            "'initial_covariates' needs two states or more that a unit "
            f"could be in at its first visit; in these data only {states!r} "
            "can be, so there is no initial probability for a covariate to "
            "act on. Leave it out."
        )
    for state in given if isinstance(given, dict) else ():
        if state == states[0]:
            raise ValueError(
                f"'initial_covariates' names {state!r}, the state the other "
                "initial probabilities are taken against (the first that a "
                "unit could start in): its probability is what theirs "
                f"leave. Name one of {states[1:]!r}."
            )
        if state not in states:
            raise ValueError(
                f"'initial_covariates' names {state!r}, but no unit's first "
                "visit in these data can be a reading of it: its initial "
                f"probability is 0. Name one of {states[1:]!r}."
            )


def pair_label(tm: TransitionMatrix, key: Any) -> str:
    return f"{tm.states[key[0]]} recorded as {tm.states[key[1]]}"


def effect_label(tm: TransitionMatrix, key: Any) -> str:
    """The name of a logit in its coefficients' names: a pair's, or a
    state's."""
    if isinstance(key, tuple):
        return pair_label(tm, key)
    return f"{tm.states[key]}: {INITIAL}"


def softmax_rows(
    logits: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The softmax of each row's logits ``(n, m)`` and the reference's 0:
    ``p0`` ``(n,)`` the reference's share, ``p`` ``(n, m)`` the others',
    and ``dp`` ``(n, m, m)``, ``dp[:, b, a]`` the derivative of ``p[:,
    a]`` by logit ``b`` (that of ``p0`` by logit ``b`` is ``-p0 p_b``).

    Each row is scaled by its largest logit where that is far out, so
    that nothing overflows (``_scaled_exp``, #1940), and each share's
    distance from 1 is the sum of the other shares, so that a derivative
    keeps its digits where a share is all but 1."""
    from surpyval.multistate._hidden import _SCALE_FROM

    eta = np.asarray(logits, dtype=float)
    top = np.max(eta, axis=1, initial=0.0)
    m = np.where(top > _SCALE_FROM, top, 0.0)[:, None]
    # (d + err is eta - m exactly: Knuth's TwoSum)
    d = eta - m
    bp = d - eta
    err = (eta - (d - bp)) + (-m - bp)
    w = np.exp(d)
    w = w + w * err
    s = np.exp(-m[:, 0])
    total = s + w.sum(axis=1)
    p0, p = s / total, w / total[:, None]
    off = 1.0 - np.eye(eta.shape[1])
    dp = -(p[:, :, None] * p[:, None, :]) * off
    k = np.arange(eta.shape[1])
    dp[:, k, k] = p * (p0[:, None] + p @ off)
    return p0, p, dp
