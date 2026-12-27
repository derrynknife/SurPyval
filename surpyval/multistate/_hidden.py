r"""Misclassified states for the panel-data multi-state models: the
hidden Markov model of R ``msm``'s ``ematrix`` and ``initprobs``.

A unit's true state moves as the Markov model says, but a visit records
a state that may be wrong: a true state :math:`r` is recorded as
:math:`o` with the *misclassification probability* :math:`e_{ro}`, for
the pairs :math:`(r, o)` the user allows, and correctly with
:math:`e_{rr} = 1 - \sum_{o \ne r} e_{ro}`. The true state of a unit's
first visit is drawn from the *initial state probabilities*
:math:`\pi`.

This module holds the two probability vectors and their search scales
(:class:`Hidden`): each row of the misclassification matrix on the
multinomial-logit scale against its diagonal, :math:`\eta_{ro} =
\log(e_{ro} / e_{rr})`, a probability held at a given value taken out
of its row first; and the estimated initial probabilities on the
multinomial-logit scale against the first of them. Covariates can act on
the logits of both (:mod:`._hidden_covariates`). The likelihood (the
forward algorithm) is in :mod:`surpyval.multistate.panel`.
"""

from __future__ import annotations

import decimal
import math
import numbers
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate._hidden_covariates import (
    NO_EFFECTS,
    Effects,
    pair_label,
    softmax_rows,
)
from surpyval.multistate.transitions import TransitionMatrix


def held_slack(m: int) -> float:
    """How far from exact a sum of ``m`` held probabilities, or what
    they leave of 1, can be from rounding alone.

    Each of the ``m`` additions (or subtractions from 1) of numbers in
    [0, 1] rounds by at most half a machine epsilon of a result no
    larger than 1, so the total is off by under ``m * eps / 2``; twice
    that is the slack. 0.7 + 0.2 + 0.1 leaves 2.8e-17 of 1 (an eighth
    of an epsilon), 0.3 + 0.2 + 0.5 leaves -5.6e-17. Both the check of
    the held probabilities and the emission matrix use it, so a row
    whose held probabilities sum to 1 is full in both."""
    return max(int(m), 1) * float(np.finfo(float).eps)


def held_rest(values: Any) -> tuple[float, float]:
    """What the held probabilities ``values`` of one true state leave of
    1, computed once for every use: ``(rest, raw)``, ``raw`` being
    ``1 - fsum(values)`` and ``rest`` the same with a remainder within
    :func:`held_slack` of 0 taken as none (and never below it).

    The check of ``misclassification``, the emission matrix and the
    starting values all take the remainder from here, so a row the check
    accepts as leaving something is never left nothing by the emission
    matrix, whatever the order the values are given in or the Python
    version (``math.fsum`` is exact; the built-in ``sum`` compensates
    only from 3.12)."""
    held = [float(v) for v in values]
    raw = 1.0 - math.fsum(held)
    rest = 0.0 if raw < held_slack(len(held)) else raw
    return rest, raw


#: A logit (a misclassification probability's against its row's
#: diagonal, an initial probability's against the reference state's)
#: beyond this has run off: the probability is going to 0 or to 1.
RUNAWAY_LOGIT = 14.0
#: The logit at which a probability is held on an end of its range: the
#: exponential of minus it is 0.
END_LOGIT = 1000.0
#: Where the search starts each estimated misclassification probability.
START_PROBABILITY = 0.1
#: A logit beyond which the softmax is scaled down (_scaled_exp). Below
#: it, ``exp`` and the square of a sum of them stay far from overflow.
_SCALE_FROM = 300.0


def _scaled_exp(eta: npt.NDArray) -> tuple[npt.NDArray, float]:
    """``(w, s)``: ``exp(eta)`` and ``exp(0) = 1``, both divided by
    ``exp(m)``, ``m`` the largest logit, so that neither overflows; a
    softmax over the logits and 0 is ``w / (s + sum(w))``.

    Where no logit is above ``_SCALE_FROM`` they are ``exp(eta)`` and 1
    themselves, so the softmax is computed exactly as unscaled. Beyond
    it, each ``eta - m`` is corrected by its rounding error (TwoSum),
    so the scaled values keep the accuracy of ``exp`` itself."""
    eta = np.asarray(eta, dtype=float)
    m = float(np.max(eta, initial=0.0))
    if not m > _SCALE_FROM:
        return np.exp(eta), 1.0
    d = eta - m
    # d + err == eta - m exactly (Knuth's TwoSum)
    bp = d - eta
    err = (eta - (d - bp)) + (-m - bp)
    w = np.exp(d)
    return w + w * err, math.exp(-m)


ESTIMATE = "estimate"


def _pair_name(tm: TransitionMatrix, r: int, o: int) -> str:
    return f"{pair_label(tm, (r, o))}: probability"


def _initial_name(tm: TransitionMatrix, r: int) -> str:
    return f"{tm.states[r]}: initial probability"


def _state(tm: TransitionMatrix, state: Any, argument: str) -> int:
    """The position of ``state``, a state named in ``argument``."""
    try:
        return tm._index[state]
    except (KeyError, TypeError):
        raise ValueError(
            f"'{argument}' names {state!r}, which is not a state: each "
            f"state it names must be one of {list(tm.states)!r}, the "
            "states of 'transitions'."
        ) from None


def _probability(value: Any, what: str) -> float:
    # a real number of any kind (a Fraction or a Decimal too): not a
    # string that reads as one, nor True or False
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (numbers.Real, decimal.Decimal)
    ):
        p = np.nan
    else:
        try:
            p = float(value)
        except (ValueError, TypeError, OverflowError):
            # Decimal("sNaN") will not convert at all
            p = np.nan
    if not np.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(
            f"{what} must be a probability, a number from 0 to 1; got "
            f"{value!r}."
        )
    return p


def check_misclassification(
    misclassification: Any, tm: TransitionMatrix, exact_entry: tuple
) -> tuple[list, npt.NDArray]:
    """The pairs ``(true, recorded)`` as state indices, and each one's
    probability: NaN where it is estimated."""
    form = (
        "'misclassification' takes the pairs (true state, recorded state) "
        "a visit can confuse, such as [('mild', 'well'), ('mild', "
        "'severe')], each probability estimated; or a dict {(true, "
        "recorded): probability} that holds some at a value (None to "
        "estimate one)"
    )
    if isinstance(misclassification, dict):
        items = list(misclassification.items())
    elif isinstance(misclassification, (str, bytes)) or not hasattr(
        misclassification, "__iter__"
    ):
        raise ValueError(f"{form}; got {misclassification!r}.")
    else:
        items = [(pair, None) for pair in misclassification]
    if not items:
        raise ValueError(
            f"{form}; got none. Leave 'misclassification' out for a model "
            "whose visits record the true state."
        )
    pairs: list = []
    values = []
    for pair, value in items:
        if (
            not isinstance(pair, (tuple, list, np.ndarray))
            or (isinstance(pair, np.ndarray) and pair.ndim != 1)
            or len(pair) != 2
        ):
            raise ValueError(f"{form}; got the entry {pair!r}.")
        pair = tuple(pair)
        r = _state(tm, pair[0], "misclassification")
        o = _state(tm, pair[1], "misclassification")
        if r == o:
            raise ValueError(
                f"'misclassification' pairs {pair[0]!r} with itself: give "
                "only the wrong readings; the probability of a correct "
                "one is what the others leave."
            )
        if (r, o) in pairs:
            raise ValueError(
                f"'misclassification' gives the pair ({pair[0]!r}, "
                f"{pair[1]!r}) twice: give each once."
            )
        for st in pair:
            if st in exact_entry:
                raise ValueError(
                    f"'misclassification' names {st!r}, which is in "
                    "'exact_entry': a state whose entry is timed exactly "
                    "is recorded without error. Leave it out of "
                    "'misclassification', or out of 'exact_entry' (its "
                    "rows are then snapshots that can be misread)."
                )
        pairs.append((r, o))
        values.append(
            np.nan
            if value is None
            else _probability(
                value,
                f"The misclassification probability of ({pair[0]!r}, "
                f"{pair[1]!r})",
            )
        )
    held = np.asarray(values, dtype=float)
    for r in sorted({r for r, _ in pairs}):
        in_row = np.array([a == r for a, _ in pairs])
        row = held[in_row]
        given = row[~np.isnan(row)]
        free = bool(np.any(np.isnan(row)))
        # within rounding of 1 is 1 (held_slack), as the emission
        # matrix takes it (held_rest): nothing is then left for an
        # estimated reading
        rest, raw = held_rest(given)
        total = 1.0 - raw
        if raw < -held_slack(given.size) or (rest == 0.0 and free):
            raise ValueError(
                f"The misclassification probabilities held for the true "
                f"state {tm.states[r]!r} sum to {total:g}: they must sum "
                "to at most 1, and to less than 1 where others of its "
                "readings are estimated."
            )
    return pairs, held


def check_initial(initial_probabilities: Any, tm: TransitionMatrix) -> Any:
    """``None`` (every unit starts in the first state), ``"estimate"``,
    or the ``K`` given probabilities."""
    K = tm.n_states
    form = (
        "'initial_probabilities' is None (every unit is in the first "
        f"state, {tm.states[0]!r}, at its first visit), 'estimate', or "
        "the probability of each state: a dict {state: probability} "
        f"(a state left out has 0) or {K} values in the order of the "
        "states"
    )
    if initial_probabilities is None:
        p = np.zeros(K)
        p[0] = 1.0
        return p
    if isinstance(initial_probabilities, str):
        if initial_probabilities != ESTIMATE:
            raise ValueError(f"{form}; got {initial_probabilities!r}.")
        return ESTIMATE
    p = np.zeros(K)
    if isinstance(initial_probabilities, dict):
        for st, value in initial_probabilities.items():
            p[_state(tm, st, "initial_probabilities")] = _probability(
                value, f"The initial probability of {st!r}"
            )
    else:
        try:
            given = list(initial_probabilities)
        except TypeError:
            raise ValueError(
                f"{form}; got {initial_probabilities!r}."
            ) from None
        if any(np.ndim(v) != 0 for v in given):
            raise ValueError(
                f"{form}, one number each (1-D); got "
                f"{initial_probabilities!r}."
            )
        if len(given) != K:
            raise ValueError(
                f"{form}; got {len(given)} value(s) for {K} states."
            )
        for st, value in zip(tm.states, given):
            p[tm.index(st)] = _probability(
                value, f"The initial probability of {st!r}"
            )
    total = float(p.sum())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(
            f"'initial_probabilities' sum to {total:g}: the probabilities "
            "of the states at a unit's first visit must sum to 1."
        )
    return p / total


class Hidden:
    """The misclassification probabilities and the initial state
    probabilities of a hidden Markov model, with their search scales.

    The search vector ``eta`` holds the estimated misclassification
    probabilities' logits (in the order of ``pairs``), then the
    coefficients of the covariates that act on them (``effects``), on
    their search scale, then the logits of the estimated initial
    probabilities but the first, then the coefficients on those
    (``initial_effects``). The reported parameters are the probabilities
    themselves (at ``Z = 0``) and the coefficients per unit of each
    covariate, in that order."""

    def __init__(
        self,
        tm: TransitionMatrix,
        pairs: list,
        held: npt.NDArray,
        initial: npt.NDArray,
        initial_free: Any = (),
        effects: Effects = NO_EFFECTS,
        initial_effects: Effects = NO_EFFECTS,
    ):
        self.tm = tm
        self.K = K = tm.n_states
        self.pairs = [(int(r), int(o)) for r, o in pairs]
        self.held = np.asarray(held, dtype=float)
        self.free = np.flatnonzero(np.isnan(self.held))
        self.n_e = int(self.free.size)
        # the given initial probabilities (0 at the estimated states)
        self.initial_given = np.asarray(initial, dtype=float)
        self.initial_free = np.asarray(initial_free, dtype=np.intp)
        self.n_pi = max(int(self.initial_free.size) - 1, 0)
        self.effects = effects
        # (the emissions' part of the search vector: logits, coefficients)
        self.n_emit = self.n_e + effects.n
        self.initial_effects = initial_effects
        self.n_init = self.n_pi + initial_effects.n
        self.n = self.n_emit + self.n_init
        # which true state each reading can come from: (K true, K read)
        possible = np.eye(K, dtype=bool)
        for (r, o), value in zip(self.pairs, self.held):
            possible[r, o] = not value == 0.0
        self.possible = possible
        # each row's pairs, as (positions held, positions free)
        rows = []
        for r in sorted({r for r, _ in self.pairs}):
            mine = [k for k, (a, _) in enumerate(self.pairs) if a == r]
            fixed = [k for k in mine if not np.isnan(self.held[k])]
            free = [k for k in mine if np.isnan(self.held[k])]
            where = [int(np.flatnonzero(self.free == k)[0]) for k in free]
            rows.append((r, fixed, free, np.asarray(where, dtype=np.intp)))
        self._rows = rows

    # -- the structure ------------------------------------------------------

    @property
    def estimates_initial(self) -> bool:
        return self.initial_free.size > 0

    def with_initial_support(self, support: npt.NDArray) -> Hidden:
        """The model whose estimated initial probabilities are those of
        the states in ``support`` (a mask): the states some unit's first
        row could be a reading of."""
        states = np.flatnonzero(support)
        if states.size < 2:
            given = np.zeros(self.K)
            given[states] = 1.0
            return self._with(given, ())
        return self._with(np.zeros(self.K), states)

    def _with(
        self,
        initial: Any,
        initial_free: Any,
        effects: Effects | None = None,
        initial_effects: Effects | None = None,
    ) -> Hidden:
        return Hidden(
            self.tm,
            self.pairs,
            self.held,
            initial,
            initial_free,
            self.effects if effects is None else effects,
            (
                self.initial_effects
                if initial_effects is None
                else initial_effects
            ),
        )

    @property
    def free_pairs(self) -> list:
        """The pairs ``(true, recorded)`` whose probability is
        estimated."""
        return [self.pairs[k] for k in self.free]

    @property
    def initial_states(self) -> list:
        """The states whose initial probability has a logit (every
        estimated one but the first, the reference)."""
        return [int(r) for r in self.initial_free[1:]]

    def informs(self, read: npt.NDArray, r: int) -> npt.NDArray:
        """Which rows (``read`` the recorded state, or -1 where a row
        states the true one) can be a reading of the true state ``r``:
        those that say something of its misclassification
        probabilities."""
        read = np.asarray(read)
        return (read >= 0) & self.possible[r, read]

    def with_effects_fitted(
        self, Z: npt.NDArray, read: npt.NDArray, firsts: npt.NDArray
    ) -> tuple[Hidden, dict, dict]:
        """The model with the coefficients the rows ``Z`` can estimate
        (``firsts`` each unit's first), and the columns they cannot, by
        pair and by state (``Effects.fitted_to``)."""
        effects, aliased = self.effects.fitted_to(
            self.free_pairs, Z, lambda pair: self.informs(read, pair[0])
        )
        initial, aliased_initial = self.initial_effects.fitted_to(
            self.initial_states, Z, lambda state: firsts
        )
        fitted = self._with(
            self.initial_given, self.initial_free, effects, initial
        )
        return fitted, aliased, aliased_initial

    def run_offs(
        self, Z: npt.NDArray, read: npt.NDArray, starts: tuple
    ) -> list[tuple]:
        r"""The directions of the search vector along which no unit's
        likelihood falls, as covariates separate the readings: ``(key,
        columns of Z, direction)``, ``key`` the pair or the initial state.

        A unit's likelihood is a sum over its paths of true states of
        products of probabilities. The chance :math:`e_{ro}(z)` of a row
        recorded as ``o`` in state ``r`` rises with its logit, and that of
        every other reading of ``r`` falls, on any path; the rest does not
        move. So a direction that moves the logit at no row recorded as
        ``o`` down, and at no other that could be a reading of ``r`` up,
        lowers no term of any unit's likelihood. Of an initial probability
        the same holds with the units that can only have started in the
        state, those that cannot, and those that might have, whose logit
        may not move. Whether it raises a unit's likelihood is for the
        caller to see (``PanelMultiState._fit``).

        ``read`` are the readings of the rows ``Z``, and ``starts`` the
        units' first rows with the states each could have been in there, a
        mask a row."""
        from surpyval.univariate.trials_maximum import separating_line

        out = []
        sets = (
            (self.effects, self.free_pairs, 0, self.n_e),
            (
                self.initial_effects,
                self.initial_states,
                self.n_emit,
                self.n_emit + self.n_pi,
            ),
        )
        first, own = starts
        for effects, keys, base, coefs in sets:
            for k, key in enumerate(keys):
                mine = np.flatnonzero(effects.on == k)
                if mine.size == 0:
                    continue
                cols = effects.col[mine]
                if isinstance(key, tuple):
                    rows = self.informs(read, key[0])
                    X = Z[rows][:, cols]
                    up = read[rows] == key[1]
                    down = ~up
                else:
                    X = Z[first][:, cols]
                    can = own[:, key]
                    others = np.delete(own, key, axis=1).any(axis=1)
                    up, down = can, others
                if not (up.any() and down.any()):
                    continue
                line = separating_line(X, up, down)
                if line is None:
                    continue
                a, g = line
                d = np.zeros(self.n)
                d[base + k] = a + float(g @ effects.mean[mine])
                d[coefs + mine] = g * effects.sd[mine]
                out.append((key, cols[g != 0], d))
        return out

    def aliased_effects(self) -> list[tuple]:
        """The ``(pair or state, column of Z)`` of each coefficient on a
        probability that was asked for and could not be estimated."""
        return self.effects.aliased(
            self.free_pairs
        ) + self.initial_effects.aliased(self.initial_states)

    def effect_names(self) -> list[str]:
        """The names of the coefficients on the misclassification
        probabilities."""
        return self.effects.names(self.free_pairs, self.tm)

    def initial_probability_names(self) -> list[str]:
        """The names of the estimated initial probabilities."""
        return [_initial_name(self.tm, r) for r in self.initial_states]

    def initial_effect_names(self) -> list[str]:
        """The names of the coefficients on the initial probabilities."""
        return self.initial_effects.names(self.initial_states, self.tm)

    def names(self) -> list[str]:
        tm = self.tm
        out = [_pair_name(tm, *self.pairs[k]) for k in self.free]
        out += self.effect_names()
        out += self.initial_probability_names()
        out += self.initial_effect_names()
        return out

    def is_probability(self) -> npt.NDArray:
        """Which of the reported parameters are probabilities (the others
        are coefficients)."""
        out = np.ones(self.n, dtype=bool)
        out[self.n_e : self.n_emit] = False
        out[self.n_emit + self.n_pi :] = False
        return out

    # -- the probabilities and their derivatives ----------------------------

    def emission(self, eta: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """``E`` (K true, K recorded) and ``dE`` (n_e, K, K), its
        derivatives by the estimated probabilities' logits ``eta`` (where
        covariates act on them, those of one visit; :meth:`_by_state`
        takes many)."""
        K = self.K
        E = np.eye(K)
        dE = np.zeros((self.n_e, K, K))
        for r, fixed, free, where in self._rows:
            for k in fixed:
                E[r, self.pairs[k][1]] = self.held[k]
            # (held probabilities that sum to 1 leave none, as the check
            # of 'misclassification' takes them: held_rest)
            rest, _ = held_rest([self.held[k] for k in fixed])
            # the softmax over the diagonal's logit 0 and the row's
            # logits, scaled by s so that no exponential or square
            # overflows at a far logit (there the probabilities are 0
            # and 1, #1940); s is 1 at every other point
            w, s = _scaled_exp(eta[where])
            denom = s + float(np.sum(w))
            E[r, r] = rest * s / denom
            for a, k in enumerate(free):
                o = self.pairs[k][1]
                E[r, o] = rest * w[a] / denom
                dE[where[a], r, r] = -rest * w[a] * s / denom**2
                # (its distance from 1 as the sum of the others: where it is
                # 1 but for them, 1 - p has none of their digits)
                left = s + float(np.sum(np.delete(w, a)))
                for b in range(len(free)):
                    by = left if a == b else -w[b]
                    dE[where[b], r, o] = rest * w[a] * by / denom**2
        return E, dE

    def _by_state(self, eta_e: npt.NDArray, V: npt.NDArray) -> Any:
        """For each true state with pairs, and visits with covariates
        ``V`` (``Effects.standardise``): the state ``r``, its row of the
        misclassification matrix at each visit ``(n, K)``, the logits of
        that row (positions among the estimated ones) and the derivatives
        of the row by them ``(n, m, K)``."""
        logits = self.effects.logits(eta_e[: self.n_e], eta_e[self.n_e :], V)
        n = V.shape[0]
        for r, fixed, free, where in self._rows:
            row = np.zeros((n, self.K))
            for k in fixed:
                row[:, self.pairs[k][1]] = self.held[k]
            rest, _ = held_rest([self.held[k] for k in fixed])
            p0, p, dp = softmax_rows(logits[:, where])
            row[:, r] = rest * p0
            d = np.zeros((n, len(free), self.K))
            d[:, :, r] = -rest * p0[:, None] * p
            for a, k in enumerate(free):
                o = self.pairs[k][1]
                row[:, o] = rest * p[:, a]
                d[:, :, o] = rest * dp[:, :, a]
            yield r, row, where, d

    def emission_at(
        self, eta_e: npt.NDArray, Z: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The misclassification matrix at each covariate row of ``Z``,
        ``(n, K, K)``, and its derivatives by the emissions' part of the
        search vector, ``(n, n_emit, K, K)``."""
        V = self.effects.standardise(Z)
        n, K = V.shape[0], self.K
        E = np.broadcast_to(np.eye(K), (n, K, K)).copy()
        dE = np.zeros((n, self.n_e, K, K))
        for r, row, where, d in self._by_state(eta_e, V):
            E[:, r] = row
            dE[:, where, r] = d
        return E, self.effects.by_coefficient(dE, V)

    def emission_of(
        self, eta_e: npt.NDArray, V: npt.NDArray, read: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The probability of each visit's reading ``read`` given each
        true state, ``(n, K)``, at the visits' own covariates ``V``, and
        its derivatives by the emissions' part of the search vector,
        ``(n, n_emit, K)``."""
        n = read.size
        at = np.arange(n)
        out = np.zeros((n, self.K))
        out[at, read] = 1.0
        d = np.zeros((n, self.n_e, self.K))
        for r, row, where, d_row in self._by_state(eta_e, V):
            out[:, r] = row[at, read]
            d[:, where, r] = d_row[at, :, read]
        return out, self.effects.by_coefficient(d, V)

    def initial(self, eta: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """``pi`` (K) and ``dpi`` (n_pi, K), its derivatives by the
        estimated initial probabilities' logits."""
        K = self.K
        if not self.estimates_initial:
            return self.initial_given.copy(), np.zeros((0, K))
        f = self.initial_free
        # scaled as in emission (#1940)
        w_, s = _scaled_exp(eta)
        w = np.r_[s, w_]
        p = w / w.sum()
        pi = np.zeros(K)
        pi[f] = p
        dpi = np.zeros((self.n_pi, K))
        for j in range(self.n_pi):
            d = -p * p[j + 1]
            # (as in emission)
            d[j + 1] = p[j + 1] * np.sum(np.delete(p, j + 1))
            dpi[j, f] = d
        return pi, dpi

    def initial_of(
        self, eta: npt.NDArray, V: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The initial probabilities of units whose first visits have the
        covariates ``V`` (``Effects.standardise``), ``(n, K)``, and their
        derivatives by the initial probabilities' part of the search
        vector, ``(n, n_init, K)``."""
        n, f = V.shape[0], self.initial_free
        effects = self.initial_effects
        p0, p, dp = softmax_rows(
            effects.logits(eta[: self.n_pi], eta[self.n_pi :], V)
        )
        pi = np.zeros((n, self.K))
        pi[:, f[0]], pi[:, f[1:]] = p0, p
        d = np.zeros((n, self.n_pi, self.K))
        d[:, :, f[0]] = -p0[:, None] * p
        d[:, :, f[1:]] = dp
        return pi, effects.by_coefficient(d, V)

    def _initial_at_0(
        self, eta: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """:meth:`initial_of` at ``Z = 0``, for one unit."""
        if not self.initial_effects.n:
            return self.initial(eta)
        Z = np.zeros((1, len(self.initial_effects.columns)))
        pi, dpi = self.initial_of(eta, self.initial_effects.standardise(Z))
        return pi[0], dpi[0]

    def split(self, eta: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        return eta[: self.n_emit], eta[self.n_emit :]

    def _emission_at_0(
        self, eta_e: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The misclassification matrix at ``Z = 0``, and its derivatives
        by the emissions' part of the search vector."""
        if not self.effects.n:
            return self.emission(eta_e)
        E, dE = self.emission_at(
            eta_e, np.zeros((1, len(self.effects.columns)))
        )
        return E[0], dE[0]

    def reported(self, eta: npt.NDArray) -> npt.NDArray:
        """The reported parameters: each estimated probability (at ``Z =
        0``), and each coefficient per unit of its covariate."""
        eta_e, eta_pi = self.split(np.asarray(eta, dtype=float))
        E, _ = self._emission_at_0(eta_e)
        pi, _ = self._initial_at_0(eta_pi)
        return np.r_[
            [E[self.pairs[k]] for k in self.free],
            eta_e[self.n_e :] / self.effects.sd,
            pi[self.initial_free[1:]],
            eta_pi[self.n_pi :] / self.initial_effects.sd,
        ].astype(float)

    def jacobian(self, eta: npt.NDArray) -> npt.NDArray:
        """d reported / d eta, ``(n, n)``."""
        eta_e, eta_pi = self.split(np.asarray(eta, dtype=float))
        _, dE = self._emission_at_0(eta_e)
        _, dpi = self._initial_at_0(eta_pi)
        J = np.zeros((self.n, self.n))
        for j, k in enumerate(self.free):
            r, o = self.pairs[k]
            J[j, : self.n_emit] = dE[:, r, o]
        g = np.arange(self.n_e, self.n_emit)
        J[g, g] = 1.0 / self.effects.sd
        for j, r in enumerate(self.initial_free[1:]):
            J[self.n_emit + j, self.n_emit :] = dpi[:, r]
        h = np.arange(self.n_emit + self.n_pi, self.n)
        J[h, h] = 1.0 / self.initial_effects.sd
        return J

    def eta_of(self, values: npt.NDArray) -> npt.NDArray:
        """The search vector of the reported probabilities ``values``
        (refused where they are not inside their ranges)."""
        values = np.asarray(values, dtype=float)
        names = self.names()
        outside = ~((values > 0.0) & (values < 1.0)) & self.is_probability()
        if np.any(outside):
            k = int(np.flatnonzero(outside)[0])
            raise ValueError(
                f"The parameter {names[k]!r} is a probability and must be "
                f"between 0 and 1 (exclusive); got {values[k]:g}."
            )
        eta = np.zeros(self.n)
        for r, fixed, free, where in self._rows:
            rest, _ = held_rest([self.held[k] for k in fixed])
            diag = rest - float(np.sum(values[where]))
            if free and diag <= 0.0:
                raise ValueError(
                    "The misclassification probabilities of the true "
                    f"state {self.tm.states[r]!r} sum to "
                    f"{rest - diag:g} with those held: they must leave "
                    "the probability of a correct reading above 0."
                )
            eta[where] = np.log(values[where] / diag)
        if self.effects.n:
            # (from Z = 0 to the centre the search is about)
            beta, on = values[self.n_e : self.n_emit], self.effects.on
            eta[self.n_e : self.n_emit] = beta * self.effects.sd
            np.add.at(eta, on, beta * self.effects.mean)
        if self.n_pi:
            p = values[self.n_emit : self.n_emit + self.n_pi]
            ref = 1.0 - float(p.sum())
            if ref <= 0.0:
                raise ValueError(
                    f"The initial probabilities sum to {float(p.sum()):g}: "
                    "they must leave the probability of "
                    f"{self.tm.states[self.initial_free[0]]!r} above 0."
                )
            eta[self.n_emit : self.n_emit + self.n_pi] = np.log(p / ref)
        if self.initial_effects.n:
            on = self.n_emit + self.initial_effects.on
            beta = values[self.n_emit + self.n_pi :]
            eta[self.n_emit + self.n_pi :] = beta * self.initial_effects.sd
            np.add.at(eta, on, beta * self.initial_effects.mean)
        return eta

    def start(self, first: npt.NDArray) -> npt.NDArray:
        """Where the search starts: each estimated misclassification
        probability at :data:`START_PROBABILITY` of what its row's held
        ones leave (less where a row estimates many), and the initial
        probabilities at the shares ``first`` (K) of the first rows. Every
        coefficient starts at 0."""
        eta = np.zeros(self.n)
        for _, _, free, where in self._rows:
            share = min(START_PROBABILITY, 0.5 / max(len(free), 1))
            eta[where] = np.log(share / (1.0 - share * len(free)))
        if self.n_pi:
            f = self.initial_free
            counts = np.asarray(first, dtype=float)[f] + 0.5
            eta[self.n_emit : self.n_emit + self.n_pi] = np.log(
                counts[1:] / counts[0]
            )
        return eta

    def other_starts(self, eta: npt.NDArray) -> list[npt.NDArray]:
        """The start ``eta`` with one of the estimated misclassification
        probabilities the other way about, in turn: as likely as the true
        reading was. The likelihood can have a peak on either side, as what
        a state's readings say of it can also be told by calling it another
        state."""
        out = []
        for _, _, free, where in self._rows:
            for j in where[: len(free)]:
                other = np.array(eta, dtype=float)
                other[j] = -other[j]
                out.append(other)
        return out

    def _softmaxes(self) -> list[tuple]:
        """Each set of estimated probabilities that no covariate acts on
        (a true state's readings, the initial states): the name of the one
        without a logit, the places of the others' in the search vector, and
        their names."""
        tm, out = self.tm, []
        if not self.effects.n:
            for r, _, free, where in self._rows:
                if free:
                    own = f"{tm.states[r]} recorded as {tm.states[r]}"
                    names = [_pair_name(tm, *self.pairs[k]) for k in free]
                    out.append((f"{own}: probability", where, names))
        if self.n_pi and not self.initial_effects.n:
            first, *others = [_initial_name(tm, r) for r in self.initial_free]
            where = self.n_emit + np.arange(self.n_pi)
            out.append((first, where, others))
        return out

    def at_the_ends(self, eta: npt.NDArray) -> tuple:
        """``eta`` with each probability that has run off to 0 or 1, and that
        no covariate acts on, held there: the search vector, and the ends by
        the probabilities' names."""
        out, ends = np.array(eta, dtype=float), {}
        for first, where, names in self._softmaxes():
            logits = np.r_[0.0, out[where]]
            logits -= np.max(logits)
            gone = logits < -RUNAWAY_LOGIT
            if not np.any(gone):
                continue
            if gone[0]:
                # (the others against the largest of them, which is held)
                out[where] = END_LOGIT + logits[1:]
            out[where[gone[1:]]] = -END_LOGIT
            alone = np.sum(~gone) == 1
            if gone[0] and not alone:
                ends[first] = 0.0
            for name, at_0 in zip(names, gone[1:]):
                if at_0 or (gone[0] and alone):
                    ends[name] = 0.0 if at_0 else 1.0
        return out, ends

    def by_an_effect(self, names: list[str]) -> list[str]:
        """Those of the probabilities ``names`` (:meth:`runaway`) that a
        covariate acts on: it is its coefficient that has run off then."""
        return [
            name
            for name in names
            if (
                self.initial_effects.n
                if name.endswith(": initial probability")
                else self.effects.n
            )
        ]

    def beside(self, j: int) -> npt.NDArray:
        """The places of the logits of the set of the one at ``j``."""
        for _, where, _ in self._softmaxes():
            if j in where:
                return np.asarray(where)
        return np.array([j])

    def room(self, j: int) -> float:
        """The most that the probability with the logit at ``j`` can be: what
        those held at a value in its set leave."""
        for _, fixed, _, where in self._rows:
            if j in where:
                return held_rest([self.held[k] for k in fixed])[0]
        return 1.0

    def anchors(self, eta: npt.NDArray) -> dict:
        """Where the probability without a logit is held at 0
        (:meth:`at_the_ends`): the place of the logit held in its stead, and
        those of all the logits of its set."""
        out = {}
        for _, where, _ in self._softmaxes():
            top = int(where[int(np.argmax(eta[where]))])
            if eta[top] >= END_LOGIT:
                out[top] = where
        return out

    def runaway(
        self,
        eta: npt.NDArray,
        Z: npt.NDArray,
        read: npt.NDArray,
        firsts: npt.NDArray,
    ) -> list[str]:
        """The names of what has run off to 0 or 1. Where covariates act
        on the misclassification probabilities, for some of the readings
        ``read`` of the data (:meth:`informs`), at their covariates
        ``Z``, as an intensity's is looked for over the gaps; where they
        act on the initial ones, for some unit's first visit (the rows
        ``firsts``)."""
        eta_e, eta_pi = self.split(np.asarray(eta, dtype=float))
        tm = self.tm
        out = []
        logits = eta_e[None, : self.n_e]
        if self.effects.n:
            logits = self.effects.logits(
                logits[0], eta_e[self.n_e :], self.effects.standardise(Z)
            )
        for r, _, free, where in self._rows:
            mine = logits[:, where]
            if self.effects.n:
                mine = mine[self.informs(read, r)]
            if not (free and mine.shape[0]):
                continue
            for a, k in enumerate(free):
                if np.min(mine[:, a]) < -RUNAWAY_LOGIT:
                    out.append(_pair_name(tm, *self.pairs[k]))
            if np.max(mine) > RUNAWAY_LOGIT:
                out.append(
                    f"{tm.states[r]} recorded as {tm.states[r]} (a "
                    "correct reading): probability"
                )
        if self.initial_effects.n:
            effects = self.initial_effects
            V = effects.standardise(Z[firsts])
            mine = effects.logits(eta_pi[: self.n_pi], eta_pi[self.n_pi :], V)
            # (each at its furthest over the units)
            at = np.argmax(np.abs(mine), axis=0)
            eta_pi = mine[at, np.arange(self.n_pi)]
        for j, r in enumerate(self.initial_free[1:]):
            if abs(eta_pi[j]) > RUNAWAY_LOGIT:
                out.append(
                    _initial_name(
                        tm, r if eta_pi[j] < 0 else self.initial_free[0]
                    )
                )
        return out

    # -- saving and loading --------------------------------------------------

    def to_dict(self) -> dict:
        from surpyval.serialisation import to_native

        states = self.tm.states
        return {
            "misclassification": [
                [
                    to_native(states[r]),
                    to_native(states[o]),
                    None if np.isnan(v) else float(v),
                ]
                for (r, o), v in zip(self.pairs, self.held)
            ],
            "initial_probabilities": self.initial_given.tolist(),
            "initial_estimated": [
                to_native(states[r]) for r in self.initial_free
            ],
            **(
                {"misclassification_covariates": self.effects.to_dict()}
                if self.effects.asked
                else {}
            ),
            **(
                {"initial_covariates": self.initial_effects.to_dict()}
                if self.initial_effects.asked
                else {}
            ),
        }

    @classmethod
    def from_dict(cls, d: dict, tm: TransitionMatrix) -> Hidden:
        from surpyval.univariate.competing_risks.labels import (
            label_from_native,
        )

        pairs = [
            (tm.index(label_from_native(a)), tm.index(label_from_native(b)))
            for a, b, _ in d["misclassification"]
        ]
        held = np.array(
            [np.nan if v is None else v for _, _, v in d["misclassification"]],
            dtype=float,
        )
        free = [
            tm.index(label_from_native(st)) for st in d["initial_estimated"]
        ]
        effects = Effects.from_dict(
            d.get("misclassification_covariates"), d["covariate_names"]
        )
        initial_effects = Effects.from_dict(
            d.get("initial_covariates"), d["covariate_names"]
        )
        return cls(
            tm,
            pairs,
            held,
            d["initial_probabilities"],
            free,
            effects,
            initial_effects,
        )


def emissions(
    E: npt.NDArray,
    dE: npt.NDArray | None,
    read: npt.NDArray,
    truth: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray | None]:
    """Each row's probability given each true state, ``(n, K)``, and its
    derivatives ``(n, n_e, K)``: column ``read`` of ``E`` (the same for
    every row) for a row that is a reading, and the mask ``truth`` for a
    row that states the true state (``read < 0``)."""
    is_read = read >= 0
    out = truth.copy()
    out[is_read] = E.T[read[is_read]]
    if dE is None:
        return out, None
    d = np.zeros((read.size, dE.shape[0], E.shape[0]))
    d[is_read] = dE.transpose(2, 0, 1)[read[is_read]]
    return out, d


def emissions_by_row(
    hidden: Hidden,
    eta_e: npt.NDArray,
    V: npt.NDArray,
    read: npt.NDArray,
    truth: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`emissions` where covariates act on the misclassification
    probabilities: each row's from its own covariates ``V``."""
    is_read = read >= 0
    out = truth.copy()
    d = np.zeros((read.size, hidden.n_emit, hidden.K))
    out[is_read], d[is_read] = hidden.emission_of(
        eta_e, V[is_read], read[is_read]
    )
    return out, d
