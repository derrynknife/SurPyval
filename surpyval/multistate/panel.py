r"""Multi-state Markov models for panel data: states seen only at visits.

Units move between states in continuous time, but each unit's state is
known only at the times it was looked at -- an inspection, a clinic
visit, a survey wave -- so the time of each move is known only to lie
between two visits, and a unit may pass through states between visits
that are never seen. The model is a time-homogeneous Markov chain: a
transition intensity :math:`q_{rs}` for each allowed move, so that the
probability of being in state :math:`s` a time :math:`t` after being in
:math:`r` is the :math:`(r, s)` element of the matrix exponential
:math:`P(t) = \exp(Q t)`. It is fitted by maximum likelihood (Kalbfleisch
and Lawless 1985; Jackson 2011, R's ``msm``).

Each unit's likelihood is the chance of the states it was seen in, given
the first: a product of elements of :math:`P` over the gaps between its
visits, computed by the forward recursion so that a visit that saw only
a set of states (censoring) is summed over. A move into an absorbing
state may also be timed exactly (``exact_entry``: the unit was in some
other state just before), or a row may record a move at the time it
happened (``obstype="exact"``).

Covariates act on the log intensities (a proportional-intensities model,
each transition with its own coefficients or one ``shared`` by all), and
intensities may change at given times (piecewise constant, ``pci``).

A visit may also record the wrong state (``misclassification``): the
model is then a hidden Markov model, the true state moving as above and
each visit a reading of it, and the likelihood sums over the true
states too (:mod:`surpyval.multistate._hidden`). Covariates can act on
the misclassification and initial probabilities as well
(:mod:`surpyval.multistate._hidden_covariates`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.multistate import _constant_rates
from surpyval.multistate import _hidden as hmm
from surpyval.multistate._base import check_bound_args, probability_bounds
from surpyval.multistate._entry import refuses_surpyval_data
from surpyval.multistate._generator import transition_matrix, within_reach
from surpyval.multistate._hidden_covariates import (
    check_initial_covariates,
    check_initial_states,
    check_misclassification_covariates,
    effect_label,
    named_columns_of,
)
from surpyval.multistate._mirrored import as_named
from surpyval.multistate._starts import (
    every_start_active,
    one_search_active,
)
from surpyval.multistate.transitions import TransitionMatrix
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.utils.constant_rates_proof import proven
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.dataframe import fit_from_columns, named_columns
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    edge_entry,
    edge_line,
    estimates_only_active,
    maximum_entry,
    reached,
    restored_edge,
    restored_gap,
    restored_maximum,
    warn_at_an_end,
    warn_local_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.shapes import keeps_query_shape, numeric_array
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    bound_owner,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

#: The ways a row can be observed: a snapshot of the state (``"panel"``),
#: a move timed exactly with the earlier state held until it
#: (``"exact"``), and an exactly timed entry into an absorbing state from
#: an unknown state (``"exact_entry"``), msm's ``obstype`` 1, 2 and 3.
OBSTYPES = ("panel", "exact", "exact_entry")
_PANEL, _EXACT, _ENTRY = 0, 1, 2

#: The kinds of bound ``param_cb``, ``cb`` and ``sojourn_cb`` offer.
_METHODS = ("wald", "lr", "bootstrap", "bca")
# A log intensity (in units of the mean gap between visits) below this,
# or a standardised coefficient beyond _RUNAWAY_BETA, has run off: the
# likelihood has no finite maximum in that direction.
_RUNAWAY_LOG_Q = -18.0
_RUNAWAY_BETA = 25.0
# Rows of the batched matrix exponentials computed at once.
_CHUNK = 4096


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------
@dataclass
class _PanelData:
    """Checked panel data, sorted by unit and time."""

    x: npt.NDArray  # times
    unit: npt.NDArray  # unit codes 0..n_units-1
    ids: list  # each unit's label, by code
    ids_given: bool
    labels: list  # the observed state labels (or censoring codes)
    obs: npt.NDArray  # (N, K) bool: the states each row allows
    kind: npt.NDArray  # (N,) 0 panel, 1 exact, 2 exact entry
    Z: npt.NDArray  # (N, p) raw covariates
    tm: TransitionMatrix
    censored: dict  # code -> tuple of states
    exact_entry: tuple
    cuts: tuple  # pci cut times (raw)
    # (N,) bool: the row's ``s`` is a censoring code. With misclassified
    # states a code states the true state (one of its set); a state's
    # own label is a reading that may be wrong.
    coded: npt.NDArray | None = None

    @property
    def size(self) -> int:
        return int(self.x.size)

    def intervals(self) -> npt.NDArray:
        """The rows that end a gap between two visits of one unit."""
        same = np.r_[False, self.unit[1:] == self.unit[:-1]]
        return np.flatnonzero(same)

    def first_rows(self) -> npt.NDArray:
        return np.flatnonzero(np.r_[True, self.unit[1:] != self.unit[:-1]])

    def readings(self) -> npt.NDArray:
        """With misclassified states, the state each row that is a reading
        records (its column of the misclassification matrix), or -1 for a
        row that states the true state: a censoring code, or an exactly
        timed entry."""
        coded = (
            np.zeros(self.size, dtype=bool)
            if self.coded is None
            else self.coded
        )
        return np.where(
            coded | (self.kind == _ENTRY), -1, np.argmax(self.obs, axis=1)
        )


def _labels(values: Any, name: str, size: int | None = None) -> npt.NDArray:
    from surpyval.utils.data_formats import missing_events

    if values is None:
        raise ValueError(f"'{name}' is needed.")
    if isinstance(values, (str, bytes)) or np.ndim(values) == 0:
        raise ValueError(f"'{name}' must have one value per row.")
    arr = np.empty(len(values), dtype=object)
    arr[:] = [v.item() if isinstance(v, np.generic) else v for v in values]
    if size is not None and arr.size != size:
        raise ValueError(
            f"'{name}' has {arr.size} values but 'x' has {size}: give one "
            "per row."
        )
    if np.any(missing_events(arr)):
        k = int(np.flatnonzero(missing_events(arr))[0])
        raise ValueError(
            f"'{name}' has missing values (the first is row {k}): every "
            "row needs one. A visit whose state is not fully known is "
            "given a code listed in 'censored'."
        )
    return arr


def _transition_matrix(transitions: Any) -> TransitionMatrix:
    if transitions is None:
        raise ValueError(
            "'transitions' is needed: with states seen only at visits the "
            "moves between them cannot be read off the data (a unit can "
            "pass through states unseen). Give a TransitionMatrix or a "
            "list of (from, to) pairs, such as "
            "TransitionMatrix.illness_death(recovery=True)."
        )
    if isinstance(transitions, TransitionMatrix):
        return transitions
    return TransitionMatrix(transitions)


def _check_censored(censored: Any, tm: TransitionMatrix) -> dict:
    if censored is None:
        return {}
    if not isinstance(censored, dict):
        raise ValueError(
            "'censored' must be a dict {code: states}, each code a value "
            "of 's' meaning the unit was in one of those states (for "
            "example {'alive': ['healthy', 'ill']}); got "
            f"{type(censored).__name__}."
        )
    out = {}
    for code, states in censored.items():
        if code in tm._index:
            raise ValueError(
                f"The censoring code {code!r} is also a state: use a code "
                "that is not one of the states "
                f"{list(tm.states)!r}."
            )
        if isinstance(states, (str, bytes)) or np.ndim(states) == 0:
            states = [states]
        states = tuple(states)
        if not states:
            raise ValueError(
                f"The censoring code {code!r} lists no states: give the "
                "states the unit may have been in."
            )
        for st in states:
            tm.index(st)
        out[code] = states
    return out


def _check_exact_entry(exact_entry: Any, tm: TransitionMatrix) -> tuple:
    if exact_entry is None:
        return ()
    if isinstance(exact_entry, (str, bytes)) or np.ndim(exact_entry) == 0:
        exact_entry = [exact_entry]
    out = []
    for st in exact_entry:
        if st not in tm.states:
            raise ValueError(
                f"'exact_entry' names {st!r}, which is not a state; the "
                f"states are {list(tm.states)!r}."
            )
        if st not in tm.absorbing:
            raise ValueError(
                f"'exact_entry' names {st!r}, which is not an absorbing "
                "state: an exactly timed entry from an unknown state is "
                "for states a unit never leaves (the absorbing states are "
                f"{list(tm.absorbing)!r}). Use obstype='exact' for a move "
                "seen when it happened."
            )
        out.append(st)
    return tuple(out)


def _check_cuts(pci: Any) -> tuple:
    if pci is None:
        return ()
    cuts = np.atleast_1d(np.asarray(pci, dtype=float))
    if cuts.ndim != 1 or cuts.size == 0 or not np.all(np.isfinite(cuts)):
        raise ValueError(
            "'pci' must be a list of finite times where the intensities "
            f"change; got {pci!r}."
        )
    if np.any(np.diff(cuts) <= 0):
        raise ValueError(
            f"'pci' must be in increasing order with no repeats; got "
            f"{list(cuts)!r}."
        )
    return tuple(float(c) for c in cuts)


def _check_panel(
    x: Any,
    s: Any,
    i: Any,
    Z: Any,
    obstype: Any,
    transitions: Any,
    censored: Any,
    exact_entry: Any,
    pci: Any,
    hidden: bool = False,
) -> _PanelData:
    """Check the visits. ``hidden`` is whether the states can be
    misclassified: a unit's first row may then be a censoring code (the
    model is not conditional on it), and a move timed exactly
    (``obstype='exact'``) is refused."""
    import pandas as pd

    tm = _transition_matrix(transitions)
    x = numeric_array(x, "x")
    if x.ndim != 1:
        raise ValueError(
            "'x' must be one time per row (1-D): the time each state was "
            "seen."
        )
    size = x.size
    if size == 0:
        raise ValueError("No data: 'x' is empty.")
    if np.any(~np.isfinite(x)):
        k = int(np.flatnonzero(~np.isfinite(x))[0])
        raise ValueError(
            f"'x' has a missing or infinite time (the first is row {k}): "
            "every row is a visit at a known time."
        )
    s_arr = _labels(s, "s", size)
    ids = _labels(i, "i", size)
    cens = _check_censored(censored, tm)
    entry = _check_exact_entry(exact_entry, tm)
    cuts = _check_cuts(pci)

    K = tm.n_states
    obs = np.zeros((size, K), dtype=bool)
    coded = np.zeros(size, dtype=bool)
    unknown = []
    for r, lab in enumerate(s_arr):
        try:
            is_state = lab in tm._index
        except TypeError:
            is_state = False
        if is_state:
            obs[r, tm._index[lab]] = True
        elif lab in cens:
            coded[r] = True
            for st in cens[lab]:
                obs[r, tm._index[st]] = True
        elif lab not in unknown:
            unknown.append(lab)
    if unknown:
        raise ValueError(
            f"'s' holds {unknown[:5]!r}, which are neither states (the "
            f"states are {list(tm.states)!r}) nor codes in 'censored'."
        )

    if obstype is None:
        kind = np.zeros(size, dtype=np.intp)
    else:
        ot = _labels(obstype, "obstype", size)
        bad = sorted({str(v) for v in ot if v not in OBSTYPES})
        if bad:
            raise ValueError(
                f"'obstype' holds {bad!r}; each row's obstype is one of "
                f"{list(OBSTYPES)!r}."
            )
        kind = np.array([OBSTYPES.index(v) for v in ot], dtype=np.intp)
    single = obs.sum(axis=1) == 1
    if entry:
        cols = [tm._index[st] for st in entry]
        hit = single & obs[:, cols].any(axis=1)
        kind = np.where(hit & (kind == _PANEL), _ENTRY, kind)
    absorbing = np.zeros(K, dtype=bool)
    absorbing[[tm._index[st] for st in tm.absorbing]] = True
    wrong = (kind == _ENTRY) & ~(single & (obs & absorbing).any(axis=1))
    if np.any(wrong):
        k = int(np.flatnonzero(wrong)[0])
        raise ValueError(
            f"Row {k} is an 'exact_entry' observation of {s_arr[k]!r}, "
            "which is not an absorbing state: an exactly timed entry from "
            "an unknown state is for a state the unit never leaves."
        )
    if hidden and np.any(kind == _EXACT):
        k = int(np.flatnonzero(kind == _EXACT)[0])
        raise ValueError(
            f"Row {k} has obstype 'exact' (a move seen when it happened), "
            "which is not built with 'misclassification': a move timed "
            "exactly is a statement about the true state, and a reading "
            "that may be wrong cannot time one. Give the row as a "
            "snapshot (obstype='panel'), use 'exact_entry' for an "
            "absorbing state entered at a known time, or fit without "
            "'misclassification'."
        )
    wrong = (kind == _EXACT) & ~single
    if np.any(wrong):
        k = int(np.flatnonzero(wrong)[0])
        raise ValueError(
            f"Row {k} is an 'exact' observation of the censoring code "
            f"{s_arr[k]!r}: a move seen when it happened is into one "
            "known state."
        )

    if Z is None:
        Zarr = np.zeros((size, 0))
    else:
        Zarr = np.asarray(Z, dtype=float)
        if Zarr.ndim == 1:
            Zarr = Zarr.reshape(-1, 1)
        if Zarr.ndim != 2 or Zarr.shape[0] != size:
            raise ValueError(
                f"Z must have one row of covariates per row ({size}); got "
                f"shape {np.shape(Z)}."
            )
        if np.any(~np.isfinite(Zarr)):
            rows = np.flatnonzero(~np.isfinite(Zarr).all(axis=1))
            raise ValueError(
                f"Z has missing or infinite covariates on {rows.size} rows "
                f"(the first is row {int(rows[0])}). A row cannot be "
                "dropped without changing the gaps between a unit's "
                "visits: impute them, or leave out the units they belong "
                "to."
            )

    codes, uniques = pd.factorize(pd.Series(ids, dtype=object))
    unit = np.asarray(codes, dtype=np.intp)
    order = np.lexsort((x, unit))
    x, unit = x[order], unit[order]
    obs, kind, Zarr = obs[order], kind[order], Zarr[order]
    single, coded = single[order], coded[order]
    s_sorted = s_arr[order]
    dup = (unit[1:] == unit[:-1]) & (x[1:] == x[:-1])
    if np.any(dup):
        k = int(np.flatnonzero(dup)[0])
        raise ValueError(
            f"Unit {uniques[unit[k]]!r} has two rows at time {x[k]:g}: "
            "give each visit once (one state per unit per time)."
        )
    first = np.r_[True, unit[1:] != unit[:-1]]
    bad_first = first & ~single & (not hidden)
    if np.any(bad_first):
        k = int(np.flatnonzero(bad_first)[0])
        raise ValueError(
            f"Unit {uniques[unit[k]]!r} starts with the censoring code "
            f"{s_sorted[k]!r}: the model is conditional on each unit's "
            "first state, so the first visit must see one state."
        )
    kind = np.where(first, _PANEL, kind)
    return _PanelData(
        x=x,
        unit=unit,
        ids=list(uniques),
        ids_given=True,
        labels=list(s_sorted),
        obs=obs,
        kind=kind,
        Z=Zarr,
        tm=tm,
        censored=cens,
        exact_entry=entry,
        cuts=cuts,
        coded=coded,
    )


# ---------------------------------------------------------------------------
# The parameters: log intensities, covariate effects and period effects
# ---------------------------------------------------------------------------
class _Layout:
    """Where each parameter sits in the search vector ``theta``: the log
    intensities (one per transition), then each kept covariate's
    coefficients (one per transition, or one if shared), then each later
    period's log ratios (one per transition). ``design`` gives the
    derivatives of the log intensities by ``theta``, which are also their
    coefficients: ``log q = D @ theta``."""

    def __init__(
        self, n_trans: int, shared: tuple, n_cov: int, n_periods: int
    ):
        self.H = n_trans
        self.n_cov = n_cov
        self.shared = tuple(bool(v) for v in shared)
        self.n_periods = n_periods
        cov_index = []
        k = n_trans
        for c in range(n_cov):
            if self.shared[c]:
                cov_index.append(np.full(n_trans, k))
                k += 1
            else:
                cov_index.append(np.arange(k, k + n_trans))
                k += n_trans
        self.cov_index = cov_index
        self.period_index = []
        for _ in range(1, n_periods):
            self.period_index.append(np.arange(k, k + n_trans))
            k += n_trans
        self.P = k

    def design(self, U: npt.NDArray, period: npt.NDArray) -> npt.NDArray:
        """``(n, H, P)``: d log q_h / d theta_p for each row."""
        n = U.shape[0]
        H = self.H
        D = np.zeros((n, H, self.P))
        hh = np.arange(H)
        D[:, hh, hh] = 1.0
        for c in range(self.n_cov):
            idx = self.cov_index[c]
            D[:, hh, idx] += U[:, c : c + 1]
        for k in range(1, self.n_periods):
            idx = self.period_index[k - 1]
            on = (period == k).astype(float)[:, None]
            D[:, hh, idx] += on
        return D


def _Q(q: npt.NDArray, fr: npt.NDArray, to: npt.NDArray, K: int) -> Any:
    n = q.shape[0]
    Q = np.zeros((n, K, K))
    for h, (a, b) in enumerate(zip(fr, to)):
        Q[:, a, b] += q[:, h]
        Q[:, a, a] -= q[:, h]
    return Q


#: The largest 1-norm (the largest sum of the rates over a gap) of a
#: generator :func:`_expm` exponentiates; one above it goes to
#: ``_generator.transition_matrix``, which is right at any rate. scipy's
#: ``expm`` is off by about the rounding error times the norm (1e-13 at
#: this one, 1e-5 at 1e12, 0.01 at 1e15), so a likelihood-ratio search out
#: to a large rate read a likelihood better than it is there (#1954); and
#: from about 3.4e38 (the largest single-precision float) to beyond 1e100
#: it (1.17 and 1.18) did not return, holding the GIL. No fit whose
#: intensities the data bound comes near this norm.
_EXPM_MAX_NORM = 1e4


def _expm(A: npt.NDArray) -> npt.NDArray:
    from scipy.linalg import expm

    if A.shape[0] <= _CHUNK:
        return expm(A)
    return np.concatenate(
        [expm(A[k : k + _CHUNK]) for k in range(0, A.shape[0], _CHUNK)]
    )


def _by_theta(dX: npt.NDArray, D: npt.NDArray) -> npt.NDArray:
    """``(n, H, K, K)`` derivatives by each log intensity to ``(n, P, K,
    K)`` derivatives by theta (``D`` is ``(n, H, P)``)."""
    n, H, K, _ = dX.shape
    out = np.matmul(D.transpose(0, 2, 1), dX.reshape(n, H, K * K))
    return out.reshape(n, D.shape[2], K, K)


def _pieces(t0: npt.NDArray, t1: npt.NDArray, cuts: npt.NDArray) -> tuple:
    """Split each gap (t0, t1] at the cut times: (owner, position, dt,
    period) of each piece."""
    n = t0.size
    if cuts.size == 0:
        return (
            np.arange(n),
            np.zeros(n, dtype=np.intp),
            t1 - t0,
            np.zeros(n, dtype=np.intp),
        )
    k0 = np.searchsorted(cuts, t0, side="right")
    k1 = np.searchsorted(cuts, t1, side="left")
    count = np.maximum(k1 - k0, 0) + 1
    owner = np.repeat(np.arange(n), count)
    start = np.cumsum(count) - count
    pos = np.arange(owner.size) - start[owner]
    period = k0[owner] + pos
    lo = np.where(pos == 0, t0[owner], cuts[np.clip(period - 1, 0, None)])
    last = pos == count[owner] - 1
    hi = np.where(last, t1[owner], cuts[np.clip(period, 0, cuts.size - 1)])
    return owner, pos, hi - lo, period


class _Engine:
    """The matrices of a model with a given layout and transitions: the
    transition probabilities over gaps, with their derivatives by
    ``theta``."""

    def __init__(
        self,
        tm: TransitionMatrix,
        layout: _Layout,
        cuts: Any,
        rate_unit: float = 1.0,
    ):
        # the intensities' factor from the search's time unit to the
        # data's, for the densities of exactly timed moves
        self.rate_unit = float(rate_unit)
        self.K = tm.n_states
        self.fr = tm.from_index()
        self.to = tm.to_index()
        self.layout = layout
        self.cuts = np.asarray(cuts, dtype=float)
        H, K = layout.H, self.K
        E = np.zeros((H, K, K))
        E[np.arange(H), self.fr, self.to] = 1.0
        E[np.arange(H), self.fr, self.fr] = -1.0
        self.E = E

    def _q(self, theta: npt.NDArray, D: npt.NDArray) -> tuple:
        """The intensities at ``theta`` for the design ``D``, and the
        derivatives of their logs by ``theta``: ``D``, but where they are
        too large for a double (``_generator.within_reach``)."""
        logq, J = within_reach(np.einsum("nhp,p->nh", D, theta))
        return np.exp(logq), D if J is None else np.matmul(J, D)

    def _panel(
        self, q: npt.NDArray, dt: npt.NDArray, D: npt.NDArray, deriv: bool
    ) -> tuple:
        K, H = self.K, self.layout.H
        Q = _Q(q, self.fr, self.to, K) * dt[:, None, None]
        far = ~(np.abs(Q).sum(axis=-2).max(axis=-1) <= _EXPM_MAX_NORM)
        if np.any(far):
            return self._panel_far(q, dt, D, deriv, far)
        if not deriv:
            return _expm(Q), None
        n = q.shape[0]
        A = np.zeros((n, H, 2 * K, 2 * K))
        A[:, :, :K, :K] = Q[:, None]
        A[:, :, K:, K:] = Q[:, None]
        A[:, :, :K, K:] = (q * dt[:, None])[:, :, None, None] * self.E[None]
        B = _expm(A.reshape(n * H, 2 * K, 2 * K)).reshape(n, H, 2 * K, 2 * K)
        P = B[:, 0, :K, :K]
        dP = _by_theta(np.ascontiguousarray(B[:, :, :K, K:]), D)
        return P, dP

    def _panel_far(
        self,
        q: npt.NDArray,
        dt: npt.NDArray,
        D: npt.NDArray,
        deriv: bool,
        far: npt.NDArray,
    ) -> tuple:
        """:meth:`_panel` where the rates of the gaps ``far`` are too large
        for ``expm``."""
        n, K = q.shape[0], self.K
        P = np.empty((n, K, K))
        dP: Any = np.empty((n, self.layout.P, K, K)) if deriv else None
        near = ~far
        if np.any(near):
            P[near], d = self._panel(q[near], dt[near], D[near], deriv)
            if deriv:
                dP[near] = d
        P[far], d = transition_matrix(
            q[far] * dt[far][:, None], self.fr, self.to, K, deriv
        )
        if deriv:
            dP[far] = _by_theta(d, D[far])
        return P, dP

    def _stay(
        self, q: npt.NDArray, dt: npt.NDArray, D: npt.NDArray, deriv: bool
    ) -> tuple:
        K = self.K
        n = q.shape[0]
        out_rate = np.zeros((n, K))
        for h, a in enumerate(self.fr):
            out_rate[:, a] += q[:, h]
        stay = np.exp(-out_rate * dt[:, None])
        S = np.zeros((n, K, K))
        S[:, np.arange(K), np.arange(K)] = stay
        if not deriv:
            return S, None
        # d stay_a / d log q_h = -stay_a dt q_h for h leaving a
        dq = -(stay[:, self.fr] * dt[:, None] * q)  # (n, H)
        dS_h = np.zeros((n, self.layout.H, K, K))
        dS_h[:, np.arange(self.layout.H), self.fr, self.fr] = dq
        return S, _by_theta(dS_h, D)

    def _final(
        self, q: npt.NDArray, D: npt.NDArray, kind: npt.NDArray, deriv: bool
    ) -> tuple:
        """The factor of the time a move was seen: ``I + Qoff`` for an
        exact move (or a stay), ``Qoff`` for an exact entry."""
        K, H = self.K, self.layout.H
        n = q.shape[0]
        q = q * self.rate_unit
        F = np.zeros((n, K, K))
        F[:, self.fr, self.to] = q
        F[kind == _EXACT] += np.eye(K)
        if not deriv:
            return F, None
        dF_h = np.zeros((n, H, K, K))
        dF_h[:, np.arange(H), self.fr, self.to] = q
        return F, _by_theta(dF_h, D)

    def gaps(
        self,
        theta: npt.NDArray,
        U: npt.NDArray,
        t0: npt.NDArray,
        t1: npt.NDArray,
        kind: npt.NDArray | None = None,
        deriv: bool = True,
    ) -> tuple:
        """``M`` (n, K, K), the matrix of each gap (t0, t1] for a unit
        with standardised covariates ``U``, and ``dM`` (n, P, K, K) its
        derivatives by ``theta`` (None without ``deriv``)."""
        K, P = self.K, self.layout.P
        n = t0.size
        if kind is None:
            kind = np.zeros(n, dtype=np.intp)
        owner, pos, dt, period = _pieces(t0, t1, self.cuts)
        D = self.layout.design(U[owner], period)
        q, D = self._q(theta, D)
        stay = kind[owner] == _EXACT
        Mp = np.empty((owner.size, K, K))
        dMp: Any = np.empty((owner.size, P, K, K)) if deriv else None
        for sel, f in ((~stay, self._panel), (stay, self._stay)):
            if np.any(sel):
                m, dm = f(q[sel], dt[sel], D[sel], deriv)
                Mp[sel] = m
                if deriv:
                    dMp[sel] = dm
        M = np.broadcast_to(np.eye(K), (n, K, K)).copy()
        dM: Any = np.zeros((n, P, K, K)) if deriv else None
        for m in range(int(pos.max()) + 1 if pos.size else 0):
            sel = np.flatnonzero(pos == m)
            o = owner[sel]
            if m == 0:
                M[o] = Mp[sel]
                if deriv:
                    dM[o] = dMp[sel]
                continue
            if deriv:
                dM[o] = np.matmul(dM[o], Mp[sel][:, None]) + np.matmul(
                    M[o][:, None], dMp[sel]
                )
            M[o] = np.matmul(M[o], Mp[sel])
        timed = kind != _PANEL
        if np.any(timed):
            idx = np.flatnonzero(timed)
            last = np.flatnonzero(
                np.r_[owner[1:] != owner[:-1], True]
            )  # the last piece of each gap
            last = last[np.isin(owner[last], idx)]
            o = owner[last]
            F, dF = self._final(q[last], D[last], kind[o], deriv)
            if deriv:
                dM[o] = np.matmul(dM[o], F[:, None]) + np.matmul(
                    M[o][:, None], dF
                )
            M[o] = np.matmul(M[o], F)
        return M, dM

    def traced(
        self,
        theta: npt.NDArray,
        U: npt.NDArray,
        t0: npt.NDArray,
        t1: npt.NDArray,
        kind: npt.NDArray,
    ) -> tuple | None:
        r"""``(M, back)``: the matrices of :meth:`gaps`, and what gives the
        slope by ``theta`` of a function of all of them from its slopes by
        each: ``back(W)`` is :math:`\sum_i \langle W_i, dM_i / d\theta
        \rangle`, at the price of one exponential a gap where the derivatives
        of :meth:`gaps` have one for each transition. (With :math:`L(Q, E)` the
        derivative of the exponential at :math:`Q` along :math:`E`,
        :math:`\langle W, L(Q, E) \rangle = \langle L(Q^T, W), E \rangle`,
        and :math:`L(Q^T, W)` serves for every :math:`E`; Higham, *Functions
        of Matrices*, 2008, section 3.) ``None`` where the rates of a gap are
        too large for ``expm``: a slope there is the small difference of two
        elements, which this would lose."""
        K = self.K
        n, fr, to = t0.size, self.fr, self.to
        owner, pos, dt, period = _pieces(t0, t1, self.cuts)
        q, D = self._q(theta, self.layout.design(U[owner], period))
        Q = _Q(q, fr, to, K) * dt[:, None, None]
        size = np.abs(Q).sum(axis=-2).max(axis=-1)
        if not np.all(size <= _EXPM_MAX_NORM):
            return None
        stay = kind[owner] == _EXACT
        Mp = np.empty((owner.size, K, K))
        if np.any(~stay):
            Mp[~stay] = _expm(Q[~stay])
        if np.any(stay):
            Mp[stay] = self._stay(q[stay], dt[stay], D[stay], False)[0]
        M = np.broadcast_to(np.eye(K), (n, K, K)).copy()
        # (the pieces of each gap in turn, with what is before each)
        turns = []
        for m in range(int(pos.max()) + 1 if pos.size else 0):
            sel = np.flatnonzero(pos == m)
            o = owner[sel]
            turns.append((sel, o, M[o]))
            M[o] = np.matmul(M[o], Mp[sel])
        last = np.flatnonzero(np.r_[owner[1:] != owner[:-1], True])
        last = last[kind[owner[last]] != _PANEL]
        ends, before = owner[last], M[owner[last]]
        F = self._final(q[last], D[last], kind[ends], False)[0]
        M[ends] = np.matmul(before, F)

        def back(W: npt.NDArray) -> npt.NDArray:
            W = W.copy()
            # by the log of each intensity, over each piece
            by = np.zeros(q.shape)
            at_end = np.matmul(before.transpose(0, 2, 1), W[ends])
            by[last] = q[last] * self.rate_unit * at_end[:, fr, to]
            W[ends] = np.matmul(W[ends], F.transpose(0, 2, 1))
            w = np.empty(Mp.shape)
            for sel, o, first in reversed(turns):
                w[sel] = np.matmul(first.transpose(0, 2, 1), W[o])
                W[o] = np.matmul(W[o], Mp[sel].transpose(0, 2, 1))
            rate = q * dt[:, None]
            by[stay] -= (rate * Mp[:, fr, fr] * w[:, fr, fr])[stay]
            if np.any(~stay):
                S = _adjoint(Q[~stay], w[~stay])
                by[~stay] += rate[~stay] * (S[:, fr, to] - S[:, fr, fr])
            out: npt.NDArray = np.einsum("nh,nhp->p", by, D)
            return out

        return M, back


def _adjoint(Q: npt.NDArray, W: npt.NDArray) -> npt.NDArray:
    r""":math:`L(Q^T, W)`, the derivative of the exponential at each
    :math:`Q^T` along :math:`W`: a block of the exponential of
    :math:`\begin{pmatrix} Q^T & W \\ 0 & Q^T \end{pmatrix}`."""
    n, K, _ = Q.shape
    # (at the size of the rates: a large W would cost squarings)
    size = np.abs(W).max(axis=(1, 2), keepdims=True)
    size[size == 0] = 1.0
    A = np.zeros((n, 2 * K, 2 * K))
    A[:, :K, :K] = A[:, K:, K:] = Q.transpose(0, 2, 1)
    A[:, :K, K:] = W / size
    out: npt.NDArray = _expm(A)[:, :K, K:] * size
    return out


class _Likelihood:
    """The log-likelihood of panel data and its gradient, by the forward
    recursion over each unit's visits."""

    def __init__(
        self,
        data: _PanelData,
        engine: _Engine,
        U: npt.NDArray,
        scale: float,
        hidden: hmm.Hidden | None = None,
    ):
        rows = data.intervals()
        self.engine = engine
        self.hidden = hidden
        #: The steps that a search from a further start is given to come
        #: higher (:func:`_searched` sets it by its own)
        self.patience = _PATIENCE
        # (from each gap's own start, where the intensities do not change
        # with time and the gaps are so far from 0 that they would lose
        # digits)
        low, high = data.x[rows - 1], data.x[rows]
        far = np.spacing(np.maximum(np.abs(low), np.abs(high)))
        since: Any = 0.0
        if not len(data.cuts) and np.any(far > 1e-13 * (high - low)):
            since = low
        self.t0 = (data.x[rows - 1] - since) / scale
        self.t1 = (data.x[rows] - since) / scale
        self.U = U[rows - 1]
        self.kind = data.kind[rows]
        self.emit = data.obs[rows].astype(float)
        unit = data.unit[rows]
        self.n_units = int(data.unit.max()) + 1
        firsts = data.first_rows()
        self.alpha0 = data.obs[firsts].astype(float)
        # the position of each gap in its unit's sequence
        start = np.searchsorted(rows, firsts, side="left")
        counts = np.diff(np.r_[start, rows.size])
        pos = np.arange(rows.size) - np.repeat(start, counts)
        self.layers = [
            (np.flatnonzero(pos == j), unit[pos == j])
            for j in range(int(pos.max()) + 1 if pos.size else 0)
        ]
        self.n_obs = int(rows.size)
        self._cache: dict = {}
        self._hess: dict = {}
        self._scores: tuple = (None, None)
        if hidden is not None:
            read = data.readings()
            self.read, self.read0 = read[rows], read[firsts]
            # the covariates that act on each row's reading: its own (a
            # gap's are those of the row that starts it)
            V = hidden.effects.standardise(data.Z)
            self.V, self.V0 = V[rows], V[firsts]
            self.V_initial = hidden.initial_effects.standardise(data.Z[firsts])

    @property
    def n_params(self) -> int:
        """The length of the search vector."""
        extra = 0 if self.hidden is None else self.hidden.n
        return self.engine.layout.P + extra

    def _hidden_parts(self, theta: npt.NDArray, deriv: bool) -> tuple:
        """The emissions of the gaps' rows and of the first rows, and the
        initial probabilities, with their derivatives by the hidden
        parameters."""
        hd = self.hidden
        assert hd is not None
        eta_e, eta_pi = hd.split(theta[self.engine.layout.P :])
        if hd.initial_effects.n:
            # (one row per unit)
            pi, dpi = hd.initial_of(eta_pi, self.V_initial)
        else:
            pi, dpi = hd.initial(eta_pi)
        if hd.effects.n:
            by_row = hmm.emissions_by_row
            return (
                *by_row(hd, eta_e, self.V, self.read, self.emit),
                *by_row(hd, eta_e, self.V0, self.read0, self.alpha0),
                pi,
                dpi,
            )
        E, dE = hd.emission(eta_e)
        dE_ = dE if deriv else None
        emit, demit = hmm.emissions(E, dE_, self.read, self.emit)
        e0, de0 = hmm.emissions(E, dE_, self.read0, self.alpha0)
        return emit, demit, e0, de0, pi, dpi

    def unit_loglik(self, theta: npt.NDArray) -> npt.NDArray:
        Pq = self.engine.layout.P
        M, _ = self.engine.gaps(
            theta[:Pq], self.U, self.t0, self.t1, self.kind, deriv=False
        )
        alpha = self.alpha0.copy()
        emit = self.emit
        ll = np.zeros(self.n_units)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.hidden is not None:
                emit, _, e0, _, pi, _ = self._hidden_parts(theta, False)
                alpha = pi * e0
                c = alpha.sum(axis=1)
                ll += np.log(c)
                alpha = alpha / c[:, None]
            for idx, u in self.layers:
                v = np.matmul(alpha[u][:, None], M[idx])[:, 0] * emit[idx]
                c = v.sum(axis=1)
                ll[u] += np.log(c)
                alpha[u] = v / c[:, None]
        return ll

    def _call_hidden(self, theta: npt.NDArray, deriv: bool) -> tuple:
        """The forward algorithm over the hidden states: the
        log-likelihood and each unit's score by every parameter (the
        intensities' part, the misclassification probabilities' logits
        and the coefficients on them, the initial probabilities' logits
        and the coefficients on those)."""
        hd = self.hidden
        assert hd is not None
        Pq = self.engine.layout.P
        P = Pq + hd.n
        e_end = Pq + hd.n_emit
        M, dM = self.engine.gaps(
            theta[:Pq], self.U, self.t0, self.t1, self.kind, deriv=deriv
        )
        emit, demit, e0, de0, pi, dpi = self._hidden_parts(theta, deriv)
        v = pi * e0
        c = v.sum(axis=1)
        ll = float(np.sum(np.log(c)))
        alpha = v / c[:, None]
        scores: Any = None
        if deriv:
            dv = np.zeros((self.n_units, P, alpha.shape[1]))
            dv[:, Pq:e_end] = pi[..., None, :] * de0
            dv[:, e_end:] = (dpi if dpi.ndim == 3 else dpi[None]) * e0[
                :, None, :
            ]
            dc = dv.sum(axis=2)
            scores = dc / c[:, None]
            dalpha = (
                dv / c[:, None, None] - alpha[:, None, :] * scores[:, :, None]
            )
        for idx, u in self.layers:
            e = emit[idx]
            a = alpha[u]
            w = np.matmul(a[:, None], M[idx])[:, 0]
            v = w * e
            c = v.sum(axis=1)
            ll += float(np.sum(np.log(c)))
            a_new = v / c[:, None]
            if deriv:
                dw = np.matmul(dalpha[u], M[idx])
                dw[:, :Pq] += np.matmul(a[:, None, None, :], dM[idx])[:, :, 0]
                dv = dw * e[:, None, :]
                dv[:, Pq:e_end] += w[:, None, :] * demit[idx]
                dc = dv.sum(axis=2)
                scores[u] += dc / c[:, None]
                dalpha[u] = (
                    dv / c[:, None, None]
                    - a_new[:, None, :] * (dc / c[:, None])[:, :, None]
                )
            alpha[u] = a_new
        return ll, scores

    def __call__(self, theta: npt.NDArray, deriv: bool = True) -> tuple:
        theta = np.asarray(theta, dtype=float)
        key = (theta.tobytes(), deriv)
        if key in self._cache:
            return self._cache[key]
        P = self.engine.layout.P
        if self.hidden is not None:
            with np.errstate(all="ignore"):
                ll, unit_scores = self._call_hidden(theta, deriv)
            g = np.zeros(self.n_params)
            if deriv:
                g = unit_scores.sum(axis=0)
                self._scores = (theta.tobytes(), unit_scores)
            out = (-ll if np.isfinite(ll) else np.inf, -g if deriv else None)
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[key] = out
            return out
        with np.errstate(all="ignore"):
            M, dM = self.engine.gaps(
                theta, self.U, self.t0, self.t1, self.kind, deriv=deriv
            )
            alpha = self.alpha0.copy()
            dalpha = np.zeros((self.n_units, P, alpha.shape[1]))
            ll = 0.0
            g = np.zeros(P)
            scores: Any = np.zeros((self.n_units, P)) if deriv else None
            for idx, u in self.layers:
                e = self.emit[idx]
                v = np.matmul(alpha[u][:, None], M[idx])[:, 0] * e
                c = v.sum(axis=1)
                ll += float(np.sum(np.log(c)))
                if deriv:
                    a = alpha[u]
                    dv = (
                        np.matmul(dalpha[u], M[idx])
                        + np.matmul(a[:, None, None, :], dM[idx])[:, :, 0]
                    ) * e[:, None, :]
                    dc = dv.sum(axis=2)
                    scores[u] += dc / c[:, None]
                    a_new = v / c[:, None]
                    dalpha[u] = (
                        dv / c[:, None, None]
                        - a_new[:, None, :] * (dc / c[:, None])[:, :, None]
                    )
                    alpha[u] = a_new
                else:
                    alpha[u] = v / c[:, None]
        if deriv:
            g = scores.sum(axis=0)
            self._scores = (theta.tobytes(), scores)
        out = (-ll if np.isfinite(ll) else np.inf, -g if deriv else None)
        if len(self._cache) > 8:
            self._cache.clear()
        self._cache[key] = out
        return out

    def with_slope(self, theta: npt.NDArray) -> tuple:
        """What a call gives, the negative log-likelihood and its gradient,
        with the gradient from one pass back over the visits
        (:meth:`_Engine.traced`): the same to rounding, several times faster,
        and with no score of each unit. A search of a bound takes it; a fit
        does not, whose path would change by that rounding."""
        theta = np.asarray(theta, dtype=float)
        key = (theta.tobytes(), "back")
        if key not in self._cache:
            with np.errstate(all="ignore"):
                found = self._back(theta)
            if found is None:
                return self(theta)
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[key] = found
        return self._cache[key]

    def _back(self, theta: npt.NDArray) -> tuple | None:
        """:meth:`with_slope`; ``None`` where the rates are too large for it,
        or the likelihood is 0."""
        Pq = self.engine.layout.P
        traced = self.engine.traced(
            theta[:Pq], self.U, self.t0, self.t1, self.kind
        )
        if traced is None:
            return None
        M, back = traced
        hd, emit, v = self.hidden, self.emit, self.alpha0
        if hd is not None:
            parts = self._hidden_parts(theta, True)
            emit, demit, e0, de0, pi, dpi = parts
            v = pi * e0
        first = np.ones(self.n_units)
        if hd is not None:
            first = v.sum(axis=1)
        ll = float(np.sum(np.log(first)))
        alpha = v / first[:, None]
        # each visit's: the states before it (scaled), their chances after
        # the gap and what is seen, and its share of the likelihood
        steps = []
        for idx, u in self.layers:
            a = alpha[u]
            w = np.matmul(a[:, None], M[idx])[:, 0]
            v = w * emit[idx]
            c = v.sum(axis=1)
            ll += float(np.sum(np.log(c)))
            alpha[u] = v / c[:, None]
            steps.append((idx, u, a, w, c))
        if not np.isfinite(ll):
            return None
        W = np.zeros(M.shape)
        g = np.zeros(self.n_params)
        # the likelihood of what is seen after each visit, by the state at it
        later = np.ones(alpha.shape)
        for idx, u, a, w, c in reversed(steps):
            seen = later[u] / c[:, None]
            if hd is not None:
                g[Pq : Pq + hd.n_emit] += np.einsum(
                    "npk,nk->p", demit[idx], w * seen
                )
            seen = seen * emit[idx]
            W[idx] = a[:, :, None] * seen[:, None, :]
            later[u] = np.matmul(M[idx], seen[:, :, None])[:, :, 0]
        if hd is not None:
            seen = later / first[:, None]
            start = pi[..., None, :] * de0
            g[Pq : Pq + hd.n_emit] += np.einsum("npk,nk->p", start, seen)
            by = dpi if dpi.ndim == 3 else dpi[None]
            g[Pq + hd.n_emit :] = np.einsum(
                "npk,nk->p", by * e0[:, None, :], seen
            )
        g[:Pq] = back(W)
        if not np.all(np.isfinite(g)):
            return None
        return -ll, -g

    def fun(self, theta: npt.NDArray) -> float:
        return self(theta, deriv=False)[0]

    def scores(self, theta: npt.NDArray) -> npt.NDArray:
        """``(units, P)``: each unit's score (gradient of its
        log-likelihood)."""
        theta = np.asarray(theta, dtype=float)
        if self._scores[0] != theta.tobytes():
            self._cache.pop((theta.tobytes(), True), None)
            self(theta, deriv=True)
        return self._scores[1]

    def jac(self, theta: npt.NDArray) -> npt.NDArray:
        return self(theta, deriv=True)[1]

    def hess(self, theta: npt.NDArray) -> npt.NDArray:
        """Central differences of the exact gradient."""
        theta = np.asarray(theta, dtype=float)
        key = theta.tobytes()
        if key not in self._hess:
            self._hess = {key: self._differences(theta)}
        return self._hess[key]

    def _differences(self, theta: npt.NDArray) -> npt.NDArray:
        P = theta.size
        h = 1e-5 * np.maximum(np.abs(theta), 1.0)
        H = np.empty((P, P))
        for j in range(P):
            e = np.zeros(P)
            e[j] = h[j]
            H[:, j] = (self.jac(theta + e) - self.jac(theta - e)) / (2 * h[j])
        return 0.5 * (H + H.T)


def _crude_start(data: _PanelData, scale: float) -> npt.NDArray:
    """msm's crude start: each allowed move seen between two visits, over
    the time spent in its 'from' state (taken as the state at the start
    of each gap); half a move where none was seen."""
    tm = data.tm
    rows = data.intervals()
    single = data.obs.sum(axis=1) == 1
    a = np.argmax(data.obs[rows - 1], axis=1)
    b = np.argmax(data.obs[rows], axis=1)
    ok = single[rows - 1] & single[rows]
    dt = (data.x[rows] - data.x[rows - 1]) / scale
    K = tm.n_states
    time_in = np.bincount(a[single[rows - 1]], dt[single[rows - 1]], K)
    total = float(np.sum(dt)) or 1.0
    out = np.empty(tm.n_transitions)
    for h, (fa, fb) in enumerate(zip(tm.from_index(), tm.to_index())):
        n = float(np.sum(ok & (a == fa) & (b == fb)))
        t = time_in[fa] if time_in[fa] > 0 else total
        out[h] = max(n, 0.5) / t
    return np.log(out)


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------
@names_its_missing_bounds
class _PanelMultiStateBase(ParameterBoundsMixin, SerialisableMixin):
    """What the panel-data multi-state models share."""

    _regression = False

    #: The states and the allowed transitions.
    transitions: TransitionMatrix
    #: The covariates' names (none for :class:`PanelMultiState`).
    covariate_names: list
    #: For each covariate, whether one coefficient serves every
    #: transition.
    shared: tuple
    #: The columns of ``Z`` that act on the intensities (None for all).
    _on_intensities: npt.NDArray | None = None
    #: The times at which the intensities change (``pci``), if any.
    pci: tuple
    #: The absorbing states whose entry times are exact.
    exact_entry: tuple
    #: The codes of ``s`` that stand for a set of states.
    censored: dict
    #: The earliest visit: the default start of a prediction.
    start: float
    #: The last visit.
    last: float
    #: What the fit reached (see ``surpyval.utils.no_maximum``). A panel
    #: likelihood can have more than one peak. Of trial fits with states
    #: recorded wrongly, or with a distribution for each transition, that
    #: ended ``"not proven"``, about 1 in 80 was below a better answer, which
    #: ``maximum_check()`` finds by starting the search from other values.
    maximum: str
    #: The most the log-likelihood can be below its maximum, where that is
    #: proven (``maximum`` ``"verified"``); else ``None``.
    maximum_gap: "float | None" = None
    # The intensities and probabilities whose best value is an end of their
    # range, by name, and that end; None where there is none.
    _at_edge: "dict | None" = None
    #: The number of gaps between visits (the likelihood's factors).
    n_obs: int

    #: The misclassification structure and the initial probabilities
    #: (None where every visit records the true state).
    _hidden: hmm.Hidden | None = None
    _theta: npt.NDArray
    _cov_theta: npt.NDArray | None
    #: Whether the information matrix at the estimate was finite (when it
    #: was not, or was not positive definite, ``_cov_theta`` is ``None``).
    _information_finite: bool = True
    _neg_ll: float
    _scale: float
    _mean: npt.NDArray
    _sd: npt.NDArray
    _kept: npt.NDArray
    _p0: npt.NDArray
    _data: _PanelData

    # -- fitting ------------------------------------------------------------

    @classmethod
    def _fit(
        cls,
        data: _PanelData,
        covariate_names: list,
        shared: Any,
        hidden: hmm.Hidden | None = None,
        on_intensities: npt.NDArray | None = None,
    ) -> Any:
        from surpyval.univariate.parametric.fitters import is_local_minimum
        from surpyval.univariate.regression._aliasing import (
            aliased_columns,
            covariate_columns,
            warn_aliased,
        )
        from surpyval.utils.warnings import ignoring_warnings

        rows = data.intervals()
        if rows.size == 0:
            raise ValueError(
                "No unit has two visits: the model learns from the change "
                "(or not) of state between a unit's visits, so each unit "
                "needs at least two rows."
            )
        shared_cols = _shared_columns(shared, covariate_names)
        Zi = data.Z[rows - 1]
        if on_intensities is not None:
            Zi = Zi[:, on_intensities]
        p = Zi.shape[1]
        mean = Zi.mean(axis=0) if p else np.zeros(0)
        centred = Zi - mean
        constant = np.ptp(Zi, axis=0) == 0 if p else np.zeros(0, bool)
        aliased = (
            aliased_columns(centred.T @ centred, Zi, constant)
            if p
            else np.zeros(0, dtype=int)
        )
        kept = np.setdiff1d(np.arange(p), aliased)
        named = covariate_names != [f"z{j}" for j in range(data.Z.shape[1])]
        titles = covariate_names if named else None
        if aliased.size:
            with covariate_columns(titles):
                warn_aliased(
                    (
                        aliased
                        if on_intensities is None
                        else on_intensities[aliased]
                    ),
                    "constant, or a combination of the other columns, over "
                    "the gaps between visits",
                )
        sd = Zi[:, kept].std(axis=0) if kept.size else np.zeros(0)
        sd = np.where(sd > 0, sd, 1.0)
        scale = float(np.mean(data.x[rows] - data.x[rows - 1]))

        out = cls()
        out.transitions = data.tm
        out.covariate_names = list(covariate_names)
        out.shared = tuple(
            j in shared_cols for j in range(len(covariate_names))
        )
        out._on_intensities = on_intensities
        out.pci = data.cuts
        out.exact_entry = data.exact_entry
        out.censored = dict(data.censored)
        out._data = data
        out._scale = scale
        out._mean = mean[kept]
        out._sd = sd
        out._kept = kept if on_intensities is None else on_intensities[kept]
        if hidden is not None:
            hidden = _initial_support(hidden, data)
            hidden, *without = hidden.with_effects_fitted(
                data.Z, data.readings(), data.first_rows()
            )
            for lost, where in zip(
                without,
                (
                    "over the readings that inform the misclassification "
                    "probabilities {} it is to act on",
                    "over the units' first visits, for the initial "
                    "probabilities {} it is to act on",
                ),
            ):
                if not lost:
                    continue
                keys = ", ".join(repr(effect_label(data.tm, k)) for k in lost)
                with covariate_columns(titles):
                    warn_aliased(
                        np.unique(np.concatenate(list(lost.values()))),
                        "constant, or a combination of the other columns, "
                        + where.format(keys),
                    )
        out._hidden = hidden
        out._setup()
        lik = out._likelihood()

        Pq = out._layout.P
        theta0 = np.zeros(lik.n_params)
        theta0[: data.tm.n_transitions] = _crude_start(data, scale)
        if hidden is not None:
            firsts = data.obs[data.first_rows()].astype(float)
            theta0[Pq:] = hidden.start(
                (firsts / firsts.sum(axis=1, keepdims=True)).sum(axis=0)
            )
        bad = ~np.isfinite(lik.unit_loglik(theta0))
        if np.any(bad) and hidden is not None:
            units = [data.ids[k] for k in np.flatnonzero(bad)[:5]]
            raise ValueError(
                f"{int(bad.sum())} unit(s) have visits the model cannot "
                f"explain (the first: {units!r}): no path of true states "
                "allowed by 'transitions', read as 'misclassification' "
                "allows from a first state 'initial_probabilities' gives, "
                "leads to their rows. Give the first states' "
                "probabilities (initial_probabilities='estimate', or "
                "values), allow the readings in 'misclassification' or "
                "the moves in 'transitions', or correct the data."
            )
        if np.any(bad):
            units = [data.ids[k] for k in np.flatnonzero(bad)[:5]]
            raise ValueError(
                f"{int(bad.sum())} unit(s) have visits the allowed "
                f"transitions cannot explain (the first: {units!r}): a "
                "later state cannot be reached from an earlier one, or an "
                "exactly timed move is not an allowed transition. Correct "
                "the data, or allow the moves in 'transitions'."
            )
        if hidden is not None:
            _refuse_separated(lik, theta0, Pq, hidden, data, covariate_names)
        else:
            _constant_rates.refuse(
                data, out._gap_design(False), out.covariance_names
            )
        n_obs = lik.n_obs
        passed: list[float] = [-np.inf]  # (what is higher, and ran off)
        usual = _Usual(out, lik, passed)
        once = one_search_active()
        theta = _searched(
            lik,
            theta0,
            () if once else _other_starts(hidden, theta0, Pq),
            usual,
        )
        if not once:
            theta = _second_look(lik, theta, theta0, data, out._layout, usual)
        H = out._layout.H
        if not once and (
            _ever_faster(lik, theta, data.tm, H)
            or (Pq == H and np.any(_run_offs(lik, theta[:Pq], H)[1]))
        ):
            theta = _slower_end(lik, theta, H, usual)
        maximum = reached(True)
        names = data.tm.transition_names()
        to_0, to_inf, _ = _run_offs(lik, theta[:Pq], H)
        runaway = [names[h] for h in np.flatnonzero(to_0 | to_inf)]
        edge = [] if hidden is None else out._hidden_edge(theta)
        by_effect = [] if hidden is None else hidden.by_an_effect(edge)
        without_end = out._without_end(lik, theta)
        faster = False
        out._theta, out._neg_ll = theta, float(lik.fun(theta))
        if without_end or not runaway:
            # (a proof settles it: a coefficient far out can be the best one)
            out.maximum_gap = out._proven_gap(lik)
        if out.maximum_gap is not None:
            maximum = reached(True, proven=True)
        elif (runaway or edge) and not without_end:
            theta, maximum = out._at_the_ends(lik, theta, to_0)
        elif without_end:
            edge = by_effect
            maximum = "no finite maximum"
        else:
            with np.errstate(all="ignore"), ignoring_warnings():
                ok = is_local_minimum(
                    lik.fun, lik.jac, lik.hess, theta, obj_scale=n_obs
                )
            faster = _ever_faster(lik, theta, data.tm, H)
            if (
                faster
                and _constant_rates.has_maximum(data, out._gap_design(False))[
                    0
                ]
            ):
                # (there is a best one, no more than next to nothing above)
                faster = False
            if faster:
                maximum = "no finite maximum"
            elif not ok:
                maximum = "unverified"
        out._say_reached(maximum, runaway, edge, faster)
        out.n_obs = n_obs
        out._theta = theta
        out._neg_ll = float(lik.fun(theta))
        if maximum == reached(True):
            # (with what is held at an end of its range)
            out.maximum_gap = out._proven_gap(lik)
            maximum = reached(True, proven=out.maximum_gap is not None)
        out.maximum = _beside(maximum, max(passed) + out._neg_ll)
        information = lik.hess(theta)
        out._information_finite = bool(np.all(np.isfinite(information)))
        out._cov_theta = out._inverse(information)
        return out

    def _say_reached(
        self, maximum: str, runaway: list, edge: list, faster: bool
    ) -> None:
        """The warning of a fit that reached no ``maximum``: which moves are
        ``runaway``, which probabilities at an ``edge``, or that all moves
        are ever ``faster``."""
        hidden = self._hidden
        if faster:
            warn_no_maximum(
                "the intensities of all moves rise together: the likelihood "
                "is no lower with rates without end, by which each visit "
                "forgets the one before and only the shares of the states "
                "seen count, and searches from slower rates found none that "
                "are better",
                "The estimates, their standard errors and bounds are "
                "meaningless",
                "take visits closer together, or leave out a transition",
            )
        elif maximum == "no finite maximum" and edge and not runaway:
            edges = ", ".join(repr(n) for n in edge)
            some = ""
            fixes = []
            if any("recorded as" in n for n in edge):
                fixes.append(
                    "leave the pair out of 'misclassification', or hold "
                    "its probability at a value (a dict)"
                )
                if hidden is not None and hidden.effects.n:
                    some = " for some covariate values"
                    fixes[-1] += (
                        ", or leave the covariate that takes it there out "
                        "of 'misclassification_covariates'"
                    )
            if any("initial" in n for n in edge):
                fixes.append("give 'initial_probabilities' as values")
                if hidden is not None and hidden.initial_effects.n:
                    some = " for some covariate values"
                    fixes[-1] += (
                        ", or leave the covariate that takes it there out "
                        "of 'initial_covariates'"
                    )
            warn_no_maximum(
                (
                    f"the probabilities {edges} run"
                    if len(edge) > 1
                    else f"the probability {edges} runs"
                )
                + f" to 0{some}: the likelihood keeps rising as it does",
                "The estimates of those parameters, their standard errors "
                "and bounds are meaningless",
                "; ".join(fixes),
            )
        elif maximum == "no finite maximum":
            what = (
                f"the intensity of {', '.join(runaway)} runs to 0 or to "
                "infinity (for every unit, or for some covariate values or "
                "periods)"
                if runaway
                else "a covariate or period effect runs off to infinity"
            )
            warn_no_maximum(
                f"{what}: the data support no finite rate of that move",
                "The estimates of those parameters, their standard errors "
                "and bounds are meaningless",
                "leave the transition out of 'transitions', or the "
                "covariate or period out of the model",
            )
        elif maximum == "unverified":
            warn_unverified("The panel multi-state fit")
        elif self._at_edge is not None:
            warn_at_an_end(
                self._at_edge,
                "the likelihood of the visits is highest there",
            )

    def _without_end(self, lik: _Likelihood, theta: npt.NDArray) -> bool:
        """Whether the search vector ``theta`` runs to where the likelihood
        has no maximum. A rate or a probability can be 0. Only an effect of a
        covariate or a period that grows without end to take it there, or a
        rate that does, leaves the likelihood with none."""
        P, H = self._layout.P, self._layout.H
        to_0, to_inf, effect = _run_offs(lik, theta[:P], H)
        if effect or np.any(to_inf) or (P > H and np.any(to_0)):
            return True
        hidden = self._hidden
        return hidden is not None and bool(
            hidden.by_an_effect(self._hidden_edge(theta))
        )

    def _gap_design(self, standardised: bool) -> Any:
        """The design of the log intensities of a
        ``_constant_rates.GapRows``, in the search vector's order, with the
        covariates standardised as they are searched or as they were given;
        ``None`` for the same intensities for every unit at every time."""
        layout, Z = self._layout, self._data.Z
        if layout.P == layout.H:
            return None
        U = self._standardise(Z) if standardised else Z[:, self._kept]
        return lambda gaps: layout.design(U[gaps.visit], gaps.period)

    def _proven_gap(self, lik: _Likelihood) -> float | None:
        """The most that the log-likelihood can be above the fit's, where it
        is proven that that is next to nothing (:mod:`._constant_rates`);
        ``None`` where it is not. A few passes over the visits."""
        if self._hidden is not None:
            return None
        data, theta, unit = self._data, self._theta, np.log(self._scale)
        design = self._gap_design(True)
        if design is None:
            log_q = np.where(theta <= -hmm.END_LOGIT, -np.inf, theta - unit)
            gap = _constant_rates.gap_of(data, np.exp(log_q))
        elif self._at_edge is None:
            gap = _constant_rates.regression_gap(
                data, design, theta, lambda gaps: -unit
            )
        else:
            gap = None
        lengths = _constant_rates.gap_lengths(data)
        if gap is None and lengths is not None and self._curves_down(lik):
            ends = data.intervals()
            key = [lengths[:, None], data.Z[ends - 1][:, self._kept]]
            if len(data.cuts):
                key += [data.x[ends - 1][:, None], data.x[ends][:, None]]
            groups = np.unique(np.hstack(key), axis=0, return_inverse=True)[1]
            gap = _constant_rates.shares_gap(
                data, np.ravel(groups), -self._neg_ll
            )
        return proven(gap, self._neg_ll)

    def _curves_down(self, lik: _Likelihood) -> bool:
        """Whether the log-likelihood curves down at the fit in every
        direction of what is not held at an end: by more than a log
        intensity that has all but run off leaves of it."""
        free = np.setdiff1d(np.arange(self._theta.size), self._held_places())
        information = lik.hess(self._theta)[np.ix_(free, free)]
        return bool(
            np.all(np.isfinite(information))
            and np.all(np.linalg.eigvalsh(information) > 1e-3)
        )

    def _inverse(self, information: npt.NDArray) -> npt.NDArray | None:
        """The inverse of the ``information``, or ``None``. The places held
        on an end have rows of 0 in it: the others are as they are with those
        known."""
        if self._at_edge is None:
            return _inverse_information(information)
        out = np.zeros_like(information)
        free = np.setdiff1d(np.arange(out.shape[0]), self._held_places())
        if free.size:
            part = _inverse_information(information[np.ix_(free, free)])
            if part is None:
                return None
            out[np.ix_(free, free)] = part
        return out

    def _held_places(self) -> npt.NDArray:
        """The places in the search vector held on an end of the range."""
        return np.flatnonzero(np.abs(self._theta) >= hmm.END_LOGIT)

    def _at_the_ends(
        self, lik: _Likelihood, theta: npt.NDArray, to_0: npt.NDArray
    ) -> tuple[npt.NDArray, str]:
        """The search vector ``theta`` with the intensities ``to_0``, and the
        hidden model's probabilities that have run off, held at the ends they
        ran to (``_at_edge``), the rest taken to their best values there, and
        what that is: a maximum where the rest pass the checks of any fit and
        the likelihood does not rise as one held comes off its end. Where it
        does, ``theta`` as the search left it, not verified."""
        from surpyval.multistate._panel_bounds import slopes_off_the_ends
        from surpyval.univariate.parametric.fitters import (
            OPTIMUM_GTOL,
            is_local_minimum,
        )
        from surpyval.utils.warnings import ignoring_warnings

        P = self._layout.P
        names = self.transitions.transition_names()
        searched, theta = theta, np.array(theta, dtype=float)
        zeros = np.flatnonzero(to_0)
        ends = {f"{names[h]}: intensity": 0.0 for h in zeros}
        theta[zeros] = -hmm.END_LOGIT
        if self._hidden is not None:
            theta[P:], more = self._hidden.at_the_ends(theta[P:])
            ends.update(more)
        self._theta, self._at_edge = theta, ends
        rest = _Rest(lik, theta, self._held_places())
        with np.errstate(all="ignore"), ignoring_warnings():
            v = _newton_polish(rest, rest.start)
            passed = v.size == 0 or is_local_minimum(
                rest.fun, rest.jac, rest.hess, v, obj_scale=lik.n_obs
            )
            self._theta = rest.whole(v)
            if self._hidden is not None:
                self._theta[P:], _ = self._hidden.at_the_ends(self._theta[P:])
            slopes = slopes_off_the_ends(self)
        if not np.all(slopes > -OPTIMUM_GTOL * lik.n_obs):
            self._at_edge = None
            return searched, "unverified"
        return self._theta, reached(passed)

    def _setup(self) -> None:
        d = self._data
        tm = self.transitions
        self._layout = _Layout(
            tm.n_transitions,
            tuple(self.shared[j] for j in self._kept),
            int(self._kept.size),
            len(self.pci) + 1,
        )
        self._engine = _Engine(
            tm,
            self._layout,
            np.asarray(self.pci) / self._scale,
            1.0 / self._scale,
        )
        firsts = d.first_rows()
        counts = d.obs[firsts].sum(axis=0).astype(float)
        self._p0 = counts / counts.sum()
        self.start = float(np.min(d.x[firsts]))
        self.last = float(np.max(d.x))

    def _standardise(self, Z: npt.NDArray) -> npt.NDArray:
        return (Z[:, self._kept] - self._mean) / self._sd

    def _likelihood(self) -> _Likelihood:
        return _Likelihood(
            self._data,
            self._engine,
            self._standardise(self._data.Z),
            self._scale,
            self._hidden,
        )

    def _hidden_edge(self, theta: npt.NDArray) -> list[str]:
        """What of the hidden model's probabilities has run off at the
        search vector ``theta`` (``Hidden.runaway``)."""
        assert self._hidden is not None
        return self._hidden.runaway(
            theta[self._layout.P :],
            self._data.Z,
            self._data.readings(),
            self._data.first_rows(),
        )

    @property
    def _n_params(self) -> int:
        """The number of fitted parameters."""
        extra = 0 if self._hidden is None else self._hidden.n
        return self._layout.P + extra

    @property
    def _theta_q(self) -> npt.NDArray:
        """The intensities' part of the search vector (log intensities,
        coefficients, period effects)."""
        return self._theta[: self._layout.P]

    def _pad(self, g: npt.NDArray) -> npt.NDArray:
        """A gradient by the intensities' part, as one by every
        parameter (0 for the hidden model's probabilities)."""
        extra = self._n_params - self._layout.P
        if not extra:
            return g
        return np.concatenate([g, np.zeros(g.shape[:-1] + (extra,))], axis=-1)

    # -- parameters ---------------------------------------------------------

    @property
    def states(self) -> tuple:
        """The states, in order."""
        return self.transitions.states

    @property
    def misclassification(self) -> tuple:
        """The pairs ``(true state, recorded state)`` a visit can
        confuse; empty where every visit records the true state."""
        if self._hidden is None:
            return ()
        states = self.states
        return tuple((states[r], states[o]) for r, o in self._hidden.pairs)

    @property
    def initial_probabilities(self) -> npt.NDArray:
        """The probability of each state at a unit's first visit, in the
        order of :attr:`states`, and the default start of a prediction.
        With ``misclassification`` they are the model's (given, or
        estimated); without, the model is conditional on each unit's
        first state and these are the shares of the first states
        seen. Where covariates act on them (``initial_covariates``) they
        are those at ``Z = 0``."""
        hd = self._hidden
        if hd is None:
            return self._p0
        return hd._initial_at_0(hd.split(self._theta[self._layout.P :])[1])[0]

    def _needs_hidden(self, method: str) -> hmm.Hidden:
        if self._hidden is None:
            raise ValueError(
                f"{method} is for a model fitted with 'misclassification': "
                "this one takes every visit's state as the true state, so "
                "it has no misclassification probabilities."
            )
        return self._hidden

    def misclassification_matrix(self) -> npt.NDArray:
        """
        The fitted misclassification matrix (``(K, K)``, rows summing
        to 1): element ``[r, o]`` is the probability that a visit of a
        unit truly in state ``r`` records state ``o`` (R ``msm``'s
        ``ematrix.msm``). The diagonal is the probability of a correct
        reading. Refused for a model fitted without
        ``misclassification``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "ok",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     misclassification={("worn", "ok"): 0.1},
        ... )
        >>> model.misclassification_matrix()
        array([[1. , 0. , 0. ],
               [0.1, 0.9, 0. ],
               [0. , 0. , 1. ]])
        """
        return self._emission("misclassification_matrix", None)[0]

    def _emission(self, method: str, Z: Any) -> tuple:
        """The misclassification matrix at the covariate row ``Z`` (None:
        0 in every covariate), and its derivatives by the emissions' part
        of the search vector, for ``method``."""
        hd = self._needs_hidden(method)
        eta_e = hd.split(self._theta[self._layout.P :])[0]
        if not hd.effects.n:
            return hd.emission(eta_e)
        if Z is None:
            return hd._emission_at_0(eta_e)
        E, dE = hd.emission_at(eta_e, Z)
        return E[0], dE[0]

    def misclassification_matrix_se(self) -> npt.NDArray:
        """
        The standard errors of :meth:`misclassification_matrix`, by the
        delta method: 0 for a probability held at a value (and for a
        state always read correctly), NaN where the information is
        singular (with a warning saying why).

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "ok",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     misclassification={("worn", "ok"): 0.1},
        ... )
        >>> model.misclassification_matrix_se()
        array([[0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.]])
        """
        return self._misclassification_se(None)

    def _misclassification_se(self, Z: Any) -> npt.NDArray:
        """:meth:`misclassification_matrix_se` at the covariate row
        ``Z``."""
        _, dE = self._emission("misclassification_matrix_se", Z)
        hd = self._needs_hidden("misclassification_matrix_se")
        Pq = self._layout.P
        K = self.transitions.n_states
        if hd.n_e == 0:
            return np.zeros((K, K))
        if self._cov_theta is None:
            out = np.where(np.any(dE != 0, axis=0), np.nan, 0.0)
            self._warn_no_covariance(
                "The standard errors of the misclassification probabilities "
                "are",
                " for each estimated probability",
            )
            return out
        cov = self._cov_theta[Pq : Pq + hd.n_emit, Pq : Pq + hd.n_emit]
        var = np.einsum("akl,ab,bkl->kl", dE, cov, dE)
        return np.sqrt(np.maximum(var, 0.0))

    def viterbi(self) -> Any:
        """
        The most likely path of true states behind each unit's rows, by
        the Viterbi algorithm (R ``msm``'s ``viterbi.msm``): the one
        sequence of states at the unit's visits with the highest
        probability given everything recorded for it, under the fitted
        model.

        With ``misclassification`` it says where a recorded state was
        probably a misreading. Without, a visit's state is the truth and
        the path only fills in the visits that saw a set of states
        (``censored``).

        Returns
        -------
        pandas.DataFrame
            One row per visit, sorted by unit and time: the unit ``i``,
            the time ``x``, what was recorded ``s`` and the most likely
            true ``state``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "ok",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     misclassification={("worn", "ok"): 0.1},
        ... )
        >>> model.viterbi()[4:7]
           i    x     s state
        4  2  0.0    ok    ok
        5  2  1.0  worn  worn
        6  2  2.0    ok  worn
        """
        import pandas as pd

        d = self._data
        lik = self._likelihood()
        path = _viterbi(lik, self._theta)
        states = np.empty(len(self.states), dtype=object)
        states[:] = list(self.states)
        return pd.DataFrame(
            {
                "i": [d.ids[u] for u in d.unit],
                "x": d.x,
                "s": d.labels,
                "state": states[path],
            }
        )

    def _reported_map(self) -> tuple[npt.NDArray, npt.NDArray]:
        """``(A, b)``: the reported parameters on their log / coefficient
        scale are ``A @ theta + b`` (log intensities at ``Z = 0`` per unit
        time, coefficients per unit of each covariate, period log
        ratios)."""
        L = self._layout
        H = L.H
        A = np.eye(L.P)
        b = np.zeros(L.P)
        b[:H] = -np.log(self._scale)
        for c in range(L.n_cov):
            idx = L.cov_index[c]
            for h in range(H):
                A[h, idx[h]] -= self._mean[c] / self._sd[c]
            for k in np.unique(idx):
                A[k, k] = 1.0 / self._sd[c]
        return A, b

    def _phi(self, theta: npt.NDArray | None = None) -> npt.NDArray:
        A, b = self._reported_map()
        return A @ (self._theta_q if theta is None else theta) + b

    @property
    def params(self) -> npt.NDArray:
        """The fitted parameters, named by :attr:`parameter_names`: each
        transition's intensity (at ``Z = 0`` and in the first period,
        moves per unit of time), then the covariates' coefficients (log
        intensity ratios per unit of each covariate), then each later
        period's log intensity ratios. With ``misclassification``, then
        the estimated misclassification probabilities (at ``Z = 0``), the
        covariates' coefficients on them (log odds ratios, against a
        correct reading, per unit of each covariate), the estimated
        initial probabilities (at ``Z = 0``) and the coefficients on them
        (log odds ratios, against the first state a unit could start
        in)."""
        phi = self._phi()
        H = self._layout.H
        out = np.r_[np.exp(phi[:H]), phi[H:]]
        if self._hidden is not None:
            eta = self._theta[self._layout.P :]
            out = np.r_[out, self._hidden.reported(eta)]
        return out

    @property
    def parameter_names(self) -> list[str]:
        """The names of :attr:`params`: ``"<from> -> <to>: intensity"``,
        ``"<from> -> <to>: <covariate>"`` (or ``"<covariate>"`` where it
        is shared) and ``"<from> -> <to>: period [<start>, <end>)"``; with
        ``misclassification``, ``"<true> recorded as <recorded>:
        probability"``, ``"<true> recorded as <recorded>: <covariate>"``
        ``"<state>: initial probability"`` and ``"<state>: initial:
        <covariate>"``."""
        L = self._layout
        names = self.transitions.transition_names()
        out = [f"{t}: intensity" for t in names]
        cov_names = [self.covariate_names[j] for j in self._kept]
        for c in range(L.n_cov):
            if L.shared[c]:
                out.append(cov_names[c])
            else:
                out += [f"{t}: {cov_names[c]}" for t in names]
        cuts = list(self.pci)
        for k in range(1, L.n_periods):
            hi = cuts[k] if k < len(cuts) else np.inf
            out += [f"{t}: period [{cuts[k - 1]:g}, {hi:g})" for t in names]
        if self._hidden is not None:
            out += self._hidden.names()
        return out

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows of :meth:`covariance`: those of
        :attr:`params`."""
        return self.parameter_names

    def _estimates(self) -> npt.NDArray:
        return np.asarray(self.params, dtype=float)

    def _jacobian(self) -> npt.NDArray:
        """d params / d theta."""
        A, _ = self._reported_map()
        H = self._layout.H
        J = A.copy()
        J[:H] *= np.exp(self._phi()[:H])[:, None]
        if self._hidden is not None:
            from scipy.linalg import block_diag

            Pq = self._layout.P
            J = block_diag(J, self._hidden.jacobian(self._theta[Pq:]))
        return J

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of :attr:`params`: the inverse of the observed
        information (the Hessian of the negative log-likelihood, by
        central differences of its exact gradient), carried to the
        reported parameters by the delta method. NaN where the
        information is singular, with a warning saying why.
        """
        out = self._covariance()
        self._warn_no_covariance("The covariance of the parameters is")
        return out

    def _covariance(self) -> npt.NDArray:
        """:meth:`covariance`, with no warning of its own."""
        P = self._n_params
        if self._cov_theta is None:
            return np.full((P, P), np.nan)
        J = self._jacobian()
        out = J @ self._cov_theta @ J.T
        ends = [self.parameter_names.index(n) for n in self._names_at_ends()]
        out[ends], out[:, ends] = np.nan, np.nan
        return out

    def _names_at_ends(self) -> list[str]:
        """The parameters in ``_at_edge``."""
        return [n for n in self.parameter_names if n in (self._at_edge or {})]

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The standard errors of :attr:`params` (NaN, with a warning
        saying why, where the information is singular)."""
        out = self._standard_errors()
        self._warn_no_covariance("The standard errors of the parameters are")
        return out

    def _standard_errors(self) -> npt.NDArray:
        """:meth:`standard_errors`, with no warning of its own."""
        from surpyval.utils.linalg import standard_errors_of

        return standard_errors_of(self._covariance())

    def _is_probability(self) -> npt.NDArray:
        """Which of :attr:`params` are probabilities (a misclassification
        or an initial one), bounded on the logit scale."""
        out = np.zeros(self._n_params, dtype=bool)
        if self._hidden is not None:
            out[self._layout.P :] = self._hidden.is_probability()
        return out

    def _parameter_bounds(self) -> list[tuple]:
        H = self._layout.H
        return [(0, None)] * H + [
            (0, 1) if inside else (None, None)
            for inside in self._is_probability()[H:]
        ]

    def _refuse_aliased(self, name: str) -> None:
        """Refuse a bound on ``name`` where it is a coefficient of a
        column the fit aliased: the fit leaves such a column's
        coefficients out of :attr:`parameter_names` and :attr:`params`
        (they are ``nan`` in ``betas``), so the name is not a parameter,
        and the refusal says why, by every method, in #1936's words."""
        aliased = getattr(self, "aliased", None)
        if aliased is None:
            return
        if name in self._aliased_effects():
            raise ValueError(
                f"The coefficient {name!r} was not estimated: its column of "
                "Z is aliased over the rows that inform that probability, "
                "the readings that could be of its true state or the units' "
                "first visits (constant, or a combination of the other "
                "columns that act on it), so the data say nothing about it "
                "and it has no confidence bound by any method. The fit "
                "leaves such a coefficient out of parameter_names and "
                "params (it is nan in misclassification_betas or "
                "initial_betas). Leave the column out of "
                "'misclassification_covariates' or 'initial_covariates' "
                "there and refit to bound the other parameters."
            )
        transitions = self.transitions.transition_names()
        for j in np.asarray(aliased, dtype=int).tolist():
            column = self.covariate_names[j]
            own = (
                [column]
                if self.shared[j]
                else [f"{t}: {column}" for t in transitions]
            )
            if name in own:
                raise ValueError(
                    f"The coefficient {name!r} was not estimated: covariate "
                    f"column {j} ({column!r}) of Z is aliased (constant, or "
                    "a combination of the other columns over the gaps "
                    "between visits; see model.aliased), so the data say "
                    "nothing about it and it has no confidence bound by any "
                    "method. The fit leaves an aliased column's coefficients "
                    "out of parameter_names and params (they are nan in "
                    "betas). Remove the column from Z, or combine it with "
                    "the columns it repeats, and refit to bound the other "
                    "parameters."
                )

    def _aliased_effects(self) -> list[str]:
        """The names of the coefficients on the misclassification and
        initial probabilities that were asked for and could not be
        estimated."""
        if self._hidden is None:
            return []
        return [
            f"{effect_label(self.transitions, key)}: {self.covariate_names[j]}"
            for key, j in self._hidden.aliased_effects()
        ]

    def _index(self, name: str) -> int:
        names = self.parameter_names
        if name not in names:
            self._refuse_aliased(name)
            raise ValueError(
                f"Unknown parameter {name!r}; the parameters are {names!r}."
            )
        return names.index(name)

    def _refuse_lr_no_maximum(self, name: str) -> None:
        """Refuse ``method='lr'``, before any search, on a fit with no
        finite maximum (``maximum``, kept by ``to_dict``): a
        likelihood-ratio region is measured from the maximum, and there
        is none to measure from (#1980).

        An intensity or a probability at 0 that no covariate or period
        acts on has not run off: the maximum is on that edge (``_at_edge``)
        and the region is taken from there, as
        ``ParametricPanelMultiState``'s is (#1749). With covariates or
        periods, what ran off can be an effect, which has no value on the
        edge to measure a region from.

        The alternative named is the fit's own remedy for what ran off.
        No other method is: ``'wald'`` is ``nan`` where the information
        matrix is not positive definite (#1976) and meaningless for what
        depends on the effect that ran off, the bootstrap's refits run off
        too, and the refit has every method."""
        if getattr(self, "maximum", None) != "no finite maximum":
            return
        hd, H, P = self._hidden, self._layout.H, self._layout.P
        to_0, to_inf, effect = _run_offs(
            self._likelihood(), self._theta[:P], H
        )
        if hd is None and P == H and not np.any(to_inf):
            # (a fit saved before one at 0 was told apart)
            return
        edge = [] if hd is None else self._hidden_edge(self._theta)
        if hd is not None and (effect or np.any(to_0 | to_inf)):
            # (a probability at 0 that no covariate acts on has not run off)
            edge = hd.by_an_effect(edge)
        elif hd is not None:
            # (of a fit saved before those were told apart, all that did)
            edge = hd.by_an_effect(edge) or edge
        fixes = []
        if not edge or effect or np.any(to_0 | to_inf):
            fixes.append(
                "leave the transition, covariate or period that runs off "
                "out of the model"
            )
        if any("recorded as" in n for n in edge):
            fixes.append(
                "leave the misclassification pair whose probability runs "
                "off out of 'misclassification', or hold its probability "
                "at a value (a dict)"
                + (
                    ", or leave the covariate that takes it there out of "
                    "'misclassification_covariates'"
                    if hd is not None and hd.effects.n
                    else ""
                )
            )
        if any("initial" in n for n in edge):
            fixes.append(
                "give 'initial_probabilities' as values"
                + (
                    ", or leave the covariate that takes it there out of "
                    "'initial_covariates'"
                    if hd is not None and hd.initial_effects.n
                    else ""
                )
            )
        raise ValueError(
            f"method='lr' is refused by {bound_owner(self)}.{name} on this "
            "fit: a likelihood-ratio region is measured from the maximum "
            "of the likelihood, and this fit has none (its maximum is "
            "'no finite maximum', as the fit warned). To bound it, "
            + "; and ".join(fixes)
            + ", and refit."
        )

    def _warn_no_wald(self, what: str) -> None:
        """The one warning a Wald bound gives when the fit has no
        covariance (its information matrix is not finite, or not positive
        definite, so every standard error is ``nan``): the bound on
        ``what`` is ``nan``, why, and what to do instead. Nothing when the
        fit has a covariance. The fit warns where the matrix is not
        positive definite, but not where it is not finite, so the words
        here stand on their own."""
        if self._cov_theta is not None:
            return
        from surpyval.utils.linalg import warn_wald_undefined

        reason, advice = self._no_covariance_why()
        warn_wald_undefined(
            what,
            reason,
            advice=advice,
        )

    def _warn_no_covariance(self, subject: str, where: str = "") -> None:
        """The one warning :meth:`covariance`, :meth:`standard_errors`,
        ``occupancy_se`` and :meth:`misclassification_matrix_se` give when
        the fit has no covariance: ``subject`` ("The ... is") is
        undefined, why, and what to do, in the words of
        :meth:`_warn_no_wald`. Nothing when the fit has a covariance."""
        if self._cov_theta is not None:
            return
        reason, advice = self._no_covariance_why()
        warnings.warn(
            f"{subject} undefined: {reason}. nan is returned{where}; "
            f"{advice}.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _no_covariance_why(self) -> tuple[str, str]:
        """Why the fit has no covariance, and what to do: the reason and
        the advice of :meth:`_warn_no_wald` and
        :meth:`_warn_no_covariance`."""
        if getattr(self, "maximum", None) == "no finite maximum":
            advice = (
                "the fit has no finite maximum: leave the transition, "
                "covariate or period that runs off out of the model and "
                "refit"
            )
        else:
            advice = (
                "a transition, covariate or period may have too little "
                "data: simplify the model and refit"
            )
        if self._information_finite:
            reason = (
                "the information matrix of the panel multi-state fit is "
                "not positive definite, so it has no standard errors"
            )
        else:
            reason = (
                "the information matrix of the panel multi-state fit could "
                "not be evaluated at the estimate (it has infinite or nan "
                "entries), so it has no standard errors"
            )
        return reason, advice

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        The confidence bound on one parameter (named as in
        :attr:`parameter_names`). The Wald bound (the default) is on the
        log scale for an intensity, so
        that it stays positive, and on the coefficient's own scale for a
        covariate or period effect (exponentiate those for bounds on the
        intensity ratio).

        ``method`` is the kind of bound: ``'wald'`` (the default) is the
        delta-method interval described above, ``'lr'`` the
        profile-likelihood interval (Cox & Hinkley 1974 §9.3) over every
        parameter, searched on the same scale, and ``'bootstrap'`` the
        percentile interval over ``n_boot`` refits to the subjects drawn
        with replacement, each with every visit it has (seeded by
        ``random_state``; the refits are kept on the model for each
        ``n_boot`` and integer seed); ``'bca'`` is Efron's
        bias-corrected and accelerated (BCa) interval of the same refits
        (Efron 1987), its acceleration from the jackknife over the
        subjects (each left out once). On a fit with no finite maximum
        (``maximum`` is ``"no finite maximum"``), ``'lr'`` is refused here
        and by :meth:`cb` and :meth:`sojourn_cb`: the region is measured
        from the maximum, and the fit has none. An intensity or a
        probability estimated at 0 that no covariate or period acts on is a
        maximum at the end of its range (the fit warns, and the printed
        model names it): ``'wald'`` is ``nan`` for it, with a warning, and
        the ``'lr'`` bound runs from 0 to its upper end.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.param_cb("ok -> worn: intensity").round(3)
        array([0.299, 2.539])
        """
        check_alpha_ci(alpha_ci)
        method = check_bound_method(self, "param_cb", method, _METHODS)
        check_option("bound", bound, BOUNDS)
        self._index(name)  # (an unknown name is refused)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            self._refuse_lr_no_maximum("param_cb")
        if method != "wald":
            from surpyval.multistate import _panel_bounds

            k = self._index(name)
            return self._bounds_by(
                method,
                lambda: _panel_bounds.param_lr(self, k, alpha_ci, bound),
                lambda m: _panel_bounds.param_of(self, m, name),
                float(self.params[k]),
                alpha_ci,
                bound,
                n_boot,
                random_state,
            )
        check_option("bound", bound, BOUNDS)
        k = self._index(name)
        self._warn_no_wald(f"the parameter {name!r}")
        self._warn_at_an_end([name])
        return self._wald_param(k, alpha_ci, bound)

    def _warn_at_an_end(self, names: list[str]) -> None:
        """The warning of a Wald bound on those of the parameters ``names``
        that are at an end of their range, where there is none."""
        from surpyval.utils.linalg import warn_wald_undefined

        at = [n for n in names if n in self._names_at_ends()]
        if at and self._cov_theta is not None:
            ends = self._at_edge or {}
            warn_wald_undefined(
                "the parameter " + ", ".join(repr(n) for n in at),
                "its estimate, "
                + ", ".join(f"{ends[n]:g}" for n in at)
                + ", is the end of its range",
                advice="use method='lr', whose interval starts there",
            )

    def _off_the_ends(
        self,
        p: npt.NDArray,
        se: npt.NDArray,
        flat: npt.NDArray,
        rows: npt.NDArray,
        state: Any,
        start: float,
        from_state: Any,
    ) -> npt.NDArray:
        """The standard errors ``se`` of the occupancies ``p``, ``nan``, with
        one warning, where the occupancy is 0 or 1 only because a parameter
        is at an end of its range: there is no Wald bound on it either."""
        from surpyval.multistate._panel_bounds import off_the_ends
        from surpyval.utils.linalg import warn_wald_undefined

        if self._at_edge is None or self._cov_theta is None:
            return se
        gone, _ = off_the_ends(
            self,
            lambda m: m._occ(flat, rows, state, start, from_state, se=False),
        )
        if not np.any(gone):
            return se
        ends = ", ".join(f"{n!r} is {v:g}" for n, v in self._at_edge.items())
        at = " or ".join(sorted({f"{v:g}" for v in np.ravel(p)[gone]}))
        some = f" at {np.sum(gone)} of the {gone.size} times"
        warn_wald_undefined(
            f"the occupancy of {state!r}" + ("" if np.all(gone) else some),
            f"it is {at} because {ends}, the end of its range",
            advice="use method='lr', whose interval starts there",
        )
        return np.where(gone, np.nan, np.ravel(se))

    def _wald_param(self, k: int, alpha_ci: float, bound: str) -> Any:
        """The Wald bound on parameter ``k`` (:meth:`param_cb`), with no
        warning of its own."""
        from scipy.stats import norm

        est = float(self.params[k])
        cov = self._cov_theta
        if cov is None:
            se = np.nan
        else:
            J = self._jacobian()[k]
            se = float(np.sqrt(max(J @ cov @ J, 0.0)))
        z = norm.ppf(1 - alpha_ci / (2.0 if bound == "two-sided" else 1.0))
        if self.parameter_names[k] in self._names_at_ends():
            lower = upper = np.nan
        elif k < self._layout.H:
            rel = se / est
            lower, upper = est * np.exp(-z * rel), est * np.exp(z * rel)
        elif self._is_probability()[k]:
            # a probability: on the logit scale, inside (0, 1)
            from scipy.special import expit, logit

            with np.errstate(divide="ignore", invalid="ignore"):
                centre = logit(est)
                half = z * se / (est * (1.0 - est))
                lower = float(expit(centre - half))
                upper = float(expit(centre + half))
        else:
            lower, upper = est - z * se, est + z * se
        if bound == "lower":
            return lower
        if bound == "upper":
            return upper
        return np.array([lower, upper])

    def summary(self, alpha_ci: float = 0.05) -> Any:
        """
        Every parameter with its standard error and two-sided Wald
        bounds (as :meth:`param_cb`), and for the covariate and period
        effects the intensity ratio, ``exp`` of the coefficient, with its
        bounds (R ``msm``'s ``hazard.msm``). For a covariate's effect on a
        misclassification probability it is an odds ratio: of that reading
        against a correct one (``odds.msm``); and on an initial
        probability, of that state against the first a unit could start
        in.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.summary().round(3)["estimate"].tolist()
        [0.871, 0.374]
        """
        import pandas as pd

        check_alpha_ci(alpha_ci)
        names = self.parameter_names
        H = self._layout.H
        rows = []
        self._warn_no_wald("every parameter in the summary")
        self._warn_at_an_end(names)
        for k, name in enumerate(names):
            lo, hi = self._wald_param(k, alpha_ci, "two-sided")
            est = float(self.params[k])
            effect = k >= H and not self._is_probability()[k]
            ratio = tuple(np.exp([est, lo, hi])) if effect else (np.nan,) * 3
            rows.append(
                (est, float(self._standard_errors()[k]), lo, hi) + ratio
            )
        return pd.DataFrame(
            rows,
            index=pd.Index(names, name="parameter"),
            columns=[
                "estimate",
                "standard error",
                "lower",
                "upper",
                "ratio",
                "ratio lower",
                "ratio upper",
            ],
        )

    def with_params(self, params: npt.ArrayLike) -> Any:
        """
        A copy of the model with the parameters ``params`` (in the order
        of :attr:`parameter_names`), for predictions at other values. The
        covariance is kept. The log-likelihood, and with it ``aic``, is
        that of ``params``, and ``maximum`` is ``"not applicable"``: they
        are not the answer of a fit.
        """
        import copy

        values = np.asarray(params, dtype=float).ravel()
        P = self._n_params
        if values.size != P:
            raise ValueError(
                f"params holds {P} values, {self.parameter_names}; got "
                f"{values.size}."
            )
        H = self._layout.H
        Pq = self._layout.P
        if np.any(values[:H] <= 0):
            raise ValueError("The intensities in params must be positive.")
        phi = np.r_[np.log(values[:H]), values[H:Pq]]
        A, b = self._reported_map()
        out = copy.copy(self)
        out._theta = np.linalg.solve(A, phi - b)
        if self._hidden is not None:
            out._theta = np.r_[out._theta, self._hidden.eta_of(values[Pq:])]
        out._neg_ll = float(out._likelihood().fun(out._theta))
        out.maximum, out.maximum_gap = "not applicable", None
        return out

    def neg_ll(self) -> float:
        """The negative log-likelihood at the fit (conditional on each
        unit's first state, as R ``msm``'s)."""
        return float(self._neg_ll)

    @property
    def log_likelihood(self) -> float:
        """The maximised log-likelihood, ``-neg_ll()``."""
        return -self.neg_ll()

    def aic(self) -> float:
        """Akaike's information criterion, ``2 K + 2 neg_ll``."""
        return float(2 * self._n_params + 2 * self.neg_ll())

    def bic(self) -> float:
        """The Bayesian information criterion, ``2 neg_ll + K ln(n)``,
        ``n`` the number of gaps between visits (:attr:`n_obs`)."""
        return float(2 * self.neg_ll() + self._n_params * np.log(self.n_obs))

    def aic_c(self) -> float:
        """The small-sample corrected AIC, with the ``n`` of :meth:`bic`;
        ``nan`` where ``n <= K + 1``."""
        from surpyval.univariate.information_criteria import corrected_aic

        return corrected_aic(self.aic(), self._n_params, self.n_obs)

    # -- predictions --------------------------------------------------------

    def _start(self, s: float | None) -> float:
        if s is None:
            return self.start
        s = float(s)
        if not np.isfinite(s):
            raise ValueError(
                f"'s', the start of the prediction, must be a finite time; "
                f"got {s}."
            )
        return s

    def _start_distribution(self, from_state: Any) -> npt.NDArray:
        if from_state is None:
            return self.initial_probabilities
        p0 = np.zeros(self.transitions.n_states)
        p0[self.transitions.index(from_state)] = 1.0
        return p0

    def _starts_by_covariates(self, from_state: Any) -> bool:
        """Whether a prediction starts from initial probabilities that
        depend on the covariates (``initial_covariates``)."""
        return (
            from_state is None
            and self._hidden is not None
            and self._hidden.initial_effects.n > 0
        )

    def _starts(self, rows: npt.NDArray) -> tuple:
        """The initial probabilities at each covariate row, and their
        derivatives (``Hidden.initial_of``)."""
        hd = self._needs_hidden("initial_state_probabilities")
        eta_pi = hd.split(self._theta[self._layout.P :])[1]
        return hd.initial_of(
            eta_pi, hd.initial_effects.standardise(np.atleast_2d(rows))
        )

    def _u(self, rows: npt.NDArray) -> npt.NDArray:
        return self._standardise(np.atleast_2d(rows))

    def _P(
        self, U: npt.NDArray, s: float, times: npt.NDArray, deriv: bool
    ) -> tuple:
        """P(s, t | u) at ``times`` (finite, at or after ``s``), one row
        of ``U`` each, with the derivatives by theta."""
        sc = self._scale
        t0 = np.full(times.size, s / sc)
        return self._engine.gaps(self._theta_q, U, t0, times / sc, deriv=deriv)

    def _intensities(self, u: npt.NDArray, at: float) -> tuple:
        """The intensities (per unit time) for one standardised row and
        the period holding ``at``, with ``D`` (H, P)."""
        cuts = np.asarray(self.pci, dtype=float)
        period = np.array([np.searchsorted(cuts, at, side="right")])
        D = self._layout.design(u.reshape(1, -1), period)[0]
        q = np.exp(D @ self._theta_q) / self._scale
        return q, D

    def _matrix(self, u: npt.NDArray, at: float) -> npt.NDArray:
        q, _ = self._intensities(u, at)
        tm = self.transitions
        return _Q(q[None], tm.from_index(), tm.to_index(), tm.n_states)[0]

    def _times(self, x: Any, s: float) -> tuple:
        flat = np.asarray(x, dtype=float).ravel()
        ok = np.isfinite(flat) & (flat >= s)
        return flat, ok

    def _occ(
        self,
        flat: npt.NDArray,
        rows: npt.NDArray,
        state: Any,
        s: float,
        from_state: Any,
        se: bool,
    ) -> npt.NDArray:
        """The occupation probability (or its delta-method standard
        error) at each time, for its covariate row."""
        b = self.transitions.index(state)
        out = np.full(flat.size, np.nan)
        ok = np.isfinite(flat) & (flat >= s) & np.all(np.isfinite(rows), 1)
        if not np.any(ok):
            return out
        U = self._u(rows[ok])
        if not se:
            P, _ = self._P(U, s, flat[ok], deriv=False)
            if self._starts_by_covariates(from_state):
                p0, _ = self._starts(rows[ok])
                out[ok] = np.clip(np.sum(p0 * P[:, :, b], axis=1), 0.0, 1.0)
                return out
            p0 = self._start_distribution(from_state)
            out[ok] = np.clip((p0 @ P)[:, b], 0.0, 1.0)
            return out
        if self._cov_theta is None:
            return out
        _, G = self._occ_gradient(U, s, flat[ok], b, from_state, rows[ok])
        var = np.einsum("np,pq,nq->n", G, self._cov_theta, G)
        out[ok] = np.sqrt(np.maximum(var, 0.0))
        return out

    def _occ_gradient(
        self,
        U: npt.NDArray,
        s: float,
        times: npt.NDArray,
        b: int,
        from_state: Any,
        rows: npt.NDArray,
    ) -> tuple:
        """The occupation probability of state ``b`` at each time (finite,
        at or after ``s``), for the covariates ``rows`` (one row each,
        ``U`` those standardised for the intensities), and its
        derivatives by every parameter, ``(n, P)``."""
        P, dP = self._P(U, s, times, deriv=True)
        if self._starts_by_covariates(from_state):
            # each row starts from its own initial probabilities
            pi, dpi = self._starts(rows)
            G = self._pad(np.einsum("nk,npk->np", pi, dP[:, :, :, b]))
            G[:, self._n_params - dpi.shape[1] :] = np.einsum(
                "nqk,nk->nq", dpi, P[:, :, b]
            )
            return np.sum(pi * P[:, :, b], axis=1), G
        p0 = self._start_distribution(from_state)
        G = self._pad(np.einsum("k,npk->np", p0, dP[:, :, :, b]))
        hd = self._hidden
        if from_state is None and hd is not None and hd.n_pi:
            # the estimated initial probabilities' part
            first = self._layout.P + hd.n_emit
            _, dpi = hd.initial(self._theta[first:])
            G[:, first:] = P[:, :, b] @ dpi.T
        return (p0 @ P)[:, b], G

    def _cb(
        self,
        p: npt.NDArray,
        se: npt.NDArray,
        alpha_ci: float,
        bound: str,
        bound_type: str,
    ) -> npt.NDArray:
        return probability_bounds(
            np.ravel(p), np.ravel(se), alpha_ci, bound, bound_type
        )

    def _sojourn(self, state: Any, rows: npt.NDArray) -> tuple:
        """The log mean sojourn time and its gradient by theta."""
        if self.pci:
            raise ValueError(
                "The mean time in a state is not one number when the "
                "intensities change at the 'pci' times: it depends on when "
                "the state is entered. Use intensity_matrix(at=...) for "
                "the intensities of a period (-1 / its diagonal is the mean "
                "stay there while they last)."
            )
        a = self.transitions.index(state)
        leaving = np.flatnonzero(self.transitions.from_index() == a)
        if leaving.size == 0:
            raise ValueError(
                f"{state!r} is an absorbing state: a unit never leaves it, "
                "so its stay has no finite mean."
            )
        u = self._u(rows)[0]
        q, D = self._intensities(u, self.start)
        total = float(np.sum(q[leaving]))
        if total == 0.0:
            # (no unit ever leaves)
            return np.inf, np.full(self._theta.size, np.nan)
        grad = -(q[leaving] @ D[leaving]) / total
        return -np.log(total), self._pad(grad)

    def _sojourn_cb(
        self, state: Any, rows: npt.NDArray, alpha_ci: float, bound: str
    ) -> Any:
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        from scipy.stats import norm

        if np.any(~np.isfinite(rows)):
            out = np.array([np.nan, np.nan])
            return out if bound == "two-sided" else np.nan
        log_m, g = self._sojourn(state, rows)
        self._warn_no_wald(f"the mean sojourn in {state!r}")
        if np.isinf(log_m) and self._cov_theta is not None:
            from surpyval.utils.linalg import warn_wald_undefined

            warn_wald_undefined(
                f"the mean sojourn in {state!r}",
                "every rate out of it is 0, the end of its range, so the "
                "stay has no end",
                advice="use method='lr', whose interval starts there",
            )
        cov = self._cov_theta
        se = np.nan if cov is None else float(np.sqrt(max(g @ cov @ g, 0)))
        z = norm.ppf(1 - alpha_ci / (2.0 if bound == "two-sided" else 1.0))
        lower, upper = np.exp(log_m - z * se), np.exp(log_m + z * se)
        if bound == "lower":
            return lower
        if bound == "upper":
            return upper
        return np.array([lower, upper])

    def _bounds_by(
        self,
        method: str,
        lr: Any,
        value_of: Any,
        est: Any,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> Any:
        """A bound by ``method='lr'`` (``lr()``), ``'bootstrap'`` (the
        percentile interval of ``value_of(refit)``) or ``'bca'`` (the BCa
        interval of the same refits; :mod:`._panel_bounds`)."""
        from surpyval.multistate import _panel_bounds

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        if method == "lr":
            return lr()
        out = _panel_bounds.bootstrap(
            self, est, value_of, alpha_ci, bound, n_boot, random_state, method
        )
        if np.ndim(est) == 0:
            return out[0] if bound == "two-sided" else float(out[0])
        return out

    def _occupancy_by(
        self,
        method: str,
        x: Any,
        rows: npt.NDArray,
        state: Any,
        s: float | None,
        from_state: Any,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``cb`` by ``method='lr'``, ``'bootstrap'`` or ``'bca'``, at the
        times ``x`` (covariate row ``rows[j]`` at ``x[j]``)."""
        from surpyval.multistate import _panel_bounds

        start = self._start(s)
        flat = np.asarray(x, dtype=float).ravel()
        rows = np.atleast_2d(np.asarray(rows, dtype=float))
        if rows.shape[0] != flat.size:
            rows = np.repeat(rows, flat.size, axis=0)
        est = self._occ(flat, rows, state, start, from_state, se=False)
        return self._bounds_by(
            method,
            lambda: _panel_bounds.occupancy_lr(
                self, flat, rows, state, start, from_state, alpha_ci, bound
            ),
            lambda m: _panel_bounds.at_rows(
                m, m._occ(flat, rows, state, start, from_state, False), rows
            ),
            est,
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )

    def _sojourn_by(
        self,
        method: str,
        state: Any,
        rows: npt.NDArray,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> Any:
        """``sojourn_cb`` by ``method='lr'``, ``'bootstrap'`` or ``'bca'``."""
        from surpyval.multistate import _panel_bounds

        if np.any(~np.isfinite(rows)):
            out = np.array([np.nan, np.nan])
            return out if bound == "two-sided" else np.nan
        log_m, _ = self._sojourn(state, rows)  # (its refusals first)
        return self._bounds_by(
            method,
            lambda: _panel_bounds.sojourn_lr(
                self, state, rows, alpha_ci, bound
            ),
            lambda m: _panel_bounds.at_rows(
                m, np.exp(m._sojourn(state, rows)[0]), rows
            ),
            float(np.exp(log_m)),
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )

    # -- serialisation ------------------------------------------------------

    def _data_dict(self) -> dict:
        d = self._data
        tm = self.transitions
        return {
            "transitions": tm.to_dict(),
            "x": d.x.tolist(),
            "s": [to_native(v) for v in d.labels],
            "i": [to_native(d.ids[u]) for u in d.unit],
            "obstype": [OBSTYPES[k] for k in d.kind],
            "Z": d.Z.tolist(),
            "censored": [
                [to_native(code), [to_native(st) for st in states]]
                for code, states in self.censored.items()
            ],
            "exact_entry": [to_native(st) for st in self.exact_entry],
            "pci": list(self.pci),
            "covariate_names": list(self.covariate_names),
            "shared": list(self.shared),
            **(
                {}
                if self._on_intensities is None
                else {"intensity_covariates": self._on_intensities.tolist()}
            ),
            "theta": self._theta.tolist(),
            "cov_theta": (
                None if self._cov_theta is None else self._cov_theta.tolist()
            ),
            # (why the fit has no covariance, for the words of its
            # warnings; a fit with a covariance has a finite matrix)
            **(
                {}
                if self._cov_theta is not None
                else {"information_finite": bool(self._information_finite)}
            ),
            "_neg_ll": self._neg_ll,
            "n_obs": self.n_obs,
            "scale": self._scale,
            "mean": self._mean.tolist(),
            "sd": self._sd.tolist(),
            "kept": self._kept.tolist(),
            **({} if self._hidden is None else self._hidden.to_dict()),
            **maximum_entry(self.maximum, self.maximum_gap),
            **edge_entry(self._at_edge),
        }

    @classmethod
    def _from_data_dict(cls, model_dict: dict) -> Any:
        from surpyval.univariate.competing_risks.labels import (
            label_from_native,
        )

        tm = TransitionMatrix.from_dict(model_dict["transitions"])
        hidden = (
            hmm.Hidden.from_dict(model_dict, tm)
            if model_dict.get("misclassification") is not None
            else None
        )
        p = len(model_dict["covariate_names"])
        Z = (
            np.asarray(model_dict["Z"], dtype=float).reshape(-1, p)
            if p
            else None
        )
        data = _check_panel(
            model_dict["x"],
            [label_from_native(v) for v in model_dict["s"]],
            [label_from_native(v) for v in model_dict["i"]],
            Z,
            model_dict["obstype"],
            tm,
            {
                label_from_native(code): [label_from_native(v) for v in st]
                for code, st in model_dict["censored"]
            }
            or None,
            [label_from_native(v) for v in model_dict["exact_entry"]] or None,
            model_dict["pci"] or None,
            hidden=hidden is not None,
        )
        out = cls()
        out._hidden = hidden
        out.transitions = tm
        out.covariate_names = list(model_dict["covariate_names"])
        out.shared = tuple(bool(v) for v in model_dict["shared"])
        on = model_dict.get("intensity_covariates")
        out._on_intensities = None if on is None else np.asarray(on, np.intp)
        out.pci = data.cuts
        out.exact_entry = data.exact_entry
        out.censored = dict(data.censored)
        out._data = data
        out._scale = float(model_dict["scale"])
        out._mean = np.asarray(model_dict["mean"], dtype=float)
        out._sd = np.asarray(model_dict["sd"], dtype=float)
        out._kept = np.asarray(model_dict["kept"], dtype=int)
        out._setup()
        out._theta = np.asarray(model_dict["theta"], dtype=float)
        cov = model_dict.get("cov_theta")
        out._cov_theta = None if cov is None else np.asarray(cov, float)
        if cov is None:
            # (why the fit has no covariance, for the words of its
            # warnings: as the save records it, or, from a save written
            # before it did, worked out again)
            finite = model_dict.get("information_finite")
            if finite is None:
                information = out._likelihood().hess(out._theta)
                finite = np.all(np.isfinite(information))
            out._information_finite = bool(finite)
        out._neg_ll = float(model_dict["_neg_ll"])
        out.n_obs = int(model_dict["n_obs"])
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out._at_edge = restored_edge(model_dict)
        return out

    def _repr_lines(self, title: str) -> list[str]:
        tm = self.transitions
        lines = [
            title,
            f"States: {list(tm.states)!r}",
            f"Units: {len(self._data.ids)}, visits: {self._data.size}",
            "Transition intensities (moves per unit time"
            + (", at Z = 0" if self._regression else "")
            + "):",
        ]
        for name, q in zip(tm.transition_names(), self.params):
            lines.append(f"    {name}: {q:.6g}")
        H, Pq = self._layout.H, self._layout.P
        if Pq > H:
            lines.append("Effects (log intensity ratios):")
            for name, v in zip(self.parameter_names[H:Pq], self.params[H:Pq]):
                lines.append(f"    {name}: {v:.6g}")
        if self._hidden is not None:
            E = self._emission("misclassification_matrix", None)[0]
            effects = self._hidden.effect_names()
            lines.append(
                "Misclassification probabilities (true state recorded as"
                + (", at Z = 0" if effects else "")
                + "):"
            )
            for (r, o), held in zip(self._hidden.pairs, self._hidden.held):
                note = "" if np.isnan(held) else " (held)"
                lines.append(
                    f"    {tm.states[r]} recorded as {tm.states[o]}: "
                    f"{E[r, o]:.6g}{note}"
                )
            if effects:
                lines.append(
                    "Effects on them (log odds ratios, against a correct "
                    "reading):"
                )
                values = dict(zip(self.parameter_names, self.params))
                lines += [f"    {n}: {values[n]:.6g}" for n in effects]
            how = "estimated" if self._hidden.estimates_initial else "given"
            started = self._hidden.initial_effect_names()
            how += ", at Z = 0" if started else ""
            lines.append(f"Initial state probabilities ({how}):")
            for st, v in zip(tm.states, self.initial_probabilities):
                lines.append(f"    {st}: {v:.6g}")
            if started:
                against = tm.states[self._hidden.initial_free[0]]
                lines.append(
                    f"Effects on them (log odds ratios, against {against}):"
                )
                values = dict(zip(self.parameter_names, self.params))
                lines += [f"    {n}: {values[n]:.6g}" for n in started]
        lines.append(f"Log-likelihood: {self.log_likelihood:.6g}")
        if self._at_edge:
            lines.append(edge_line(self._at_edge))
        return lines


def _shared_columns(shared: Any, names: list) -> tuple:
    """The columns of the covariates named in ``shared`` (by name or
    position), each with one coefficient for every transition."""
    if shared is None:
        return ()
    if isinstance(shared, dict):
        raise ValueError(
            "shared takes the covariates (names or column numbers) whose one "
            "coefficient applies to every transition, such as shared=0 or "
            "shared=['age']; sharing a coefficient among some transitions "
            "(a dict) is not built for the panel-data models."
        )
    return named_columns_of(shared, names, "shared")


def _intensity_columns(
    given: Any, names: list, shared: Any, hidden: hmm.Hidden | None
) -> npt.NDArray | None:
    """The columns of ``Z`` that act on the intensities, None where all
    do (``intensity_covariates``). Each column must act on something."""
    if given is None:
        return None
    if not (
        isinstance(given, (str, int, np.integer)) or hasattr(given, "__iter__")
    ):
        raise ValueError(
            "'intensity_covariates' takes the covariates (names or column "
            "numbers of Z) that act on the intensities, one or a list ([] "
            f"for none), or None for all; got {given!r}."
        )
    cols = named_columns_of(given, names, "'intensity_covariates'")
    off = [j for j in _shared_columns(shared, names) if j not in cols]
    if off:
        raise ValueError(
            f"'shared' names {names[off[0]]!r}, which "
            "'intensity_covariates' keeps off the intensities: 'shared' is "
            "for a covariate with one coefficient on every intensity. "
            "Leave it out of 'shared', or name it in "
            "'intensity_covariates'."
        )
    asked = (
        ()
        if hidden is None
        else hidden.effects.asked + hidden.initial_effects.asked
    )
    used = set(cols).union(*(columns for _, columns in asked))
    idle = [names[j] for j in range(len(names)) if j not in used]
    if idle:
        raise ValueError(
            f"The covariate(s) {idle!r} act on nothing: "
            "'intensity_covariates' leaves them out and neither "
            "'misclassification_covariates' nor 'initial_covariates' names "
            "them. Name each in one of these, or leave it out of Z."
        )
    if len(cols) == len(names):
        return None
    return np.asarray(cols, dtype=np.intp)


def _possible_starts(hidden: hmm.Hidden, data: _PanelData) -> npt.NDArray:
    """The states each unit's first row could have been in, a mask a row."""
    firsts = data.first_rows()
    read = data.readings()[firsts]
    return np.where(
        (read < 0)[:, None],
        data.obs[firsts].astype(bool),
        hidden.possible[:, np.maximum(read, 0)].T,
    )


def _refuse_separated(
    lik: _Likelihood,
    theta: npt.NDArray,
    start: int,
    hidden: hmm.Hidden,
    data: _PanelData,
    names: list,
) -> None:
    """Refuse data in which covariates on the misclassification or the
    initial probabilities separate the readings: along a direction of
    ``Hidden.run_offs`` no unit's likelihood falls, whatever the parameters,
    and it is refused where one rises. Which paths a unit can have taken
    does not depend on the (finite) parameters, so a likelihood that rises
    along it at ``theta`` does everywhere, and there is no maximum."""
    from surpyval.univariate.regression._no_maximum import refusal_wanted

    if not refusal_wanted():
        return
    starts = (data.first_rows(), _possible_starts(hidden, data))
    slope = -np.asarray(lik.jac(theta), dtype=float)[start:]
    for key, columns, d in hidden.run_offs(data.Z, data.readings(), starts):
        if not float(slope @ d) > 1e-8 * float(np.abs(slope) @ np.abs(d)):
            continue
        listed = ", ".join(repr(names[j]) for j in columns)
        argument = (
            "misclassification_covariates"
            if isinstance(key, tuple)
            else "initial_covariates"
        )
        raise NoFiniteMaximumError(
            f"No finite maximum: the likelihood keeps rising as the "
            f"coefficient(s) of {listed} on "
            f"{effect_label(data.tm, key)!r} run to infinity (the "
            "covariate separates the visits: there is a group in which this "
            "never happened, or always did). Merge the group with another, "
            f"or leave the covariate out of '{argument}'."
        )


def _initial_support(hidden: hmm.Hidden, data: _PanelData) -> Any:
    """``hidden`` with its estimated initial probabilities kept to the
    states some unit's first row could be a reading of: every other
    state's is 0, as no first row gives it any likelihood."""
    if not hidden.estimates_initial:
        return hidden
    read = data.readings()
    support = np.zeros(hidden.K, dtype=bool)
    for k in data.first_rows():
        if read[k] < 0:
            support |= data.obs[k]
        else:
            support |= hidden.possible[:, read[k]]
    return hidden.with_initial_support(support)


def _hidden_model(
    misclassification: Any,
    initial_probabilities: Any,
    tm: TransitionMatrix,
    exact_entry: tuple,
    covariates: Any = None,
    initial_covariates: Any = None,
    names: Any = (),
) -> hmm.Hidden | None:
    """The hidden Markov structure a fit was asked for, or None:
    ``covariates`` is its ``misclassification_covariates`` and
    ``initial_covariates`` as given, columns of a ``Z`` whose columns are
    ``names``."""
    if misclassification is None:
        if covariates is not None:
            raise ValueError(
                "'misclassification_covariates' is for a model with "
                "'misclassification': without it a visit's state is the "
                "true state, and there is no misclassification probability "
                "for a covariate to act on. Leave it out, or give "
                "'misclassification'."
            )
        if initial_covariates is not None:
            raise ValueError(
                "'initial_covariates' is for a model with "
                "'misclassification': without it the model is conditional "
                "on each unit's first state, which is seen, so there is no "
                "initial probability for a covariate to act on. Leave it "
                "out, or give 'misclassification'."
            )
        if initial_probabilities is not None:
            raise ValueError(
                "'initial_probabilities' is for a model with "
                "'misclassification': without it the model is conditional "
                "on each unit's first state, which is seen, so the first "
                "states' probabilities are not part of it. Leave it out, "
                "or give 'misclassification'."
            )
        return None
    pairs, held = hmm.check_misclassification(
        misclassification, tm, exact_entry
    )
    initial = hmm.check_initial(initial_probabilities, tm)
    effects = check_misclassification_covariates(
        covariates, pairs, held, list(names), tm
    )
    if initial_covariates is not None and not isinstance(initial, str):
        raise ValueError(
            "'initial_covariates' is for initial probabilities that are "
            "estimated: give initial_probabilities='estimate' with it (by "
            "default every unit starts in the first state), or leave it "
            "out."
        )
    if isinstance(initial, str):
        K = tm.n_states
        return hmm.Hidden(
            tm,
            pairs,
            held,
            np.zeros(K),
            np.arange(K),
            effects,
            check_initial_covariates(initial_covariates, list(names), tm),
        )
    return hmm.Hidden(tm, pairs, held, initial, (), effects)


def _viterbi(lik: _Likelihood, theta: npt.NDArray) -> npt.NDArray:
    """The most likely true state at every row (sorted by unit and
    time), as state indices: the forward pass keeps, for each state at a
    visit, the probability of the best path to it and where that path
    came from; the backward pass reads the best path off."""
    Pq = lik.engine.layout.P
    with np.errstate(all="ignore"):
        M, _ = lik.engine.gaps(
            theta[:Pq], lik.U, lik.t0, lik.t1, lik.kind, deriv=False
        )
        emit = lik.emit
        delta = lik.alpha0.copy()
        if lik.hidden is not None:
            emit, _, e0, _, pi, _ = lik._hidden_parts(theta, False)
            delta = pi * e0
        delta = delta / delta.sum(axis=1, keepdims=True)
        back = np.zeros((lik.n_obs, delta.shape[1]), dtype=np.intp)
        for idx, u in lik.layers:
            cand = delta[u][:, :, None] * M[idx]
            back[idx] = np.argmax(cand, axis=1)
            best = np.max(cand, axis=1) * emit[idx]
            delta[u] = best / best.sum(axis=1, keepdims=True)
    # rows: each unit's first row, then one per gap, in data order
    n_rows = lik.n_units + lik.n_obs
    path = np.zeros(n_rows, dtype=np.intp)
    counts = np.zeros(lik.n_units, dtype=np.intp)
    for _, u in lik.layers:
        counts[u] += 1
    first = np.cumsum(counts + 1) - (counts + 1)
    path[first + counts] = np.argmax(delta, axis=1)
    for j in range(len(lik.layers) - 1, -1, -1):
        idx, u = lik.layers[j]
        row = first[u] + j + 1
        path[row - 1] = back[idx, path[row]]
    return path


def _run_offs(
    lik: _Likelihood, theta: npt.NDArray, H: int
) -> tuple[npt.NDArray, npt.NDArray, bool]:
    """What leaves a fit with no finite maximum: which of the ``H`` moves'
    intensities run to 0, and which to infinity, for some of the units,
    and whether a covariate or period effect runs off. ``theta`` is the
    intensities' part of the search vector; the log intensities are read
    over every gap's covariates and periods, in units of the mean gap."""
    owner, _, _, period = _pieces(lik.t0, lik.t1, lik.engine.cuts)
    logq = lik.engine.layout.design(lik.U[owner], period) @ theta
    to_inf = np.max(logq, axis=0) > -_RUNAWAY_LOG_Q
    if lik.hidden is None and theta.size == H and not np.any(to_inf):
        to_inf = _faster_together(lik, theta)
    return (
        np.min(logq, axis=0) < _RUNAWAY_LOG_Q,
        to_inf,
        bool(np.any(np.abs(theta[H:]) > _RUNAWAY_BETA)),
    )


def _faster_together(lik: _Likelihood, theta: npt.NDArray) -> npt.NDArray:
    """Which moves, but not all, have intensities that rise together without
    end: those of more than fifty in a gap, if the likelihood is no lower, but
    for 1e-6, with them a thousand times as high, and is lower with them a
    thousand times as low. (Two states that are left for each other ever
    faster are as one, whichever the units are seen in; of all moves
    :func:`_ever_faster` asks.)"""
    fast = theta > np.log(50.0)
    if np.any(fast) and not np.all(fast) and _no_lower(lik, theta, fast):
        return fast
    return np.zeros(theta.size, dtype=bool)


def _no_lower(
    lik: _Likelihood, theta: npt.NDArray, which: npt.NDArray
) -> bool:
    """Whether the likelihood is no lower, but for 1e-6, with the intensities
    ``which`` a thousand times as high, and is lower with them a thousand
    times as low (or it tells nothing of them)."""
    from surpyval.utils.warnings import ignoring_warnings

    faster, slower = np.array(theta), np.array(theta)
    faster[: which.size][which] += np.log(_FASTER)
    slower[: which.size][which] -= np.log(_FASTER)
    with np.errstate(all="ignore"), ignoring_warnings():
        level = lik.fun(theta) + 1e-6
        return bool(lik.fun(faster) <= level and not lik.fun(slower) <= level)


#: How many times as fast all moves are made, for the limit of rates without
#: end.
_FASTER = 1e3
#: The rates looked at, and those searched from, where a search has come to
#: that limit.
_LOOKED_AT, _TRIED = 400, 8


def _ever_faster(
    lik: _Likelihood, theta: npt.NDArray, tm: TransitionMatrix, H: int
) -> bool:
    """Whether a search has come to intensities without end: the likelihood is
    no lower, but for 1e-6, with all ``H`` a thousand times as high, and is
    lower with all a thousand times as low (or it tells nothing of them). At
    that limit visits forget the ones before, and only the shares of the
    states seen count; so every state has to lead to every other. It is as
    flat there as at a peak, to the last places."""
    if lik.hidden is not None or not _all_lead_to_all(tm):
        return False
    return _no_lower(lik, theta, np.ones(H, dtype=bool))


def _all_lead_to_all(tm: TransitionMatrix) -> bool:
    """Whether every state can be come to from every other."""
    leads = np.eye(tm.n_states, dtype=bool)
    leads[tm.from_index(), tm.to_index()] = True
    for _ in range(tm.n_states):
        leads = (leads.astype(int) @ leads.astype(int)) > 0
    return bool(np.all(leads))


def _slower_end(
    lik: _Likelihood, theta: npt.NDArray, H: int, usual: _Usual
) -> npt.NDArray:
    """The highest end of searches from intensities that are not without end,
    or ``theta``, of which all or some have come there (:func:`_ever_faster`,
    :func:`_run_offs`). A higher peak
    can be next to nothing above that limit, and anywhere: the likelihood is
    looked at for many intensities, drawn alike each time, of up to some ten
    moves in a gap, and the search is made from the best of them, to its
    end."""
    from scipy.optimize import minimize

    from surpyval.utils.warnings import ignoring_warnings

    draw = np.random.default_rng(0).uniform(-4.0, 2.5, (_LOOKED_AT, H))
    with np.errstate(all="ignore"), ignoring_warnings():
        starts = np.tile(theta, (_LOOKED_AT, 1))
        starts[:, :H] = draw
        value = np.array([lik.fun(start) for start in starts])
        value = np.where(np.isfinite(value), value, np.inf)
        for k in np.argsort(value, kind="stable")[:_TRIED]:
            if not np.isfinite(value[k]):
                break
            # (to a slope far smaller than a fit's: the way to such a peak is
            # all but level)
            at = _climbed(lik, starts[k])
            res = minimize(
                lik.fun, at, jac=lik.jac, method="BFGS", options={"gtol": 1e-9}
            )
            end = res.x if lik.fun(res.x) <= lik.fun(at) else at
            if lik.fun(end) < lik.fun(theta) - 1e-9 and usual.better(
                end, theta
            ):
                theta = end
    return theta


def _scoring(
    lik: _Likelihood,
    theta: npt.NDArray,
    steps: int = 200,
    taken: "list | None" = None,
) -> tuple:
    """Fisher scoring with the outer product of the units' scores (the
    BHHH matrix, which needs only the gradient), each step halved until
    the likelihood rises. Returns the answer and whether it converged; a
    list ``taken`` is given an entry for each step."""
    f = lik.fun(theta)
    if not np.isfinite(f):
        return theta, False
    for _ in range(steps):
        if taken is not None:
            taken.append(1)
        S = lik.scores(theta)
        g = -S.sum(axis=0)
        B = S.T @ S
        B += 1e-10 * np.trace(B) / B.shape[0] * np.eye(B.shape[0])
        try:
            step = np.linalg.solve(B, g)
        except np.linalg.LinAlgError:
            return theta, False
        if not np.all(np.isfinite(step)):
            return theta, False
        length = np.max(np.abs(step))
        if length > 2.0:
            step *= 2.0 / length
        for _ in range(30):
            trial = theta - step
            ft = lik.fun(trial)
            if np.isfinite(ft) and ft <= f:
                break
            step = step / 2
        else:
            return theta, False
        done = (
            f - ft < 1e-12 * max(1.0, abs(f)) and np.max(np.abs(step)) < 1e-6
        )
        theta, f = trial, ft
        if done:
            return theta, True
    return theta, False


def _other_starts(
    hidden: hmm.Hidden | None, theta: npt.NDArray, start: int
) -> list[npt.NDArray]:
    """The starts of the search beside ``theta``, whose hidden part begins at
    ``start``: with misclassified states, as their likelihood often has
    several peaks (``Hidden.other_starts``)."""
    if hidden is None or estimates_only_active():
        return []  # (a resample is searched from one start)
    return [
        np.r_[theta[:start], eta] for eta in hidden.other_starts(theta[start:])
    ]


#: The steps of Fisher scoring with which the search from another start
#: begins: with misclassified states it is quick to come near a peak, and then
#: slow there.
_FIRST_STEPS = 10
#: The most steps of BFGS after which such a search is given up if it is not
#: yet higher than the best end so far (those that end higher mostly are by
#: then: research/best_answer/multistate, "What a search costs"). It is no more
#: than half of what the first search took, or 10.
_PATIENCE = 50
#: The most steps of scoring from where a higher one ended, for the parameters
#: that run off: they are far enough out by then.
_LAST_STEPS = 30


class _Usual:
    """Whether an end of the search is an ordinary answer: a peak, or one
    with a rate or a probability at 0, and not where the likelihood has no
    maximum. A higher end that is none is passed over where the first was one
    (``passed`` takes its log-likelihood): what the data say of the rates is
    at the peak, and a fit that ran off would say nothing."""

    def __init__(self, model: Any, lik: _Likelihood, passed: list) -> None:
        self.model, self.lik, self.passed = model, lik, passed

    def __call__(self, theta: npt.NDArray) -> bool:
        if self.model._without_end(self.lik, theta):
            return False
        return self._at_a_limit(theta) or self._at_a_peak(theta)

    def doubted(self, theta: npt.NDArray) -> bool:
        """Whether an end leaves a doubt that it is the highest: it is at no
        peak, or a rate or a probability is at a limit of its range."""
        return (
            self.model._without_end(self.lik, theta)
            or self._at_a_limit(theta)
            or not self._at_a_peak(theta)
        )

    def _at_a_limit(self, theta: npt.NDArray) -> bool:
        layout = self.model._layout
        if np.any(_run_offs(self.lik, theta[: layout.P], layout.H)[0]):
            return True
        hidden = self.model._hidden
        return hidden is not None and bool(self.model._hidden_edge(theta))

    def _at_a_peak(self, theta: npt.NDArray) -> bool:
        from surpyval.univariate.parametric.fitters import is_local_minimum

        lik = self.lik
        with np.errstate(all="ignore"):
            return bool(
                is_local_minimum(
                    lik.fun, lik.jac, lik.hess, theta, obj_scale=lik.n_obs
                )
            )

    def better(self, end: npt.NDArray, best: npt.NDArray) -> bool:
        """Whether ``end``, which is higher, is taken in place of ``best``."""
        if self(end) or not self(best):
            return True
        self.passed.append(-float(self.lik.fun(end)))
        return False


def _beside(maximum: str, higher: float) -> str:
    """What the fit reached, where a search beside it ran off to something
    ``higher`` than it: a local maximum, with a warning."""
    if maximum != reached(True) or not higher > 1e-6:
        return maximum
    warn_local_maximum(
        "from another start the search ran off to where some rate or "
        "probability has no finite estimate, with a log-likelihood "
        f"{higher:.3g} higher",
        "The estimates are those of the ordinary peak, and the likelihood "
        "may have no highest point",
        "take more visits, or closer together, or leave out a transition or "
        "a misclassification that few units tell of",
    )
    return "local maximum"


def _climbed(
    lik: _Likelihood, at: npt.NDArray, callback: Any = None
) -> npt.NDArray:
    """Where BFGS from ``at`` ends, if that is no lower."""
    from surpyval.univariate.parametric.fitters import preconditioned_bfgs

    res = preconditioned_bfgs(
        lik.fun,
        at,
        jac=lik.jac,
        floor=1.0,
        obj_scale=lik.n_obs,
        callback=callback,
    )
    end = np.asarray(res.x, dtype=float)
    return end if lik.fun(end) <= lik.fun(at) else at


def _finished(lik: _Likelihood, at: npt.NDArray) -> npt.NDArray:
    """``at``, or where Newton steps from it end if it is not on a peak."""
    from surpyval.univariate.parametric.fitters import is_local_minimum

    if is_local_minimum(lik.fun, lik.jac, lik.hess, at, obj_scale=lik.n_obs):
        return at
    return _newton_polish(lik, at)


def _searched(
    lik: _Likelihood,
    theta: npt.NDArray,
    others: Any = (),
    usual: "_Usual | None" = None,
) -> npt.NDArray:
    """Where the search from ``theta`` ends: Fisher scoring, BFGS where that
    does not converge, and Newton steps where neither ends on a peak. Where
    that leaves a doubt (``usual``; :mod:`._starts`), a higher end of a search
    from one of ``others`` (:func:`_highest_of`)."""
    from surpyval.utils.warnings import ignoring_warnings

    with np.errstate(all="ignore"), ignoring_warnings():
        taken: list = []
        theta, converged = _scoring(lik, theta, taken=taken)
        if not converged:
            theta = _climbed(lik, theta, lambda at: taken.append(1))
        theta = _finished(lik, theta)
    lik.patience = min(_PATIENCE, max(10, len(taken) // 2))
    if len(others):
        if usual is None or usual.doubted(theta) or every_start_active():
            theta = _highest_of(lik, theta, others, usual)
        theta = as_named(lik, theta)
    return theta


def _highest_of(
    lik: _Likelihood,
    theta: npt.NDArray,
    starts: Any,
    usual: "_Usual | None" = None,
) -> npt.NDArray:
    """The end ``theta`` of a search, or that of one from the ``starts`` where
    it is higher and an ordinary answer (``usual``): a few steps of scoring and
    then BFGS from each, given up where it comes to the peak already found or
    is not above it in time."""
    from surpyval.utils.warnings import ignoring_warnings

    with np.errstate(all="ignore"), ignoring_warnings():
        for start in starts:
            if not np.isfinite(lik.fun(start)):
                continue
            end = _climbed(
                lik,
                _scoring(lik, start, _FIRST_STEPS)[0],
                _giving_up(lik, theta, lik.patience),
            )
            if lik.fun(end) < lik.fun(theta) - 1e-6:
                # (scoring goes on where a parameter runs off, and BFGS
                # stops)
                end = _finished(lik, _scoring(lik, end, _LAST_STEPS)[0])
                if usual is None or usual.better(end, theta):
                    theta = end
    return theta


def _giving_up(lik: _Likelihood, best: npt.NDArray, patience: int) -> Any:
    """A callback for BFGS that ends a search which finds nothing above the
    peak ``best``: one that is not above it after ``patience`` steps, or
    has come to it (or to the same with two states' names exchanged): within a
    standard error, and as far below as the parabola there says. One that is
    above it is ended when ten steps gain next to nothing: it is near its own
    peak, or runs to an edge, and scoring is quicker then."""
    level, H = lik.fun(best), lik.hess(best)
    passed: list[float] = []

    def callback(at: npt.NDArray) -> None:
        below = lik.fun(at) - level
        passed.append(below)
        if below < -1e-6:
            if len(passed) > 10 and passed[-11] - below < 1e-4:
                raise StopIteration
            return
        if len(passed) >= patience:
            raise StopIteration
        if below < 1.0:
            off = (at if lik.hidden is None else as_named(lik, at)) - best
            bend = 0.5 * float(off @ H @ off)
            if 0.0 <= bend < 0.5 and abs(below - bend) < 0.1:
                raise StopIteration

    return callback


def _second_look(
    lik: _Likelihood,
    theta: npt.NDArray,
    theta0: npt.NDArray,
    data: _PanelData,
    layout: _Layout,
    usual: _Usual,
) -> npt.NDArray:
    """The end ``theta`` of the search from ``theta0``, or a higher one from
    where the likelihood may have another peak: units that go back and forth
    can do so slowly, or many times between two visits.

    With two states and no covariates the likelihood is looked at on a grid
    (``_two_way_proof.highest_seen``). With more, and a way back, the search
    is made again from rates ten and a hundred times as fast, where the first
    ran off or stopped short of a peak."""
    from surpyval.multistate import _two_way_proof
    from surpyval.multistate._panel_likelihood import has_cycle
    from surpyval.univariate.parametric.fitters import is_local_minimum
    from surpyval.utils.warnings import ignoring_warnings

    if lik.hidden is not None or not has_cycle(data.tm):
        return theta
    H = layout.H
    gaps = _two_way_proof.gaps_of(data) if layout.P == H else None
    if gaps is not None:
        level, *rates = _two_way_proof.highest_seen(gaps)
        if level <= 1e-6 - lik.fun(theta):
            return theta
        ends = data.intervals()
        unit = float(np.mean(data.x[ends] - data.x[ends - 1]))
        starts = [np.log(np.array(rates)[data.tm.from_index()] * unit)]
    else:
        ran = _run_offs(lik, theta, H)
        with np.errstate(all="ignore"), ignoring_warnings():
            peak = not (np.any(ran[0]) or np.any(ran[1]) or ran[2])
            if peak and is_local_minimum(
                lik.fun, lik.jac, lik.hess, theta, obj_scale=lik.n_obs
            ):
                return theta
        starts = []
        for times in (10.0, 100.0):
            start = np.array(theta0)
            start[:H] += np.log(times)
            starts.append(start)
    return _highest_of(lik, theta, starts, usual)


class _Rest:
    """The likelihood ``lik`` as a function of the search vector's places
    other than those ``held`` at their values in ``theta``."""

    def __init__(
        self, lik: _Likelihood, theta: npt.NDArray, held: npt.NDArray
    ) -> None:
        self.lik = lik
        self.theta = theta
        self.free = np.setdiff1d(np.arange(theta.size), held)
        self.start = theta[self.free]

    def whole(self, v: npt.NDArray) -> npt.NDArray:
        out = self.theta.copy()
        out[self.free] = v
        return out

    def fun(self, v: npt.NDArray) -> float:
        return self.lik.fun(self.whole(v))

    def jac(self, v: npt.NDArray) -> npt.NDArray:
        return self.lik.jac(self.whole(v))[self.free]

    def hess(self, v: npt.NDArray) -> npt.NDArray:
        return self.lik.hess(self.whole(v))[np.ix_(self.free, self.free)]


def _newton_polish(lik: Any, theta: npt.NDArray) -> npt.NDArray:
    """A few Newton steps from the search's answer (on the Hessian at
    its answer), each kept only if it lowers the negative
    log-likelihood: BFGS's own stopping rule leaves the gradient a
    little short of 0. Where the Hessian gives no step, the answer as it
    is."""
    if not theta.size:
        return theta
    f = lik.fun(theta)
    H = lik.hess(theta)
    try:
        np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        return theta
    for _ in range(6):
        try:
            step = np.linalg.solve(H, lik.jac(theta))
        except np.linalg.LinAlgError:
            # (singular, though rounding let its factors be taken)
            break
        trial = theta - step
        ft = lik.fun(trial)
        if not np.isfinite(ft) or ft > f + 1e-12 * max(abs(f), 1.0):
            break
        theta, f = trial, ft
        if np.max(np.abs(step)) < 1e-10:
            break
    return theta


def _inverse_information(H: npt.NDArray) -> npt.NDArray | None:
    if not np.all(np.isfinite(H)):
        return None
    try:
        np.linalg.cholesky(H)
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        warnings.warn(
            "The information matrix of the panel multi-state fit is not "
            "positive definite, so its standard errors and bounds are NaN. "
            "A transition, covariate or period may have too little data: "
            "simplify the model.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return None
    return 0.5 * (cov + cov.T)


@refuses_fit_bayes(
    "PanelMultiState",
    NO_TARGET,
    "For the same model (constant intensities) use "
    "ParametricPanelMultiState.fit_bayes(..., dist=surpyval.Exponential, "
    "priors=...); or fit and its bounds.",
)
class PanelMultiState(_PanelMultiStateBase):
    r"""
    A multi-state Markov model for panel data: units whose state is seen
    only at visits (inspections, clinic visits, survey waves).

    Each allowed move from state :math:`r` to state :math:`s` has a
    constant *transition intensity* :math:`q_{rs}`: the rate of that move
    while a unit is in :math:`r`. The chance of being in :math:`s` a time
    :math:`t` after being in :math:`r` is element :math:`(r, s)` of
    :math:`P(t) = \exp(Q t)`, :math:`Q` the matrix of intensities, so a
    unit may make several moves between two visits, unseen. The
    intensities are fitted by maximum likelihood from the states seen at
    each visit (Kalbfleisch and Lawless 1985), as R's ``msm`` does: each
    unit contributes the probability of its sequence of states given its
    first, a product of elements of :math:`P` over the gaps between its
    visits.

    The mean stay in a state is :math:`-1 / q_{rr}`, and the probabilities
    of being in each state later follow from :math:`P(t)`; their bounds
    come from the delta method over the intensities.

    Where a visit can record the wrong state, ``misclassification``
    names the pairs (true state, recorded state) it can confuse and the
    model becomes a hidden Markov model (R ``msm``'s ``ematrix``): each
    pair's probability is estimated with the intensities, the first
    visit's true state is drawn from ``initial_probabilities``, and
    :meth:`misclassification_matrix` and :meth:`viterbi` give the
    fitted probabilities and the most likely true states.

    Call the class method ``PanelMultiState.fit`` (or ``fit_from_df``); it
    returns a fitted instance. For covariates on the intensities use
    :class:`PanelMultiStateRegression`.

    References
    ----------
    Kalbfleisch, J. D. and Lawless, J. F. (1985), "The analysis of panel
    data under a Markov assumption", *Journal of the American Statistical
    Association*, 80(392), 863-871.

    Jackson, C. H. (2011), "Multi-state models for panel data: the msm
    package for R", *Journal of Statistical Software*, 38(8), 1-29.
    """

    @classmethod
    @takes_unit
    @refuses_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        s: npt.ArrayLike,
        i: npt.ArrayLike,
        obstype: npt.ArrayLike | None = None,
        transitions: Any = None,
        censored: dict | None = None,
        exact_entry: Any = None,
        pci: Any = None,
        misclassification: Any = None,
        initial_probabilities: Any = None,
    ) -> PanelMultiState:
        """
        Fit the transition intensities to the states seen at visits.

        Parameters
        ----------
        x : array_like
            The time of each visit (one row per visit).
        s : array_like
            The state seen at each visit; or a code from ``censored``
            where only a set of states is known.
        i : array_like
            The unit each visit belongs to.
        obstype : array_like, optional
            How each row was observed, one of ``'panel'`` (the default: a
            snapshot of the state at ``x``), ``'exact'`` (a move into
            ``s`` at exactly ``x``, the unit having stayed in its
            previous state until then; also a last row repeating the
            state, where it was seen to stay to ``x``) or
            ``'exact_entry'`` (an exactly timed entry into an absorbing
            state, from a state not seen). msm's ``obstype`` 1, 2 and 3.
            A unit's first row is its starting state, whatever it says.
        transitions : TransitionMatrix or list of (from, to)
            The allowed transitions (needed: moves cannot be read off
            visits).
        censored : dict, optional
            ``{code: states}``: a value of ``s`` that means the unit was
            in one of ``states`` (``{'alive': ['healthy', 'ill']}`` for a
            unit known to be alive at the end of follow-up, its state not
            seen).
        exact_entry : state or list of states, optional
            Absorbing states (death, scrapped) whose entry times are
            exact, from an unknown state just before: every row seeing
            them is ``obstype='exact_entry'`` (msm's ``deathexact``).
        pci : list of float, optional
            Times at which every intensity changes (piecewise-constant
            intensities): each period after the first multiplies each
            transition's intensity by its own factor, estimated.
        misclassification : list of (true, recorded) or dict, optional
            The pairs of states a visit can confuse: a unit truly in
            ``true`` may be recorded as ``recorded``, with a probability
            that is estimated (a hidden Markov model, msm's
            ``ematrix``). A dict ``{(true, recorded): probability}``
            holds a pair's probability at the value given (``None`` to
            estimate it). A state's own label in ``s`` is then a reading
            that may be wrong, while a code of ``censored`` and an
            ``exact_entry`` row state the true state (a code listing one
            state marks a visit whose state is known for certain).
            ``obstype='exact'`` rows are refused.
        initial_probabilities : dict, array_like or 'estimate', optional
            With ``misclassification``, the probability of each true
            state at a unit's first visit (msm's ``initprobs``): by
            default every unit is in the first state; a dict ``{state:
            probability}`` or one value per state gives them; and
            ``'estimate'`` estimates them (for the states some unit's
            first row could be a reading of).

        Returns
        -------
        PanelMultiState
            The fitted model.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.params.round(3)
        array([0.871, 0.374])
        >>> model.occupancy(2.0, "failed", from_state="ok").round(3)
        np.float64(0.302)
        """
        tm = _transition_matrix(transitions)
        hidden = _hidden_model(
            misclassification,
            initial_probabilities,
            tm,
            _check_exact_entry(exact_entry, tm),
        )
        data = _check_panel(
            x,
            s,
            i,
            None,
            obstype,
            tm,
            censored,
            exact_entry,
            pci,
            hidden=hidden is not None,
        )
        return cls._fit(data, [], None, hidden)

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        s_col: str,
        i_col: str,
        obstype_col: str | None = None,
        transitions: Any = None,
        censored: dict | None = None,
        exact_entry: Any = None,
        pci: Any = None,
        misclassification: Any = None,
        initial_probabilities: Any = None,
    ) -> PanelMultiState:
        """
        Fit the model to a DataFrame of visits, one row each; the columns
        are the arguments of :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.multistate import PanelMultiState
        >>> df = pd.DataFrame({
        ...     "unit": [1, 1, 1, 2, 2, 3, 3, 3],
        ...     "time": [0, 1, 2, 0, 2, 0, 1, 3],
        ...     "state": ["ok", "worn", "failed", "ok", "worn", "ok",
        ...               "ok", "worn"],
        ... })
        >>> model = PanelMultiState.fit_from_df(
        ...     df, "time", "state", "unit",
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.parameter_names
        ['ok -> worn: intensity', 'worn -> failed: intensity']
        """
        return fit_from_columns(cls, locals())

    def intensity_matrix(self, at: float | None = None) -> npt.NDArray:
        """
        The fitted transition intensity matrix :math:`Q` (``(K, K)``,
        rows summing to 0): element ``[a, b]`` is the rate of the move
        from state ``a`` to ``b``, the diagonal minus the rate of leaving
        each state. With ``pci``, those of the period holding ``at``
        (default: the first).

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.intensity_matrix().round(3)
        array([[-0.871,  0.871,  0.   ],
               [ 0.   , -0.374,  0.374],
               [ 0.   ,  0.   ,  0.   ]])
        """
        at = self.start if at is None else float(at)
        return self._matrix(np.zeros(self._layout.n_cov), at)

    def transition_probabilities(
        self, x: npt.ArrayLike, s: float | None = None
    ) -> npt.NDArray:
        """
        The transition probability matrices :math:`P(s, t)` at the times
        ``x``: element ``[..., a, b]`` is the probability of being in
        state ``b`` at ``x`` for a unit in state ``a`` at ``s`` (by
        default the earliest visit). Without ``pci`` this is
        :math:`\\exp\\{Q (t - s)\\}` (R ``msm``'s ``pmatrix.msm``).
        NaN before ``s``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.transition_probabilities(1.0).round(3)
        array([[0.418, 0.472, 0.109],
               [0.   , 0.688, 0.312],
               [0.   , 0.   , 1.   ]])
        """
        s = self._start(s)
        k = self.transitions.n_states
        xs = np.asarray(x, dtype=float)
        flat, ok = self._times(xs, s)
        out = np.full((flat.size, k, k), np.nan)
        if np.any(ok):
            U = np.zeros((int(ok.sum()), self._layout.n_cov))
            out[ok] = self._P(U, s, flat[ok], deriv=False)[0]
        return out.reshape(xs.shape + (k, k))

    @keeps_query_shape
    def occupancy(
        self,
        x: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> npt.NDArray:
        """
        The state occupation probability: the probability of being in
        ``state`` at ``x``.

        Parameters
        ----------
        x : array_like
            The times.
        state : any
            The state.
        s : float, optional
            The time the prediction starts from. Defaults to the earliest
            visit.
        from_state : any, optional
            The unit's state at ``s``. By default the units' first states
            seen, in proportion.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.occupancy([1, 2, 4], "worn").round(3)
        array([0.472, 0.522, 0.339])
        """
        s = self._start(s)
        flat = np.asarray(x, dtype=float).ravel()
        rows = np.zeros((flat.size, len(self.covariate_names)))
        return self._occ(flat, rows, state, s, from_state, se=False)

    @keeps_query_shape
    def occupancy_se(
        self,
        x: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> npt.NDArray:
        """
        The standard error of :meth:`occupancy`, by the delta method over
        the intensities (exact derivatives of the matrix exponential; the
        starting distribution taken as known).

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.occupancy_se(2.0, "failed").round(3)
        np.float64(0.181)
        """
        s = self._start(s)
        flat = np.asarray(x, dtype=float).ravel()
        rows = np.zeros((flat.size, len(self.covariate_names)))
        out = self._occ(flat, rows, state, s, from_state, se=True)
        self._warn_no_covariance(
            f"The standard error of the occupancy of {state!r} is"
        )
        return out

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on :meth:`occupancy`, from the
        delta-method standard error of :meth:`occupancy_se`. With
        ``from_state`` they are bounds on one element of
        :meth:`transition_probabilities`.

        Parameters
        ----------
        x, state, s, from_state
            As for :meth:`occupancy`.
        alpha_ci : float, optional
            One minus the confidence level (default 0.05).
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Which bounds.
        bound_type : ('log-log', 'plain'), str, optional
            ``'log-log'`` (the default) works on the log(-log) scale and
            keeps the bounds in (0, 1); ``'plain'`` is the estimate plus
            and minus ``z`` standard errors. (The names ``'exp'`` and
            ``'normal'`` were removed in v0.31.)
        method : ('wald', 'lr', 'bootstrap', 'bca'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            normal-approximation interval on the scale ``bound_type`` gives
            (``method`` is the kind of bound, ``bound_type`` the scale of
            this one). ``'lr'`` is the profile-likelihood interval (Cox &
            Hinkley 1974 §9.3) over every parameter, searched on the
            logit; ``'bootstrap'`` the percentile interval over ``n_boot``
            refits to the subjects drawn with replacement, each with every
            visit it has, every refit read from the same start and
            (without misclassification) the shares of the first states
            seen; ``'bca'`` the BCa interval of the same refits, as
            :meth:`param_cb` describes. ``bound_type`` is the Wald bound's
            alone. The ``'lr'`` bound can stop short of its region (the
            search does not find every extreme) and says so in a warning:
            compare it with ``'bootstrap'``.
        n_boot : int, optional
            The number of bootstrap refits, with ``method='bootstrap'``.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples (the refits are kept on
            the model for each ``n_boot`` and integer seed).

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.cb(2.0, "failed").round(3)
        array([0.041, 0.639])
        """
        check_alpha_ci(alpha_ci)
        method = check_bound_method(self, "cb", method, _METHODS)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            self._refuse_lr_no_maximum("cb")
        bound_type = check_bound_args(alpha_ci, bound, bound_type, self)
        if method != "wald":
            rows = np.zeros((np.size(x), len(self.covariate_names)))
            return self._occupancy_by(
                method, x, rows, state, s, from_state, alpha_ci, bound,
                n_boot, random_state,
            )  # fmt: skip
        p = self.occupancy(x, state, s, from_state)
        # (occupancy_se's value, without its warning: the bound's own
        # warning below says it)
        start = self._start(s)
        flat = np.asarray(x, dtype=float).ravel()
        rows = np.zeros((flat.size, len(self.covariate_names)))
        se = self._occ(flat, rows, state, start, from_state, se=True)
        self._warn_no_wald(f"the occupancy of {state!r}")
        se = self._off_the_ends(p, se, flat, rows, state, start, from_state)
        return self._cb(p, se, alpha_ci, bound, bound_type)

    def mean_sojourn(self, state: Any) -> float:
        """
        The mean time a unit stays in ``state`` each time it enters it,
        :math:`-1 / q_{rr}` (R ``msm``'s ``sojourn.msm``). Refused for an
        absorbing state and for a model with ``pci``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> round(model.mean_sojourn("ok"), 3)
        1.148
        """
        rows = np.zeros((1, len(self.covariate_names)))
        return float(np.exp(self._sojourn(state, rows)[0]))

    @wald_needs_a_maximum
    def sojourn_cb(
        self,
        state: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        The confidence bound on :meth:`mean_sojourn`; the Wald bound (the
        default) is on the log scale (so it
        stays positive).

        ``method`` is the kind of bound: ``'wald'`` (the default) is the
        delta-method interval described above, ``'lr'`` the
        profile-likelihood interval (Cox & Hinkley 1974 §9.3) over every
        parameter, searched on the log, and ``'bootstrap'`` the
        percentile interval over ``n_boot`` refits to the subjects drawn
        with replacement, each with every visit it has (seeded by
        ``random_state``), and ``'bca'`` the BCa interval of the same
        refits, as :meth:`param_cb` describes. The ``'lr'`` bound can stop
        short of its region (the search does not find every extreme) and
        says so in a warning: compare it with ``'bootstrap'``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiState
        >>> model = PanelMultiState.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model.sojourn_cb("ok").round(3)
        array([0.394, 3.346])
        """
        check_alpha_ci(alpha_ci)
        method = check_bound_method(self, "sojourn_cb", method, _METHODS)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            self._refuse_lr_no_maximum("sojourn_cb")
        rows = np.zeros((1, len(self.covariate_names)))
        if method != "wald":
            return self._sojourn_by(
                method, state, rows, alpha_ci, bound, n_boot, random_state
            )
        return self._sojourn_cb(state, rows, alpha_ci, bound)

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, JSON-serialisable dict: the visits
        and the fitted parameters with their covariance. The reloaded
        model predicts, and bounds, exactly as the original, without
        refitting.
        """
        return stamp_schema({"model": "PanelMultiState", **self._data_dict()})

    @classmethod
    def from_dict(cls, model_dict: dict) -> PanelMultiState:
        """Rebuild the model from :meth:`to_dict`."""
        require_model_tag(
            model_dict, "PanelMultiState", "a panel multi-state model"
        )
        return cls._from_data_dict(model_dict)

    def __repr__(self) -> str:
        return "\n".join(
            self._repr_lines(
                "Panel multi-state model (a Markov model of states seen "
                "at visits)"
            )
        )


@refuses_fit_bayes(
    "PanelMultiStateRegression",
    NO_TARGET,
    "For the same model (constant intensities) use "
    "ParametricPanelMultiStateRegression.fit_bayes(..., "
    "model=surpyval.ExponentialPH, priors=...); or fit and its bounds.",
)
@names_its_missing_bounds
class PanelMultiStateRegression(_PanelMultiStateBase):
    r"""
    A multi-state Markov model for panel data with covariates on the
    transition intensities: :math:`q_{rs}(z) = q_{rs} \exp(\beta_{rs}^T
    z)`, each transition with its own coefficients, or one coefficient for
    every transition for the covariates named in ``shared``.

    Covariates may change from visit to visit: those of a row hold over
    the gap that starts at it (as in R ``msm``). Otherwise the model is
    :class:`PanelMultiState`; its predictions are for given covariates.

    With ``misclassification``, covariates can act on the
    misclassification probabilities too
    (``misclassification_covariates``, as R ``msm``'s ``misccovariates``):
    a visit's reading is wrong with the probabilities of a multinomial
    logit against a correct reading, :math:`\log(e_{ro}(z) / e_{rr}(z)) =
    \log(e_{ro}(0) / e_{rr}(0)) + \gamma_{ro}^T z`, ``z`` being the
    covariates at that visit. And on the initial probabilities
    (``initial_covariates``, ``initcovariates``), by a multinomial logit
    against the first state a unit could start in, at the covariates of
    its first visit.

    Call the class method ``PanelMultiStateRegression.fit`` (or
    ``fit_from_df``); it returns a fitted instance.

    References
    ----------
    Marshall, G. and Jones, R. H. (1995), "Multi-state models and
    diabetic retinopathy", *Statistics in Medicine*, 14(18), 1975-1983.

    Jackson, C. H. (2011), "Multi-state models for panel data: the msm
    package for R", *Journal of Statistical Software*, 38(8), 1-29.
    """

    _regression = True

    @classmethod
    @takes_unit
    @refuses_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        s: npt.ArrayLike,
        i: npt.ArrayLike,
        obstype: npt.ArrayLike | None = None,
        transitions: Any = None,
        censored: dict | None = None,
        exact_entry: Any = None,
        pci: Any = None,
        shared: Any = None,
        misclassification: Any = None,
        initial_probabilities: Any = None,
        misclassification_covariates: Any = None,
        initial_covariates: Any = None,
        intensity_covariates: Any = None,
    ) -> PanelMultiStateRegression:
        """
        Fit the transition intensities and the covariates' effects on
        them to the states seen at visits.

        Parameters
        ----------
        x : array_like
            The time of each visit.
        Z : array_like
            The covariates, one row per visit; a row's values hold until
            the unit's next visit.
        s, i, obstype, transitions, censored, exact_entry, pci
            As for :meth:`PanelMultiState.fit`.
        shared : str, int or list, optional
            Covariates (names or column numbers) whose one coefficient
            applies to every transition.
        misclassification, initial_probabilities
            As for :meth:`PanelMultiState.fit`: the states a visit can
            confuse, and the first states' probabilities.
        misclassification_covariates : dict, or str, int or list, optional
            Which covariates act on which misclassification
            probabilities (msm's ``misccovariates``): a dict ``{(true
            state, recorded state): covariates}`` over pairs of
            ``misclassification``, each covariate a name or a column
            number of ``Z``; or covariates alone, which act on every pair
            whose probability is estimated. Each pair has its own
            coefficient: the log odds ratio of that reading against a
            correct one per unit of the covariate, whose value is that of
            the visit the reading was taken at. By default the
            probabilities are the same for every visit.
        initial_covariates : dict, or str, int or list, optional
            Which covariates act on which initial probabilities (msm's
            ``initcovariates``), with ``initial_probabilities="estimate"``:
            a dict ``{state: covariates}``, or covariates alone, which act
            on every one. A coefficient is the log odds ratio of that
            state against the first that a unit in the data could start
            in, per unit of the covariate, whose value is that of the
            unit's first visit. By default they are the same for every
            unit.
        intensity_covariates : str, int or list, optional
            The covariates that act on the intensities, by default every
            column of ``Z``, one named in
            ``misclassification_covariates`` or ``initial_covariates``
            included. Name them to keep
            a covariate of the readings alone (the kind of test, who read
            it) off the intensities; ``[]`` for none.

        Returns
        -------
        PanelMultiStateRegression
            The fitted model.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiStateRegression
        >>> model = PanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2],
        ...     Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn", "ok", "ok"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     shared=0,
        ... )
        >>> model.parameter_names
        ['ok -> worn: intensity', 'worn -> failed: intensity', 'z0']

        A covariate that acts on the readings alone, the test used at
        each visit:

        >>> model = PanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3, 4, 5] * 4,
        ...     Z=[0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0,
        ...        0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0],
        ...     s=["ok", "ok", "ok", "worn", "ok", "worn",
        ...        "ok", "ok", "worn", "worn", "ok", "worn",
        ...        "ok", "worn", "ok", "worn", "worn", "ok",
        ...        "ok", "ok", "ok", "ok", "ok", "worn"],
        ...     i=[1] * 6 + [2] * 6 + [3] * 6 + [4] * 6,
        ...     transitions=[("ok", "worn")],
        ...     misclassification=[("worn", "ok")],
        ...     misclassification_covariates={("worn", "ok"): 0},
        ...     intensity_covariates=[],
        ... )
        >>> model.parameter_names[1:]
        ['worn recorded as ok: probability', 'worn recorded as ok: z0']
        """
        from surpyval.multistate.regression import _covariates

        x_arr = numeric_array(x, "x")
        if Z is None:
            raise ValueError(
                "Z is needed; without covariates use PanelMultiState."
            )
        _, names = _covariates(Z, int(np.size(x_arr)))
        tm = _transition_matrix(transitions)
        hidden = _hidden_model(
            misclassification,
            initial_probabilities,
            tm,
            _check_exact_entry(exact_entry, tm),
            misclassification_covariates,
            initial_covariates,
            names,
        )
        on_intensities = _intensity_columns(
            intensity_covariates, names, shared, hidden
        )
        data = _check_panel(
            x,
            s,
            i,
            Z,
            obstype,
            tm,
            censored,
            exact_entry,
            pci,
            hidden=hidden is not None,
        )
        if hidden is not None and initial_covariates is not None:
            free = _initial_support(hidden, data).initial_free
            check_initial_states(initial_covariates, free, tm)
        return cls._fit(data, names, shared, hidden, on_intensities)

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: Any,
        s_col: str,
        i_col: str,
        obstype_col: str | None = None,
        transitions: Any = None,
        censored: dict | None = None,
        exact_entry: Any = None,
        pci: Any = None,
        shared: Any = None,
        misclassification: Any = None,
        initial_probabilities: Any = None,
        misclassification_covariates: Any = None,
        initial_covariates: Any = None,
        intensity_covariates: Any = None,
    ) -> PanelMultiStateRegression:
        """
        Fit the model to a DataFrame of visits; the columns are the
        arguments of :meth:`fit` (``Z_cols`` a column name or a list of
        them, which name the covariates).

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.multistate import PanelMultiStateRegression
        >>> df = pd.DataFrame({
        ...     "unit": [1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
        ...     "time": [0, 1, 2, 0, 2, 0, 1, 3, 0, 2],
        ...     "state": ["ok", "worn", "failed", "ok", "worn", "ok",
        ...               "ok", "worn", "ok", "ok"],
        ...     "heavy": [1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        ... })
        >>> model = PanelMultiStateRegression.fit_from_df(
        ...     df, "time", "heavy", "state", "unit",
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     shared="heavy",
        ... )
        >>> model.covariate_names
        ['heavy']
        """
        return fit_from_columns(cls, locals(), read={"Z_cols": named_columns})

    @property
    def betas(self) -> npt.NDArray:
        """``(transitions, covariates)``: each transition's coefficient
        of each covariate (a log intensity ratio per unit of it), the
        same down a shared covariate's column; NaN for an aliased one,
        and 0 for one that ``intensity_covariates`` keeps off the
        intensities."""
        tm = self.transitions
        p = len(self.covariate_names)
        out = np.zeros((tm.n_transitions, p))
        out[:, self.aliased] = np.nan
        phi = self._phi()
        L = self._layout
        for c, j in enumerate(self._kept):
            out[:, j] = phi[L.cov_index[c]]
        return out

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` that could not be estimated (constant, or
        a combination of others, over the gaps between visits), of those
        that act on the intensities. (A coefficient on a
        misclassification probability that could not be is ``nan`` in
        :attr:`misclassification_betas`.)"""
        on = self._on_intensities
        if on is None:
            on = np.arange(len(self.covariate_names))
        return np.setdiff1d(on, self._kept)

    @property
    def misclassification_betas(self) -> npt.NDArray:
        """``(pairs, covariates)``: each covariate's coefficient on each
        misclassification probability, the pairs in the order of
        :attr:`misclassification` (the log odds ratio of that reading
        against a correct one, per unit of the covariate): 0 where it
        does not act, NaN where its coefficient could not be estimated
        (the column constant, or a combination of others, over the
        readings that inform the pair)."""
        hd = self._needs_hidden("misclassification_betas")
        g = self._theta[self._layout.P + hd.n_e : self._layout.P + hd.n_emit]
        out = np.zeros((len(hd.pairs), len(self.covariate_names)))
        out[hd.free] = hd.effects.betas(
            g, (hd.free_pairs, len(self.covariate_names))
        )
        return out

    @property
    def initial_betas(self) -> npt.NDArray:
        """``(states, covariates)``: each covariate's coefficient on each
        state's initial probability (the log odds ratio of that state
        against the first a unit could start in, per unit of the
        covariate): 0 where it does not act (as for that first state),
        NaN where its coefficient could not be estimated (the column
        constant, or a combination of others, over the units' first
        visits)."""
        hd = self._needs_hidden("initial_betas")
        p = len(self.covariate_names)
        out = np.zeros((self.transitions.n_states, p))
        g = self._theta[self._n_params - hd.initial_effects.n :]
        out[hd.initial_states] = hd.initial_effects.betas(
            g, (hd.initial_states, p)
        )
        return out

    def initial_state_probabilities(self, Z: npt.ArrayLike) -> npt.NDArray:
        """
        The probability of each state at the first visit of a unit with
        the covariates ``Z`` there (one row), in the order of
        :attr:`states`: where a prediction for ``Z`` starts by default.
        They depend on ``Z`` only where ``initial_covariates`` acts on
        them; :attr:`initial_probabilities` are those at ``Z = 0``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiStateRegression
        >>> model = PanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3] * 8,
        ...     Z=[0] * 16 + [1] * 16,
        ...     s=["ok", "ok", "worn", "worn", "ok", "ok", "ok", "worn",
        ...        "worn", "worn", "worn", "worn", "ok", "worn", "ok", "worn",
        ...        "worn", "worn", "ok", "worn", "worn", "worn", "worn",
        ...        "worn", "ok", "ok", "ok", "worn", "worn", "ok", "worn",
        ...        "worn"],
        ...     i=[1] * 4 + [2] * 4 + [3] * 4 + [4] * 4
        ...     + [5] * 4 + [6] * 4 + [7] * 4 + [8] * 4,
        ...     transitions=[("ok", "worn")],
        ...     misclassification={("worn", "ok"): 0.2},
        ...     initial_probabilities="estimate",
        ...     initial_covariates=0,
        ...     intensity_covariates=[],
        ... )
        >>> model.initial_state_probabilities([0]).round(2)
        array([0.7, 0.3])
        >>> model.initial_state_probabilities([1]).round(2)
        array([0.22, 0.78])
        """
        z = self._z(Z)
        if self._starts_by_covariates(None):
            return self._starts(z)[0][0]
        return self.initial_probabilities

    def _emission_row(self, method: str, Z: Any) -> Any:
        """The covariate row ``method`` was given for the
        misclassification probabilities: needed where covariates act on
        them."""
        hd = self._needs_hidden(method)
        if Z is not None:
            return self._z(Z)
        if hd.effects.n:
            raise ValueError(
                f"{method} needs Z, one row of covariates: "
                "'misclassification_covariates' makes the "
                "misclassification probabilities of this model depend on "
                "them."
            )
        return None

    def misclassification_matrix(
        self, Z: npt.ArrayLike | None = None
    ) -> npt.NDArray:
        """
        The fitted misclassification matrix (as
        :meth:`PanelMultiState.misclassification_matrix`) of a visit with
        the covariates ``Z``, one row of every covariate of the model.
        ``Z`` is needed where ``misclassification_covariates`` acts on
        the probabilities, and changes nothing where it was not given.

        :meth:`param_cb` bounds a probability at ``Z = 0``: for its bound
        at another row, fit with that row subtracted from ``Z``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiStateRegression
        >>> model = PanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3, 4, 5] * 4,
        ...     Z=[0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0,
        ...        0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0],
        ...     s=["ok", "ok", "ok", "worn", "ok", "worn",
        ...        "ok", "ok", "worn", "worn", "ok", "worn",
        ...        "ok", "worn", "ok", "worn", "worn", "ok",
        ...        "ok", "ok", "ok", "ok", "ok", "worn"],
        ...     i=[1] * 6 + [2] * 6 + [3] * 6 + [4] * 6,
        ...     transitions=[("ok", "worn")],
        ...     misclassification=[("worn", "ok")],
        ...     misclassification_covariates=0,
        ...     intensity_covariates=[],
        ... )
        >>> model.misclassification_matrix([0]).round(2)
        array([[1.  , 0.  ],
               [0.29, 0.71]])
        >>> model.misclassification_matrix([1]).round(2)
        array([[1.  , 0.  ],
               [0.59, 0.41]])
        """
        Z = self._emission_row("misclassification_matrix", Z)
        return self._emission("misclassification_matrix", Z)[0]

    def misclassification_matrix_se(
        self, Z: npt.ArrayLike | None = None
    ) -> npt.NDArray:
        """
        The standard errors of :meth:`misclassification_matrix` at ``Z``,
        by the delta method (as
        :meth:`PanelMultiState.misclassification_matrix_se`).
        """
        return self._misclassification_se(
            self._emission_row("misclassification_matrix_se", Z)
        )

    def _z(self, Z: Any) -> npt.NDArray:
        z = np.asarray(Z, dtype=float).ravel()
        if z.size != len(self.covariate_names):
            raise ValueError(
                f"Z must be one row of {len(self.covariate_names)} "
                "covariate(s)."
            )
        return z.reshape(1, -1)

    def _rows(self, Z: Any, size: int) -> npt.NDArray:
        p = len(self.covariate_names)
        Z = np.asarray(Z, dtype=float)
        if Z.ndim <= 1:
            Z = Z.reshape(1, -1)
        if Z.shape[1] != p:
            raise ValueError(
                f"Z must have {p} covariate column(s); got {Z.shape[1]}."
            )
        if Z.shape[0] == 1:
            return np.repeat(Z, size, axis=0)
        if Z.shape[0] != size:
            raise ValueError(
                "Z must be one covariate row for every time, or one row "
                f"per time ({size}); got {Z.shape[0]} rows."
            )
        return Z

    def intensity_matrix(
        self, Z: npt.ArrayLike, at: float | None = None
    ) -> npt.NDArray:
        """
        The transition intensity matrix :math:`Q(z)` for one covariate
        row ``Z`` (as :meth:`PanelMultiState.intensity_matrix`).

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiStateRegression
        >>> model = PanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2],
        ...     Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn", "ok", "ok"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     shared=0,
        ... )
        >>> model.intensity_matrix([1]).shape
        (3, 3)
        """
        z = self._z(Z)
        at = self.start if at is None else float(at)
        return self._matrix(self._u(z)[0], at)

    def transition_probabilities(
        self, x: npt.ArrayLike, Z: npt.ArrayLike, s: float | None = None
    ) -> npt.NDArray:
        """
        The predicted transition probability matrices :math:`P(s, t \\mid
        z)` at the times ``x`` for one covariate row ``Z``. NaN before
        ``s``.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiStateRegression
        >>> model = PanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2],
        ...     Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn", "ok", "ok"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     shared=0,
        ... )
        >>> model.transition_probabilities(1.0, [1]).shape
        (3, 3)
        """
        s = self._start(s)
        z = self._z(Z)
        k = self.transitions.n_states
        xs = np.asarray(x, dtype=float)
        flat, ok = self._times(xs, s)
        out = np.full((flat.size, k, k), np.nan)
        if np.any(ok) and np.all(np.isfinite(z)):
            U = np.repeat(self._u(z), int(ok.sum()), axis=0)
            out[ok] = self._P(U, s, flat[ok], deriv=False)[0]
        return out.reshape(xs.shape + (k, k))

    @keeps_query_shape
    def occupancy(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> npt.NDArray:
        """
        The predicted state occupation probability: the probability of
        being in ``state`` at ``x`` for a unit with covariates ``Z`` (one
        row for every time, or one row per time; NaN for a row with a
        missing covariate). ``s`` and ``from_state`` are as for
        :meth:`PanelMultiState.occupancy`.

        Examples
        --------
        >>> from surpyval.multistate import PanelMultiStateRegression
        >>> model = PanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2],
        ...     Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn", "ok", "ok"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     shared=0,
        ... )
        >>> model.occupancy([2, 2], [[0], [1]], "failed").shape
        (2,)
        """
        s = self._start(s)
        flat = np.asarray(x, dtype=float).ravel()
        rows = self._rows(Z, flat.size)
        return self._occ(flat, rows, state, s, from_state, se=False)

    @keeps_query_shape
    def occupancy_se(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> npt.NDArray:
        """
        The delta-method standard error of :meth:`occupancy`, over the
        intensities and the coefficients.
        """
        s = self._start(s)
        flat = np.asarray(x, dtype=float).ravel()
        rows = self._rows(Z, flat.size)
        out = self._occ(flat, rows, state, s, from_state, se=True)
        self._warn_no_covariance(
            f"The standard error of the occupancy of {state!r} is"
        )
        return out

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on :meth:`occupancy` (as
        :meth:`PanelMultiState.cb`, ``method``, ``n_boot`` and
        ``random_state`` included: the likelihood-ratio bound is over
        every intensity and coefficient, and each bootstrap refit is read
        at the same covariates ``Z``).
        """
        check_alpha_ci(alpha_ci)
        method = check_bound_method(self, "cb", method, _METHODS)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            self._refuse_lr_no_maximum("cb")
        bound_type = check_bound_args(alpha_ci, bound, bound_type, self)
        if method != "wald":
            rows = self._rows(Z, np.size(x))
            return self._occupancy_by(
                method, x, rows, state, s, from_state, alpha_ci, bound,
                n_boot, random_state,
            )  # fmt: skip
        p = self.occupancy(x, Z, state, s, from_state)
        # (occupancy_se's value, without its warning: the bound's own
        # warning below says it)
        start = self._start(s)
        flat = np.asarray(x, dtype=float).ravel()
        rows = self._rows(Z, flat.size)
        se = self._occ(flat, rows, state, start, from_state, se=True)
        self._warn_no_wald(f"the occupancy of {state!r}")
        se = self._off_the_ends(p, se, flat, rows, state, start, from_state)
        return self._cb(p, se, alpha_ci, bound, bound_type)

    def mean_sojourn(self, state: Any, Z: npt.ArrayLike) -> float:
        """The mean stay in ``state`` for a unit with covariates ``Z``
        (as :meth:`PanelMultiState.mean_sojourn`)."""
        z = self._z(Z)
        if np.any(~np.isfinite(z)):
            return np.nan
        return float(np.exp(self._sojourn(state, z)[0]))

    @wald_needs_a_maximum
    def sojourn_cb(
        self,
        state: Any,
        Z: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """The confidence bound on :meth:`mean_sojourn` (as
        :meth:`PanelMultiState.sojourn_cb`, ``method``, ``n_boot`` and
        ``random_state`` included)."""
        check_alpha_ci(alpha_ci)
        method = check_bound_method(self, "sojourn_cb", method, _METHODS)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            self._refuse_lr_no_maximum("sojourn_cb")
        if method != "wald":
            return self._sojourn_by(
                method, state, self._z(Z), alpha_ci, bound, n_boot,
                random_state,
            )  # fmt: skip
        return self._sojourn_cb(state, self._z(Z), alpha_ci, bound)

    def to_dict(self) -> dict:
        """Serialise the model to a plain, JSON-serialisable dict (as
        :meth:`PanelMultiState.to_dict`)."""
        return stamp_schema(
            {"model": "PanelMultiStateRegression", **self._data_dict()}
        )

    @classmethod
    def from_dict(cls, model_dict: dict) -> PanelMultiStateRegression:
        """Rebuild the model from :meth:`to_dict`."""
        require_model_tag(
            model_dict,
            "PanelMultiStateRegression",
            "a panel multi-state regression",
        )
        return cls._from_data_dict(model_dict)

    def __repr__(self) -> str:
        return "\n".join(
            self._repr_lines(
                "Panel multi-state regression (a Markov model of states "
                "seen at visits, covariates on the intensities)"
            )
        )
