"""The rows of a family whose logs of ``F`` and ``S`` are right however far
out an age is (``Family.log_tails``): each term is then what it is written
as, whatever the parameters, and all the ages of the data are worked out
together, once. (The other families are asked where a probability rounds to
0, and answered there by a form of its own: ``_given_window``.)"""

from __future__ import annotations

from typing import Any

import numpy as np

from surpyval.pymc._logp import Family, log1mexp


def lived(
    index: np.ndarray, xs: np.ndarray, support: tuple
) -> tuple[np.ndarray, np.ndarray]:
    """Of the running rows ``index``, last seen at ``xs``, those that say
    something: one seen at the start of the support, at age 0, or before has
    a term of 0 whatever the parameters, and ``log 0`` in its slopes."""
    some = np.asarray(xs, dtype=float) > support[0]
    return index[some], np.asarray(xs)[some]


class _Ages:
    """The ages at which ``S`` and ``F`` are asked for, each with its row,
    and the answers."""

    def __init__(self) -> None:
        self.asked: list[tuple[np.ndarray, np.ndarray]] = []
        self.size = 0

    def ask(self, ages: np.ndarray, rows: np.ndarray) -> slice:
        """Where the answers for these ages will be."""
        start, self.size = self.size, self.size + len(ages)
        self.asked.append((np.asarray(ages, dtype=float), np.asarray(rows)))
        return slice(start, self.size)

    def work_out(
        self, pt: Any, family: Family, theta: list
    ) -> tuple[Any, Any, np.ndarray]:
        """``log S`` and ``log F`` of the distinct ages, and which of them
        each that was asked for is."""
        assert family.log_tails is not None
        ages = np.concatenate([a for a, _ in self.asked])
        rows = np.concatenate([r for _, r in self.asked])
        if all(p.ndim == 0 for p in theta):
            rows = np.zeros_like(rows)
        both, place = np.unique(
            np.column_stack([ages, rows]), axis=0, return_inverse=True
        )
        own = both[:, 1].astype(int)
        log_s, log_f = family.log_tails(
            pt, both[:, 0], *[p if p.ndim == 0 else p[own] for p in theta]
        )
        return log_s, log_f, place.reshape(-1)


def exact_rows(
    pt: Any,
    family: Family,
    support: tuple,
    data: Any,
    theta: list,
) -> tuple[Any, Any]:
    """The log term of each row of ``data`` and that of the window of each
    truncated one (``None`` without any), at the parameters ``theta``
    (scalars, or one value a row)."""
    ages = _Ages()
    rows = len(data.c)
    # (rows of the answer, where to find them, S or F)
    single: list[tuple[np.ndarray, slice, bool]] = []

    def window(lo: np.ndarray, hi: np.ndarray, index: np.ndarray) -> Any:
        lo_in = np.isfinite(lo) & (lo > support[0])
        hi_in = np.isfinite(hi) & (hi < support[1])
        out = []
        for some, ends in (
            (lo_in & hi_in, (lo, hi)),
            (lo_in & ~hi_in, (lo, None)),
            (~lo_in & hi_in, (None, hi)),
        ):
            at = np.flatnonzero(some)
            if at.size:
                out.append(
                    (
                        at,
                        *(
                            None if e is None else ages.ask(e[at], index[at])
                            for e in ends
                        ),
                    )
                )
        return len(lo), out

    for mask, xs, of_s in (
        (data.mask_r, data.x_r, True),
        (data.mask_l, data.x_l, False),
    ):
        index = np.flatnonzero(mask)
        if of_s:
            index, xs = lived(index, xs, support)
        if index.size:
            single.append((index, ages.ask(xs, index), of_s))
    inside: Any = None
    seen: Any = None
    if data.mask_i.any():
        i_rows = np.flatnonzero(data.mask_i)
        inside = window(
            data.x_il.astype(float), data.x_ir.astype(float), i_rows
        )
    if data.truncated_mask.any():
        seen = window(
            data.x_tl.astype(float),
            data.x_tr.astype(float),
            np.flatnonzero(data.truncated_mask),
        )

    log_s: Any = None
    log_f: Any = None
    place: Any = None
    if ages.size:
        log_s, log_f, place = ages.work_out(pt, family, theta)

    def terms(of: Any) -> Any:
        """``log[F(hi) - F(lo)]`` of the windows ``of``, from ``F`` in the
        lower half and from ``S`` in the upper, where ``F`` rounds to 1."""
        size, parts = of
        out = pt.zeros(size)
        for at, lo, hi in parts:
            if lo is None:
                value = log_f[place[hi]]
            elif hi is None:
                value = log_s[place[lo]]
            else:
                log_fa, log_fb = log_f[place[lo]], log_f[place[hi]]
                log_sa, log_sb = log_s[place[lo]], log_s[place[hi]]
                upper = log_fa > -np.log(2.0)
                value = pt.switch(upper, log_sa, log_fb) + log1mexp(
                    pt, pt.switch(upper, log_sb - log_sa, log_fa - log_fb)
                )
            out = pt.set_subtensor(out[at], value)
        return out

    out = pt.zeros(rows)
    if data.mask_o.any():
        index = np.flatnonzero(data.mask_o)
        p = [v if v.ndim == 0 else v[index] for v in theta]
        out = pt.set_subtensor(
            out[index], family.log_df(pt, data.x_o.astype(float), *p)
        )
    for index, where, of_s in single:
        out = pt.set_subtensor(
            out[index], (log_s if of_s else log_f)[place[where]]
        )
    if inside is not None:
        out = pt.set_subtensor(out[i_rows], terms(inside))
    return out, None if seen is None else terms(seen)


def given_windows(pt: Any, data: Any, terms: Any, windows: Any) -> Any:
    """The ``terms`` of the rows less those of the ``windows``, row by row:
    of a unit sure to have failed before its window opens both are enormous
    and cancel, but summed with the other rows' first they take those along."""
    if windows is None:
        return terms
    seen = np.flatnonzero(data.truncated_mask)
    return pt.set_subtensor(terms[seen], terms[seen] - windows)
