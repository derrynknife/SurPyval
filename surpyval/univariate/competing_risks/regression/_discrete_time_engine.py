r"""The likelihood of the discrete-time competing-risks regression
(:mod:`~surpyval.univariate.competing_risks.regression.
discrete_time_causes`), its fit, and the cumulative incidence it gives with
its derivatives.

At one count a unit at risk survives or fails from one of the causes. With
:math:`\eta_j` the linear predictor of cause :math:`j` and :math:`u = \log
\sum_l e^{\eta_l}`, both links are

.. math::

    P(j) = p(u)\, \pi_j, \qquad \pi_j = e^{\eta_j - u},

``p`` the inverse link of the binary regression: ``expit(u)`` gives the
baseline-category logit, :math:`e^{\eta_j} / (1 + \sum_l e^{\eta_l})`, and
:math:`1 - \exp(-e^u)` the grouped proportional hazards,
:math:`(e^{\eta_j} / S)(1 - e^{-S})` with :math:`S = \sum_l e^{\eta_l}`. So
the log-likelihood of a row is the binomial one of "failed or not" at
``u`` (:mod:`surpyval.univariate.binomial_regression`'s) plus
:math:`\sum_j y_j (\eta_j - u)`, the split of the failures between the
causes. It is concave under both links: a sum of :math:`\eta_j`, which are
linear, and of functions concave and falling in ``u``, itself convex.

Under a free baseline a cause with no failure on a count has hazard 0
there, and a count on which every unit at risk failed has a hazard of 1
split between its causes: only the differences of their linear predictors
are left in the likelihood, which is then the split alone, one cause's
baseline held at 0.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.discrete_time_parts import (
    DECREMENT,
    MAX_ITER,
    hazard_curvature,
    hazard_slope,
    hazard_terms,
    link_pieces,
    person_period,
    row_log_likelihood,
    row_products,
)

__all__: list[str] = []

# A cumulative hazard past which its survival underflows.
_GONE = 745.0
# The information a trial has about the least determined direction of the
# coefficients (in the fit's own, scaled, coordinates) above which a point
# where the score is 0 is the maximum: with none finite, it falls to 0
# with the score.
_DETERMINED = 1e-8
# The counts a log baseline's incidence is summed over for its limit, and
# the survival left at which the sum is that limit.
_LAST_COUNT = 2**20
_SPENT = 1e-13


def remembered(f: Callable[[npt.NDArray], Any]) -> Callable:
    """``f`` with its last two values kept: a profile's step asks for the
    value at the point it left and again at the one it took."""
    kept: dict[bytes, Any] = {}

    def value(b: npt.NDArray) -> Any:
        key = b.tobytes()
        if key not in kept:
            if len(kept) == 2:
                del kept[next(iter(kept))]
            kept[key] = f(b)
        return kept[key]

    return value


def split(eta: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """``u = log sum exp(eta)`` over the causes (the last axis) and each
    cause's share ``exp(eta - u)``, 0 where no cause is at work (every
    ``eta`` ``-inf``)."""
    top = np.max(eta, axis=-1)
    idle = top == -np.inf
    base = np.where(idle, 0.0, top)
    # (a unit's one cause has u = eta to the bit)
    u = np.where(
        idle, top, base + np.log(_total(np.exp(eta - base[..., None]), idle))
    )
    with np.errstate(invalid="ignore"):
        share = np.exp(eta - np.where(idle, 0.0, u)[..., None])
    return u, share


def _total(values: npt.NDArray, idle: npt.NDArray) -> npt.NDArray:
    """The sum over the last axis, cause by cause (so that it is the same
    whatever rows it is worked out with), 1 where ``idle``."""
    out = np.zeros(values.shape[:-1])
    for j in range(values.shape[-1]):
        out = out + values[..., j]
    return np.where(idle, 1.0, out)


class Design:
    """The person-period rows of a data set, grouped by count and
    covariates, with each cause's failures, and the columns of each cause's
    linear predictor (in the fit's own, centred and scaled, coordinates).

    ``cause`` is the cause of each row's failure, 0 to ``causes - 1``, and
    -1 for a censored one. ``kept`` are the columns of ``Z`` each cause has
    (the causes' own, as one may be determined where another is not);
    ``within`` instead leaves out of each cause's ``within`` those the data
    do not determine."""

    def __init__(
        self,
        x: npt.NDArray,
        cause: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
        causes: int,
        baseline: str,
        kept: list[npt.NDArray] | None = None,
        within: list[npt.NDArray] | None = None,
    ) -> None:
        self.baseline = baseline
        self.C = causes
        idx, k, failed = person_period(x, np.where(cause < 0, 1, 0), n, tl)
        keys = np.column_stack([k, Z[idx]])
        if keys.shape[0]:
            uniq, inv = np.unique(keys, axis=0, return_inverse=True)
            inv = inv.ravel()
        else:
            uniq, inv = np.zeros((0, 1 + Z.shape[1])), np.zeros(0, int)
        R = uniq.shape[0]
        m = np.bincount(inv, weights=n[idx], minlength=R)
        Y = np.zeros((R, causes))
        for j in range(causes):
            of = np.where(failed & (cause[idx] == j), n[idx], 0.0)
            Y[:, j] = np.bincount(inv, weights=of, minlength=R)
        k, Zr = uniq[:, 0], uniq[:, 1:]
        #: The unit-counts at risk, and the failures of each cause.
        self.trials = float(m.sum())
        self.failures = Y.sum(axis=0)
        self.K = K = int(k.max()) if R else 0
        at = k.astype(int)
        # Which causes are at work on each count (index 0 unused), and
        # the counts every unit at risk failed on.
        if baseline == "free":
            fails = np.zeros((K + 1, causes))
            for j in range(causes):
                fails[:, j] = np.bincount(at, weights=Y[:, j], minlength=K + 1)
            risk = np.bincount(at, weights=m, minlength=K + 1)
            self.on = fails > 0
            self.certain = (risk > 0) & (fails.sum(axis=1) == risk)
        else:
            self.on = np.tile(self.failures > 0, (K + 1, 1))
            self.certain = np.zeros(K + 1, dtype=bool)
        #: The cause whose baseline is held at 0 on a certain count.
        self.ref = np.argmax(self.on, axis=1)
        # Each cause's column of its baseline at each count, -1 for none.
        self.col = np.full((K + 1, causes), -1)
        self.periods: list[npt.NDArray] = []
        for j in range(causes):
            own = self.on[:, j] & ~(self.certain & (self.ref == j))
            counts = np.flatnonzero(own if baseline == "free" else own[:0])
            self.periods.append(counts)
            self.col[counts, j] = np.arange(counts.size)
        plain = {"constant": 1, "log": 2}
        self.q = [
            (
                self.periods[j].size
                if baseline == "free"
                else plain[baseline] * int(self.failures[j] > 0)
            )
            for j in range(causes)
        ]
        told = np.ones(R, dtype=bool)
        if baseline == "free":
            # (no failure, or a certain one of one cause, tells nothing)
            many = self.on.sum(axis=1)
            told = (many > np.where(self.certain, 1, 0))[at]
        self.k, self.Y, self.m = k[told], Y[told], m[told]
        self.y = self.Y.sum(axis=1)
        self.sure = self.certain[self.k.astype(int)]
        Zr = Zr[told]
        self.mean = Zr.mean(axis=0) if Zr.shape[0] else np.zeros(Z.shape[1])
        sd = Zr.std(axis=0) if Zr.shape[0] else np.ones(Z.shape[1])
        self.sd = np.where(sd > 0, sd, 1.0)
        zs = self.scaled(Zr)
        self.off = ~self.on[self.k.astype(int)]
        if kept is None:
            every = [np.arange(Z.shape[1]) for _ in range(causes)]
            asked = every if within is None else within
            kept = self._determined(asked, zs, Zr)
        self.kept = [
            own if self.failures[j] > 0 else own[:0]
            for j, own in enumerate(kept)
        ]
        sizes = [q + own.size for q, own in zip(self.q, self.kept)]
        ends = np.cumsum([0] + sizes)
        #: Each cause's coefficients within the whole vector.
        self.at = [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])]
        self.size = int(ends[-1])
        self.X = [self.rows(j, self.k, zs) for j in range(causes)]

    # -- the columns ------------------------------------------------------

    def scaled(self, rows: npt.NDArray) -> npt.NDArray:
        """Covariate rows in the fit's own coordinates."""
        return (rows - self.mean) / self.sd

    def _index(self, k: npt.NDArray) -> npt.NDArray:
        """The row of the tables by count of each whole count ``k``: 0,
        where no cause is at work, past a free baseline's data."""
        k = np.asarray(k, dtype=float)
        return np.where(k <= self.K, k, 0.0).astype(int)

    def working(self, k: npt.NDArray) -> npt.NDArray:
        """Whether each cause has a hazard at each count (rows)."""
        if self.baseline != "free":
            return np.tile(self.failures > 0, (np.size(k), 1))
        return self.on[self._index(k)]

    def sure_at(self, k: npt.NDArray) -> npt.NDArray:
        """Whether every unit fails on each count."""
        if self.baseline != "free":
            return np.zeros(np.size(k), dtype=bool)
        return self.certain[self._index(k)]

    def rows(
        self,
        j: int,
        k: npt.NDArray,
        zs: npt.NDArray,
        kept: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """The design rows of cause ``j`` at counts ``k`` with the scaled
        covariates ``zs``; 0 where the cause has no hazard."""
        q = self.q[j]
        B = np.zeros((k.size, q))
        if self.baseline == "free":
            col = self.col[self._index(k), j]
            hit = np.flatnonzero(col >= 0)
            B[hit, col[hit]] = 1.0
        elif q:
            B[:, 0] = 1.0
            if q == 2:
                B[:, 1] = np.log(k)
        own = self.kept[j] if kept is None else kept
        out = np.column_stack([B, zs[:, own]])
        out[~self.working(k)[:, j]] = 0.0
        return out

    def _determined(
        self, asked: list[npt.NDArray], zs: npt.NDArray, Zr: npt.NDArray
    ) -> list[npt.NDArray]:
        """The columns of ``asked``, cause by cause, whose coefficients
        the rows determine: those that add to the rank of the differences
        between the linear predictors of the outcomes possible on a row
        (survival's is 0), once the baselines are taken out."""
        from surpyval.univariate.regression._aliasing import (
            aliased_columns,
            constant_columns,
        )

        blocks = [
            self.rows(j, self.k, zs, own) if self.failures[j] > 0 else None
            for j, own in enumerate(asked)
        ]
        sizes = [0 if b is None else b.shape[1] for b in blocks]
        ends = np.cumsum([0] + sizes)
        P = int(ends[-1])
        gram = np.zeros((P, P))
        for w in self._contrasts(blocks, ends):
            gram += w.T @ w
        lead = np.concatenate(
            [
                np.r_[np.ones(q, bool), np.zeros(s - q, bool)]
                for q, s in zip(self.q, sizes)
            ]
            + [np.zeros(0, bool)]
        )
        rest = np.flatnonzero(~lead)
        if rest.size == 0:
            return [own[:0] for own in asked]
        A = gram[np.ix_(rest, lead)]
        left = (
            gram[np.ix_(rest, rest)]
            - A
            @ np.linalg.pinv(gram[np.ix_(lead, lead)], hermitian=True)
            @ A.T
        )
        flat = constant_columns(Zr)
        column = np.concatenate(
            [own if s else own[:0] for own, s in zip(asked, sizes)]
        )
        gone = aliased_columns(
            left,
            self.k.size * self.C,
            flat[column],
            spread=np.diag(gram)[rest],
        )
        stays = np.ones(rest.size, dtype=bool)
        stays[gone] = False
        out, start = [], 0
        for own, s in zip(asked, sizes):
            here = own.size if s else 0
            out.append(own[:here][stays[start : start + here]])
            start += here
        return out

    def _contrasts(self, blocks: list, ends: npt.NDArray) -> Any:
        """The differences of the outcomes' linear predictors on each row,
        a matrix over every coefficient for each cause: from survival's,
        or on a certain count from its reference cause's."""
        P = int(ends[-1])
        ref = self.ref[self.k.astype(int)]
        base = np.zeros((self.k.size, P))
        for j, X in enumerate(blocks):
            if X is not None:
                here = self.sure & (ref == j)
                base[here, ends[j] : ends[j + 1]] = X[here]
        for j, X in enumerate(blocks):
            if X is not None:
                out = np.where(self.off[:, j, None], 0.0, -base)
                out[:, ends[j] : ends[j + 1]] += X
                yield out

    def T(self) -> npt.NDArray:
        """``b = T bs``: the user's coefficients from the fit's own. A
        baseline at covariates of 0 is that at their means less each
        coefficient's share; on a certain count it is a difference from
        the reference cause's, and so are the coefficients'."""
        T = np.eye(self.size)
        for j in range(self.C):
            q, own, a = self.q[j], self.kept[j], self.at[j].start
            coefs = np.arange(a + q, a + q + own.size)
            T[coefs, coefs] = 1.0 / self.sd[own]
            shift = -self.mean[own] / self.sd[own]
            if self.baseline != "free":
                if q:
                    T[a, coefs] = shift
                continue
            T[a : a + q, coefs] = shift
            for r, k in enumerate(self.periods[j]):
                if self.certain[k]:
                    i = int(self.ref[k])
                    other = self.kept[i]
                    start = self.at[i].start + self.q[i]
                    T[a + r, start : start + other.size] += (
                        self.mean[other] / self.sd[other]
                    )
        return T

    # -- the likelihood ---------------------------------------------------

    def _eta(self, bs: npt.NDArray) -> npt.NDArray:
        eta = np.column_stack(
            [X @ bs[at] for X, at in zip(self.X, self.at)]
        ).reshape(self.k.size, self.C)
        eta[self.off] = -np.inf
        return eta

    def log_likelihood(self, bs: npt.NDArray, link: str) -> float:
        """The log-likelihood of the person-period rows, no constant."""
        eta = self._eta(bs)
        u, _ = split(eta)
        with np.errstate(invalid="ignore"):
            shares = np.where(self.Y > 0, self.Y * (eta - u[:, None]), 0.0)
        whole = row_log_likelihood(self.y, self.m, link, u)
        return float(np.sum(shares) + np.sum(whole[~self.sure]))

    def fisher(
        self, bs: npt.NDArray, link: str
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The score and the Fisher (expected) information."""
        u, share = split(self._eta(bs))
        log_p, _, ratio, weight = link_pieces(link, u)
        p = np.where(self.sure, 1.0, np.exp(log_p))
        s = np.where(self.sure, 0.0, ratio * (self.y - self.m * p))
        W = np.where(self.sure, 0.0, self.m * weight)
        mp = self.m * p
        score = np.zeros(self.size)
        info = np.zeros((self.size, self.size))
        for i, (Xi, ai) in enumerate(zip(self.X, self.at)):
            pi = share[:, i]
            # (1 - pi is taken from the others, 0 with one cause)
            rest = np.delete(share, i, axis=1).sum(axis=1)
            score[ai] = Xi.T @ (self.Y[:, i] - self.y * pi + s * pi)
            info[ai, ai] = Xi.T @ (
                (mp * pi * rest + W * pi * pi)[:, None] * Xi
            )
            for j in range(i + 1, self.C):
                cross = (W - mp) * pi * share[:, j]
                block = Xi.T @ (cross[:, None] * self.X[j])
                info[ai, self.at[j]] = block
                info[self.at[j], ai] = block.T
        return score, info

    def separated(self) -> npt.NDArray:
        """The causes whose coefficients run to infinity: those a direction
        moves along which no outcome seen becomes less likely than any other
        possible on its row, and at least one more (Albert and Anderson
        1984's separation, for several outcomes). A linear programme finds
        it; empty where the maximum is finite."""
        from scipy.optimize import linprog

        P = self.size
        if P == 0 or self.k.size == 0:
            return np.zeros(0, int)
        full = []
        for X, at in zip(self.X, self.at):
            whole = np.zeros((self.k.size, P))
            whole[:, at] = X
            full.append(whole)
        # The outcomes of a row: survival (its predictor 0), the causes.
        L = np.stack([np.zeros((self.k.size, P))] + full, axis=1)
        can = np.column_stack([~self.sure, ~self.off])
        seen = np.column_stack([self.m - self.y > 0, self.Y > 0]) & can
        first = np.argmax(seen, axis=1)
        gap = L[np.arange(self.k.size), first][:, None, :] - L
        rest = can.copy()
        rest[np.arange(self.k.size), first] = False
        same, more = gap[rest & seen], gap[rest & ~seen]
        if more.shape[0] == 0:
            return np.zeros(0, int)
        more, same = np.unique(more, axis=0), np.unique(same, axis=0)
        found = linprog(
            -more.sum(axis=0),
            A_ub=-more,
            b_ub=np.zeros(more.shape[0]),
            A_eq=same if same.shape[0] else None,
            b_eq=np.zeros(same.shape[0]) if same.shape[0] else None,
            bounds=[(-1.0, 1.0)] * P,
            method="highs",
        )
        if found.status != 0 or not -found.fun > 1e-6:
            return np.zeros(0, int)
        moved = np.abs(found.x) > 1e-7
        return np.flatnonzero([bool(moved[at].any()) for at in self.at])

    def start(self) -> npt.NDArray:
        """Where the scoring starts: each cause's failures over the
        survivals, on each count (or on all), the covariates at 0."""
        bs = np.zeros(self.size)
        at = self.k.astype(int)
        for j in range(self.C):
            a = self.at[j].start
            if self.baseline != "free":
                if self.q[j]:
                    bs[a] = np.log(
                        (self.Y[:, j].sum() + 0.5)
                        / ((self.m - self.y).sum() + 1.0)
                    )
                continue
            for r, k in enumerate(self.periods[j]):
                here = at == k
                if self.certain[k]:
                    other = self.Y[here, self.ref[k]].sum()
                else:
                    other = (self.m - self.y)[here].sum()
                own = self.Y[here, j].sum()
                bs[a + r] = np.log((own + 0.5) / (other + 0.5))
        return bs

    def maximise(self, link: str) -> tuple[npt.NDArray, str]:
        """The maximising coefficients by Fisher scoring, halving a step
        that does not raise the likelihood, and what was reached:
        ``"verified"``, ``"no finite maximum"`` (the coefficients then as
        far as the search ran) or ``"unverified"``."""
        bs = self.start()
        if self.size == 0:
            return bs, "verified"
        ll = self.log_likelihood(bs, link)
        settled = False
        for _ in range(MAX_ITER):
            score, info = self.fisher(bs, link)
            step = _solve(info, score)
            rise = float(score @ step)
            if not np.isfinite(rise):
                break
            if rise < DECREMENT:
                # (from this close the last step squares the error left)
                bs = bs + step
                settled = True
                break
            t = 1.0
            while t > 1e-12:
                trial = bs + t * step
                at = self.log_likelihood(trial, link)
                if at >= ll - 1e-13 * abs(ll):
                    break
                t *= 0.5
            else:
                break
            bs, ll = trial, at
        if settled:
            _, info = self.fisher(bs, link)
            least = float(np.linalg.eigvalsh(info)[0])
            if least > _DETERMINED * max(self.m.sum(), 1.0):
                return bs, "verified"
        if self.separated().size:
            return bs, "no finite maximum"
        return bs, "verified" if settled else "unverified"


def _solve(info: npt.NDArray, score: npt.NDArray) -> npt.NDArray:
    try:
        return np.linalg.solve(info, score)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(info, score, rcond=None)[0]


class Path:
    """The counts an incidence or a cumulative hazard is summed over: the
    counts ``k``, the scaled covariates ``zs`` on each and how many counts
    each stands for, ``times`` (a constant baseline's hazard is one number
    over a stretch of equal covariates)."""

    def __init__(
        self, k: npt.NDArray, zs: npt.NDArray, times: npt.NDArray | None = None
    ) -> None:
        self.k = k
        self.zs = zs
        self.times = np.ones(k.size) if times is None else times


class Fit:
    """A fit's hazards, incidences and their derivatives at any counts
    and covariates: a design with the coefficients ``bs`` in its own
    coordinates, and what the fit reached."""

    def __init__(
        self, design: Design, link: str, bs: npt.NDArray, maximum: str
    ) -> None:
        self.d = design
        self.link = link
        self.bs = np.asarray(bs, dtype=float)
        absent = bool(np.any(design.failures == 0))
        #: What the refit reached: a cause with no failure in it has no
        #: finite maximum, and its hazard, 0, is at that limit.
        self.at_limit = absent and maximum == "verified"
        self.maximum = "no finite maximum" if absent else maximum

    # -- one count at a time ----------------------------------------------

    def eta(self, k: npt.NDArray, zs: npt.NDArray) -> npt.NDArray:
        """Each cause's linear predictor at whole counts ``k`` with the
        scaled covariates ``zs`` paired with them; ``-inf`` for a cause
        with no hazard there, and on a certain count from its reference
        cause's baseline."""
        d = self.d
        out = np.full((k.size, d.C), -np.inf)
        work = d.working(k)
        for j in range(d.C):
            b = self.bs[d.at[j]]
            q = d.q[j]
            if d.failures[j] == 0:
                continue
            value = row_products(zs[:, d.kept[j]], b[q:])
            if d.baseline == "free":
                col = d.col[d._index(k), j]
                value = value + np.where(col >= 0, np.r_[b[:q], 0.0][col], 0.0)
            else:
                value = value + b[0]
                if q == 2:
                    value = value + b[1] * np.log(k)
            out[work[:, j], j] = value[work[:, j]]
        return out

    def outcomes(self, path: Path) -> tuple[npt.NDArray, ...]:
        """For each step of ``path``: its cumulative hazard, the chance of
        failing on it, and each cause's share of that chance."""
        return self._outcomes(path)[1:]

    def _outcomes(self, path: Path) -> tuple[npt.NDArray, ...]:
        """:meth:`outcomes` after the total linear predictor ``u``."""
        u, share = split(self.eta(path.k, path.zs))
        with np.errstate(invalid="ignore"):
            H = np.where(u == -np.inf, 0.0, path.times)
            H = H * hazard_terms(self.link, u)
        H = np.where(self.d.sure_at(path.k), np.inf, H)
        return u, H, -np.expm1(-H), share

    def curves(self, path: Path) -> tuple[npt.NDArray, npt.NDArray]:
        """The cumulative hazard after each step of ``path``, and each
        cause's cumulative incidence."""
        H, p, share = self.outcomes(path)
        total = np.cumsum(H)
        before = np.exp(-np.r_[0.0, total[:-1]])
        return total, np.cumsum((before * p)[:, None] * share, axis=0)

    def path(self, k: float, zs: npt.NDArray) -> Path:
        """The steps up to the whole count ``k`` with one row ``zs`` of
        scaled covariates."""
        if self.d.baseline == "constant":
            some = int(k >= 1)
            return Path(np.ones(some), zs[None, :][:some], np.full(some, k))
        J = int(min(k, self.d.K) if self.d.baseline == "free" else k)
        J = max(J, 0)
        return Path(np.arange(1.0, J + 1.0), np.broadcast_to(zs, (J, zs.size)))

    def at_counts(
        self, k: npt.NDArray, zs: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The cumulative hazard and the causes' incidences at whole
        counts ``k`` (``inf`` and ``nan`` too) paired with ``zs``."""
        H = np.full(k.size, np.nan)
        F = np.full((k.size, self.d.C), np.nan)
        good = ~np.isnan(k) & np.all(np.isfinite(zs), axis=1)
        if not good.any():
            return H, F
        uz, inv = np.unique(zs[good], axis=0, return_inverse=True)
        inv = inv.ravel()
        where = np.flatnonzero(good)
        for r in range(uz.shape[0]):
            here = where[inv == r]
            if self.d.baseline == "constant":
                kk = np.maximum(k[here], 0.0)
                rows = np.broadcast_to(uz[r], (kk.size, uz.shape[1]))
                own, p, share = self.outcomes(Path(np.ones(kk.size), rows, kk))
                some = kk > 0
                H[here] = np.where(some, own, 0.0)
                F[here] = np.where(some, p, 0.0)[:, None] * share
                continue
            finite = here[np.isfinite(k[here])]
            far = here[k[here] == np.inf]
            if self.d.baseline == "free":
                finite, far = np.r_[finite, far], far[:0]
            H[here[k[here] == -np.inf]] = 0.0
            F[here[k[here] == -np.inf]] = 0.0
            if finite.size:
                kk = np.maximum(k[finite], 0.0)
                path = self.path(float(kk.max()), uz[r])
                total, each = self.curves(path)
                at = np.minimum(kk, path.k.size).astype(int)
                H[finite] = np.r_[0.0, total][at]
                F[finite] = np.vstack([np.zeros(self.d.C), each])[at]
            if far.size:
                H[far], F[far] = self._limit(uz[r])
        return H, F

    def _limit(self, zs: npt.NDArray) -> tuple[float, npt.NDArray]:
        """A log baseline's cumulative hazard and incidences as the count
        grows without end. The hazard sums to infinity where a cause's
        falls no faster than ``1 / k``; the incidences are ``nan`` where
        units are still alive after ``_LAST_COUNT`` counts."""
        d = self.d
        slopes = [self.bs[d.at[j]][1] for j in range(d.C) if d.q[j]]
        if not slopes:
            return 0.0, np.zeros(d.C)
        H = np.inf if max(slopes) >= -1.0 else np.nan
        total, F, start, size = 0.0, np.zeros(d.C), 0, 1024
        while start < _LAST_COUNT and np.isinf(H):
            rows = np.broadcast_to(zs, (size, zs.size))
            path = Path(np.arange(start + 1.0, start + size + 1.0), rows)
            own, each = self.curves(path)
            F = F + np.exp(-total) * each[-1]
            total += float(own[-1])
            if np.exp(-total) < _SPENT:
                return H, F
            start += size
            size *= 2
        return H, np.full(d.C, np.nan)

    def hazards(
        self, k: npt.NDArray, zs: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The hazard of all causes and of each at counts ``k`` paired
        with ``zs``: 0 off the whole counts, ``nan`` where either is
        missing."""
        on = np.isfinite(k) & (k >= 1) & (k == np.floor(k))
        _, p, share = self.outcomes(Path(np.where(on, k, 1.0), zs))
        p = np.where(on, p, 0.0)
        bad = np.isnan(k) | ~np.all(np.isfinite(zs), axis=1)
        p = np.where(bad, np.nan, p)
        # (a missing covariate of a cause that has no hazard there)
        return p, np.where(bad[:, None], np.nan, p[:, None] * share)

    # -- one number and its derivatives -----------------------------------

    def _slopes(
        self, path: Path, u: npt.NDArray, H: npt.NDArray, top: float
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """Whether each step's cumulative hazard ``H`` moves with ``u``,
        and its two derivatives. A step that no unit survives (or has no
        hazard) is at its limit."""
        moves = np.isfinite(u) & (H < top)
        v = np.where(moves, u, 0.0)
        h1 = np.where(moves, path.times * hazard_slope(self.link, v), 0.0)
        h2 = np.where(moves, path.times * hazard_curvature(self.link, v), 0.0)
        return moves, h1, h2

    def chances(self, path: Path) -> tuple[npt.NDArray, ...]:
        """For each step of ``path``: the chance of surviving it, that of
        failing on it with its first two derivatives in the total linear
        predictor ``u``, and each cause's share. (With ``p`` the chance of
        failing and ``q`` the shares, cause ``b``'s, ``p q_b``, has the
        derivative ``q_j (q_b (p' - p) + p [b = j])`` in the linear
        predictor of cause ``j``.)"""
        u, H, p, q = self._outcomes(path)
        moves, h1, h2 = self._slopes(path, u, H, _GONE)
        stay = np.exp(-np.where(moves, H, 0.0))
        return np.exp(-H), p, h1 * stay, stay * (h2 - h1 * h1), q

    def blocks(self, path: Path) -> npt.NDArray:
        """The design rows of each cause at each step of ``path``, over
        every coefficient: ``(steps, causes, coefficients)``."""
        d = self.d
        D = np.zeros((path.k.size, d.C, d.size))
        for j in range(d.C):
            D[:, j, d.at[j]] = d.rows(j, path.k, path.zs)
        return D

    def functional(
        self,
        path: Path,
        cause: int | None,
        bs: npt.NDArray | None = None,
        D: npt.NDArray | None = None,
        hessian: bool = True,
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """The cumulative incidence of ``cause`` over ``path``, or for
        ``None`` the cumulative hazard of all, with its gradient and
        Hessian in the coefficients ``bs`` (the fit's own by default)."""
        fit = self
        if bs is not None:
            fit = Fit(self.d, self.link, bs, "verified")
        P = self.d.size
        if path.k.size == 0:
            return 0.0, np.zeros(P), np.zeros((P, P))
        D = self.blocks(path) if D is None else D
        u, H, p, q = fit._outcomes(path)
        moves, h1, h2 = self._slopes(
            path, u, H, _GONE if cause is not None else np.inf
        )
        qD = np.einsum("jl,jlp->jp", q, D)
        dH = h1[:, None] * qD
        flat = D.reshape(-1, P)

        def quadratic(on_qD: npt.NDArray, on_D: npt.NDArray) -> npt.NDArray:
            # sum_j on_qD_j qD_j qD_j' + on_D_j sum_l q_l D_jl D_jl'
            w = (on_D[:, None] * q).ravel()
            return qD.T @ (on_qD[:, None] * qD) + flat.T @ (w[:, None] * flat)

        none = np.zeros((P, P))
        if cause is None:
            hess = quadratic(h2 - h1, h1) if hessian else none
            return float(np.sum(H)), dH.sum(axis=0), hess
        S = np.exp(-np.r_[0.0, np.cumsum(H)[:-1]])
        own = q[:, cause]
        p1 = h1 * np.exp(-np.where(moves, H, 0.0))
        p2 = np.exp(-np.where(moves, H, 0.0)) * (h2 - h1 * h1)
        Dc = D[:, cause]
        prob = p * own
        dP = own[:, None] * ((p1 - p)[:, None] * qD + p[:, None] * Dc)
        before = np.vstack([np.zeros(P), np.cumsum(dH, axis=0)[:-1]])
        each = S * prob
        value = float(np.sum(each))
        grad = S @ dP - each @ before
        if not hessian:
            return value, grad, none
        w = S * own
        cross = Dc.T @ ((w * (p1 - p))[:, None] * qD)
        cross = cross - dP.T @ (S[:, None] * before)
        hess = cross + cross.T
        hess = hess + Dc.T @ ((w * p)[:, None] * Dc)
        hess = hess + before.T @ (each[:, None] * before)
        # (what is still to fail from the cause after each step)
        after = value - np.cumsum(each)
        hess = hess + quadratic(
            w * (p2 - 3.0 * p1 + 2.0 * p) - after * (h2 - h1),
            w * (p1 - p) - after * h1,
        )
        return value, grad, hess
