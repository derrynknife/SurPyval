"""Condition (ii) of Lemma 8 at middling q, on boxes of (e, sigma, z).

T / f >= 0 is what is shown, with T = S^2 (E[E | > q] - Var(omega | > q)):
T / f = S A + f (sigma - L1)^2 from the low tables, or, divided by f^2,
        H0 A + (sigma + H1)^2 from the high ones,
A = the integral of (omega - l)^2 - E below q over f(q).
From a point of the grid to the next one (T / S)' >= -E f, as (T / S)' = f [(omega -
mean of omega above q)^2 - E].
"""

import numpy as np
from ball import I, P1, P2, Q1, as_i, ell, ess, falling, phi1
from tables import PQt, mass, table

THETA = 0.2


class Shapes:
    def __init__(self, e, zlow, zhigh, h=0.02, zmid=0.0):
        self.e, self.h, self.right = e, h, zhigh
        self.l, self.s = ell(e), ess(e)
        z, L = table(e, -11.0, zmid, h)
        k = int(round((zlow + 11.0) / h))
        self.low = self._make(z[k:], [x[:, k:] for x in L], True)
        z, H = table(e, 7.0, zmid, h)
        k = int(round((7.0 - zhigh) / h))
        self.high = self._make(z[k:], [x[:, k:] for x in H], False)

    def from_z(self, z):
        """Forget the grid points before z."""
        k = int(np.argmin(np.abs(self.low["z"] - z)))
        self.low = {
            n: (v[k:] if n == "z" else v[:, k:]) for n, v in self.low.items()
        }

    def _make(self, z, L, low):
        e = self.e[:, None]
        l, s = self.l[:, None], self.s[:, None]
        P, Q, t = PQt(e, z[None, :])
        c1 = L[1] - l * L[0]
        c2 = L[2] - 2.0 * l * L[1] + (l.sq() - s) * L[0]
        f = (-P).exp() / mass(self.e)[:, None]
        # over the step to the right: the largest f, P, Q there
        w = as_i(z[None, :]) + I(0.0, self.h * (1 + 1e-9))
        Pc, Qc, _ = PQt(e, w)
        grow = (P - Pc).exp().hi
        if low:
            S = 1.0 - f * L[0]
            return dict(
                z=z, P=P, Q=Q, c1=c1, c2=c2, f=f, S=S, Pc=Pc, Qc=Qc, grow=grow
            )
        return dict(
            z=z, P=P, Q=Q, c1=c1, c2=c2, M=L[0], Pc=Pc, Qc=Qc, grow=grow
        )

    def worst(self, sg, a, b, pick=None):
        """The least lower bound of T / f (low) and T / f^2 (high), by e box.

        sg, a, b: I with one value for each e box.
        """
        out = []
        for low, d in ((True, self.low), (False, self.high)):
            if pick is not None:
                d = {k: (v if k == "z" else v[pick]) for k, v in d.items()}
            j = slice(None) if pick is None else pick
            e, l, s = (
                self.e[j][:, None],
                self.l[j][:, None],
                self.s[j][:, None],
            )
            S, A_, B_ = sg[:, None], a[:, None], b[:, None]
            tw = 2.0 * S * (d["P"] + 1.0 - l)
            if low:
                A = S.sq() * (-d["Q"] - e) - tw + d["c2"] - A_ * d["c1"] + B_
                T = d["S"] * A + d["f"] * (S - d["c1"]).sq()
            else:
                A = -d["c2"] + A_ * d["c1"] + B_ - tw - S.sq() * (d["Q"] + e)
                T = d["M"] * A + (S + d["c1"]).sq()
            E = S.sq() + s - A_ * l + A_ * d["Pc"] + B_ * d["Qc"]
            loss = self.h * np.maximum(E.hi, 0) * d["grow"]
            if not low:
                loss = loss * d["M"].hi
            out.append((I(T.lo) - loss * (1 + 1e-9)).lo)
        return out


def invert(lam):
    """x0 with x0 Q1(x0) = lam, at points, as I (checked)."""
    lam = np.maximum(np.asarray(lam, float), 0.0)  # it is e sigma >= 0
    x = 2 * lam + 1e-300
    for _ in range(9):
        g = x * Q1(I(x)).lo - lam
        dg = np.where(x < 1e-6, 0.5, 1.0)
        big = x > 1e-6
        em = -np.expm1(-x)
        with np.errstate(all="ignore"):
            dg = np.where(big, (em - x * np.exp(-x)) / em**2, dg)
        x = np.maximum(x - g / dg, 0)
    lo, hi = x * (1 - 1e-9), x * (1 + 1e-9) + 1e-12
    good = ((I(lo) * Q1(I(lo))).hi <= lam) & ((I(hi) * Q1(I(hi))).lo >= lam)
    good |= lam == 0
    return I(np.where(good, lo, np.nan), np.where(good, hi, np.nan))


def root_ab(e, sg):
    """a, b of the certificate that is lowest at x0, for boxes of e, sigma."""
    lam = e * sg
    x0 = I(invert(lam.lo).lo, invert(lam.hi).hi)
    q = Q1(x0)
    e1 = P1(x0)
    c = P2(x0)
    # q1 / e1 falls: check by the ends
    f = lambda p: Q1(I(p)) / phi1(p)
    m = 1.0 - falling(f, x0)
    l, s = ell(e), ess(e)
    v = 1.0 / sg.sq()
    a = (1.0 + (s - THETA * m.sq()) * v) / (l * v + c / q.sq())
    b = a * sg * e1 / q
    return a, b
