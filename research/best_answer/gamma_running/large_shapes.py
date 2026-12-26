"""Shapes k >= 2: condition (ii) of Lemma 8 at z >= -4.2 or -3, by enclosures.

    python large_shapes.py            (about seven minutes on four cores)

z = sqrt(k) log(q / k), e = 1 / sqrt(k), s = (1 + e sigma) / k, and
E = sigma^2 + s(k) + a (P - l) + b Q is e(x) k^2. The three kinds of direction:

  sigma <= -1        a = b = 0
  -1 to 0.6          a and b from PIECES
  sigma >= 0.6       a and b from middle.root_ab
"""

import sys
from multiprocessing import Pool

import numpy as np
from ball import I, as_i
from middle import Shapes, root_ab
from tables import PQt

E_MAX = 0.70711  # above 1 / sqrt(2)
EDGES = np.r_[np.linspace(0, 0.5, 501)[:-1], np.linspace(0.5, E_MAX, 801)]
CELLS = len(EDGES) - 1
SIGMA_TOP = 300.0
# from, to, a, b
PIECES = [
    (-1.00, -0.60, 0.1171, 0.0563),
    (-0.60, -0.30, 0.1699, 0.1043),
    (-0.30, -0.10, 0.2174, 0.1628),
    (-0.10, 0.05, 0.2553, 0.2280),
    (0.05, 0.15, 0.2754, 0.2763),
    (0.15, 0.25, 0.2942, 0.3318),
    (0.25, 0.33, 0.3088, 0.3841),
    (0.33, 0.40, 0.3226, 0.4339),
    (0.40, 0.46, 0.3365, 0.4815),
    (0.46, 0.52, 0.3503, 0.5336),
    (0.52, 0.56, 0.3721, 0.5853),
    (0.56, 0.60, 0.3849, 0.6320),
]


def far_right(e, l, s, sg, a, b, z):
    """From z on: E at z, a bound of Var p, and r = t / Q (README.md)."""
    P, Q, _ = PQt(e, z)
    r = as_i(e) + 1.0 / Q
    v = 2.0 - (1.0 - 2.0 * r / Q).sq()
    E = as_i(sg).sq() + s - a * l + a * P + b * Q
    return E, v, r


def least_of(*x):
    """The least; nan, which passes no test, if one is nan."""
    return float(np.min(x))


def sweep(shapes, make, lo, hi, step, depth=12):
    """Cover sigma in [lo, hi] by boxes, halved where the bound is not > 0."""
    n = len(shapes.e.lo)
    stack = []
    edges = make["edges"](lo, hi, step)
    for u, v in zip(edges[:-1], edges[1:]):
        stack.append((u, v, np.arange(n), 0))
    least, boxes = np.inf, 0
    while stack:
        u, v, who, d = stack.pop()
        e, l, s = shapes.e[who], shapes.l[who], shapes.s[who]
        one = np.ones(len(who))
        sg = I(u * one, v * one)
        a, b = make["ab"](e, sg)
        low, high = shapes.worst(sg, a, b, who)
        E, var, r = far_right(e, l, s, min(abs(u), abs(v)), a, b, shapes.right)
        g = 1.0 + sg * r if u >= 0 else as_i(one)
        if u < 0 < v:
            g, E = 1.0 + v * r, s - a * l + a * PQt(e, shapes.right)[0]
        if u < 0:
            if not -u * r.hi.max() <= 1:
                raise ValueError("the slope in p is not between 0 and 1")
        far = (E - var * g.sq()).lo
        m = np.minimum(np.minimum(low.min(1), high.min(1)), far)
        boxes += len(who)
        good = m > 0  # False for nan
        if good.any():
            least = min(least, m[good].min())
        bad = who[~good]
        if len(bad):
            if d == depth:
                # not SystemExit: that would kill a worker of the pool
                raise ValueError(
                    f"NOT SHOWN: sigma {u} to {v}, e {e[~good].lo[0]}"
                )
            w = np.sqrt(u * v) if u > 0 else (u + v) / 2
            stack += [(u, w, bad, d + 1), (w, v, bad, d + 1)]
    return least, boxes


def negative(shapes):
    """sigma <= -1, a = b = 0: T is a quadratic in |sigma|, from 1 on."""
    out = np.inf
    for low, d in ((True, shapes.low), (False, shapes.high)):
        e, l, s = (x[:, None] for x in (shapes.e, shapes.l, shapes.s))
        lin = 2.0 * (d["P"] + 1.0 - l)
        loss = as_i(shapes.h * d["grow"] * (1 + 1e-12))
        if low:
            S, f = d["S"], d["f"]
            c2 = S * (-d["Q"] - e) + f
            c1 = S * lin + 2.0 * f * d["c1"]
            c0 = S * d["c2"] + f * d["c1"].sq()
        else:
            M = d["M"]
            loss = loss * M
            c2 = 1.0 - M * (d["Q"] + e)
            c1 = M * lin - 2.0 * d["c1"]
            c0 = d["c1"].sq() - M * d["c2"]
        c2, c0 = c2 - loss, c0 - loss * s
        out = least_of(
            out, c2.lo.min(), (c1 + 2.0 * c2).lo.min(), (c0 + c1 + c2).lo.min()
        )
    # further right: the slope of omega in p is at most max(1, |sigma| r) in size
    _, v, r = far_right(
        shapes.e, shapes.l, shapes.s, 1.0, 0.0, 0.0, shapes.right
    )
    far = least_of((1.0 + shapes.s - v).lo.min(), (1.0 - v * r.sq()).lo.min())
    return least_of(out, far)


def top(shapes):
    """sigma >= SIGMA_TOP: T / sigma^2 with 0 <= a <= 1 and b >= 0."""
    v = I(0.0, 1 / SIGMA_TOP * (1 + 1e-12))
    a = I(0.0, 1.0)
    out = np.inf
    for low, d in ((True, shapes.low), (False, shapes.high)):
        e, l, s = (x[:, None] for x in (shapes.e, shapes.l, shapes.s))
        tw = 2.0 * (d["P"] + 1.0 - l)
        # E / sigma^2 <= 1 + v^2 (s + a P) + (b / sigma^2) Q
        big = 1.0 + v.sq() * (s + a * d["Pc"])
        # b is left out: it adds S b (or M b) to T, more than h Q b
        if low:
            A = -d["Q"] - e + v.sq() * (d["c2"] - a * d["c1"])
            T = (
                d["S"] * A
                + d["f"]
                - v * (d["S"] * tw + 2.0 * d["f"] * d["c1"])
            )
            loss = shapes.h * d["grow"] * big.hi
        else:
            A = v.sq() * (a * d["c1"] - d["c2"]) - (d["Q"] + e)
            T = d["M"] * A + 1.0 + v * (2.0 * d["c1"] - d["M"] * tw)
            loss = shapes.h * d["grow"] * big.hi * d["M"].hi
        out = least_of(out, (I(T.lo) - loss * (1 + 1e-9)).lo.min())
    P, Q, _ = PQt(shapes.e, shapes.right)
    r = shapes.e + 1.0 / Q
    var = 2.0 - (1.0 - 2.0 * r / Q).sq()
    far = 1.0 - v.sq() - var * (v + r).sq()
    return least_of(out, far.lo.min())


def chunk(j):
    ed = EDGES[j[0] : j[1] + 1]
    e = I(ed[:-1], ed[1:])
    z, h = (
        (3.0, 0.02)
        if j[0] < 250
        else (2.76, 0.02) if j[0] < 400 else (2.62, 0.01)
    )
    sh = Shapes(e, -4.2, z, h)
    res = {"sigma <= -1": negative(sh)}
    for u, v, a, b in PIECES:
        # (i): the least value of E, s and l at their worst
        room = (
            as_i(min(abs(u), abs(v)) if u * v > 0 else 0.0).sq()
            + sh.s
            - a * sh.l
            - as_i(b).sq() / (2 * a)
        ).lo.min()
        make = dict(
            edges=lambda p, q, h: np.linspace(
                p, q, int(np.ceil((q - p) / h)) + 1
            ),
            ab=lambda e, sg, a=a, b=b: (I(a + 0 * e.lo), I(b + 0 * e.lo)),
        )
        m, n = sweep(sh, make, u, v, 0.02)
        res[f"sigma {u} to {v}"] = least_of(m, room)
    sh.from_z(-3.0)
    make = dict(
        edges=lambda p, q, h: np.r_[
            np.geomspace(p, 3, 170)[:-1],
            np.geomspace(3, 10, 80)[:-1],
            np.geomspace(10, q, 110),
        ],
        ab=root_ab,
    )
    m, n = sweep(sh, make, 0.6, SIGMA_TOP, 0.01)
    res["sigma >= 0.6"] = m
    res["boxes"] = -n
    res[f"sigma >= {SIGMA_TOP}"] = top(sh)
    return res


if __name__ == "__main__":
    step = 50
    jobs = [(i, i + step) for i in range(0, CELLS, step)]
    if len(sys.argv) > 1:
        jobs = jobs[:: int(sys.argv[1])]
    with Pool(4) as pool:
        res = list(pool.imap(chunk, jobs))
    ok = True
    for k in res[0]:
        m = [r[k] for r in res]
        print(
            k,
            "least" if k != "boxes" else "",
            least_of(*m) if k != "boxes" else -sum(m),
        )
        ok = ok and (k == "boxes" or least_of(*m) > 0)
    if not ok:
        print("NOT SHOWN")
    elif len(sys.argv) > 1:
        print("these stretches of e: shown; the others: not looked at")
    else:
        print("shown")
