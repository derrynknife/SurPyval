"""Five likelihoods, each from the data to the proof (see cases.md).

Each function returns a dictionary: ``status``, ``gap``, ``exists``,
``only_one``, the fit in the model's own parameters, ``boxes``.
"""

import numpy as np

from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en
from surpyval.utils.enclosures import Iv

WITHIN = bp.PROVEN_WITHIN


def _c(x):
    return en.constant(np.asarray(x, dtype=float))


def _top(terms, lo, hi):
    """The ceiling of one-parameter terms over one box, by their range."""
    return float(bp.evaluate(terms, [[lo]], [[hi]]).value.hi[0])


def _value(terms, at):
    return bp.evaluate(terms, np.array([at]), np.array([at])).value


#: ``b = 0`` and ``1 / q = 0``. (The frailty's charts end at ``1 / theta = 0``
#: and at ``v = 0``, where the terms are minus infinity: no highest point.)
_AT_LIMITS = ("counts_or_times", "loose", "end")


def _joined(at, low, high, top, pieces, outside, level):
    """The searches of several charts, taken together: ``pieces`` are
    ``(terms, lo, hi, whether the peak's box is in this chart)``. In a chart
    of ``_AT_LIMITS`` an end is a limit and no value of the model, so that its
    highest point only counts as one of the model where it is the peak."""
    ceiling, limits, boxes = outside, -np.inf, 0
    status, point, left = "proven", None, None
    if not outside <= level:
        return dict(status="unfinished", why="outside", boxes=0)
    for k, (terms, lo, hi, own) in enumerate(pieces):
        found = bp.nowhere_above(
            terms,
            lo,
            hi,
            level,
            top if own else None,
            higher=high + WITHIN,
            aim=np.nextafter(low, -np.inf) if top is not None else None,
        )
        boxes += found.boxes
        ceiling = max(ceiling, found.ceiling)
        if terms.__name__ in _AT_LIMITS:
            limits = max(limits, found.ceiling)
            if own and (top is None or top.within is None):
                limits = np.inf
        if found.status != "proven":
            status, point, left = found.status, (k, found.point), found.left
            break
    out = dict(status=status, boxes=boxes, point=point, left=left)
    if status == "proven":
        out["gap"] = max(ceiling - low, top.gap if top else 0.0, 0.0)
        out["exists"] = outside <= low and limits <= low
        out["only_one"] = bool(
            top is not None and top.within is not None and ceiling < low
        )
    return out


def _again(case, start):
    """The proof from ``start``, and from each better point it finds."""
    boxes = 0
    for tries in range(1, 9):
        out = case(start)
        boxes += out["boxes"]
        if out["status"] != "higher":
            break
        start = out["start"]
    out["boxes"], out["tries"] = boxes, tries
    return out


# -- 1. Goel-Okumoto ----------------------------------------------------------


def goel_okumoto(events, start, end, counts=(), start_b=None):
    """Events at known times, the stretches watched, and counts
    ``(l, r, n)`` of events between two times."""
    events = np.asarray(events, dtype=float)
    counts = np.asarray(counts, dtype=float).reshape(-1, 3)
    start, end = np.asarray(start, float), np.asarray(end, float)
    N = events.size + counts[:, 2].sum()
    x = _c(events)
    s, wide = _c(start), _c(end) - _c(start)
    cl, cw, cn = _c(counts[:, 0]), _c(counts[:, 1]) - _c(counts[:, 0]), None
    cn = _c(counts[:, 2])
    lcw = en.log(cw)
    total = x.sum() + (cl * cn).sum()

    def counts_or_times(p):
        b = p[0]
        watched = (en.exp(-b * s) * wide * en.exp_ratio(b * wide)).sum()
        out = [-(b * total), -N * en.log(watched)]
        if counts.size:
            out.append((en.log(en.exp_ratio(b * cw)) + lcw) * cn)
        return out

    guess = 1.0 / end.max() if start_b is None else start_b
    at = bp.climb(counts_or_times, [guess], lower=[0.0])
    here = _value(counts_or_times, at)
    low, high = float(here.lo[0]), float(here.hi[0])

    # b >= B: each count's part, log((1 - e^-bw) / b), is at most -log b;
    # and what was watched is at least that of one stretch from its start,
    # e^(-b s) (1 - e^(-B w)) / b, for the stretch that starts first
    first = int(np.argmin(start))
    B = max(4.0 * float(at[0]), 1.0 / end.max())
    outside = np.inf
    for _ in range(60):
        kept = en.log(-en.expm1(-B * wide[first : first + 1]))
        slope = total - N * s[first : first + 1]
        # events log b - b slope, falling from b = events / slope on
        if float(slope.lo[0]) * B > N:
            bound = N * en.log(_c([B])) - B * slope - N * kept
            bound = bound - counts[:, 2].sum() * en.log(_c([B]))
            outside = float(bound.hi[0])
            if outside <= low:
                break
        B *= 1.5
    top = bp.peak(counts_or_times, at, lower=[0.0], wide=True)
    out = _joined(
        at,
        low,
        high,
        top,
        [(counts_or_times, [0.0], [B], True)],
        outside,
        low + 0.999 * WITHIN,
    )
    b = float(at[0])
    seen = np.sum(np.exp(-b * start) - np.exp(-b * end))
    out["params"] = (N / seen if b > 0 else np.inf, b)
    out["region"] = (0.0, B)
    if b == 0:
        # The highest is a constant rate, which the model only tends to
        out["exists"] = out["only_one"] = False
    return out


# -- 2. Kijima I with a Weibull life ------------------------------------------


def kijima_one(x, item, c, start=(0.3, 1.5)):
    """``start``: q and beta."""
    q, b = start[0], np.log(start[1])
    first = (0, (q, b)) if q <= 1 else (1, (np.log(q), b))
    return _again(lambda at: _kijima_one(x, item, c, at), first)


def _kijima_one(x, item, c, start):
    """Times ``x`` since each item's start, rising within an item; ``c`` 1
    for the end of its watch."""
    x, item, c = (np.asarray(a) for a in (x, item, c))
    x = x.astype(float)
    first = np.r_[True, item[1:] != item[:-1]]
    before = np.where(first, 0.0, np.r_[0.0, x[:-1]])
    # In units of a typical age, so that logs are small. (Gaps are ranges:
    # they round.)
    unit = float(np.exp(np.mean(np.log(x))))
    s = _c(before) / unit
    gap = (_c(x) - _c(before)) / unit
    failed = np.flatnonzero(c == 0)
    N = failed.size
    later = np.flatnonzero(~first)
    F, L = np.flatnonzero(first), later
    fF = np.flatnonzero(first & (c == 0))
    fL = np.flatnonzero(~first & (c == 0))
    n1 = fF.size
    lgF, lgfF = en.log(gap[F]), en.log(gap[fF]).sum()
    sL, gL, lsL, lgL = s[L], gap[L], en.log(s[L]), en.log(gap[L])
    ratio, aged = gL / sL, sL / gL
    sfL, gfL = s[fL], gap[fL]
    constant = N * en.log(_c(float(N))) - float(N)

    own_scales = Iv(0.0)
    for many in (n1, N - n1):
        if many:
            own_scales = own_scales + many * en.iv_log(Iv(float(many)))

    def near(p):
        """p = (q, log beta), q from 0."""
        q, b = p
        beta = en.exp(b)
        age = q * s + gap
        u = en.log(age)
        # A later gap's start is this share of the age at its end; the share
        # is 0 at q = 0 (and so exactly here), and the second form has q once
        t = q * aged
        over = (1.0 + t).inverse()
        old = en.intersect(t * over, 1.0 - over)
        each = beta * u[..., L] + en.log1p(-en.power(old, beta))
        S = en.logaddexp(en.log_sum_exp(each), en.log_sum_exp(beta * lgF))
        return [
            N * b + constant,
            (beta - 1.0) * u[..., failed],
            -N * S,
        ]

    def far(p):
        """p = (log q, log beta), q from 1, in w = 1 / q."""
        t, b = p
        w, beta = en.exp(-t), en.exp(b)
        r = w * ratio
        y = beta * en.log1p(r)
        grown = (beta - 1.0) * lsL + lgL + b
        grown = grown + en.log(en.exp_ratio(-y)) + en.log(en.log1p_ratio(r))
        fresh = beta * lgF - (beta - 1.0) * t
        S = en.logaddexp(en.log_sum_exp(grown), en.log_sum_exp(fresh))
        return [
            N * b + constant,
            (beta - 1.0) * (lgfF - n1 * t),
            (beta - 1.0) * en.log(w * gfL + sfL),
            -N * S,
        ]

    def loose(p):
        """A ceiling for any w = p[0] from 0 on: the first gaps with a
        scale of their own, at its best"""
        w, b = p
        beta = en.exp(b)
        r = w * ratio
        y = beta * en.log1p(r)
        grown = (beta - 1.0) * lsL + lgL + b
        grown = grown + en.log(en.exp_ratio(-y)) + en.log(en.log1p_ratio(r))
        return [
            N * b + (own_scales - float(N)),
            (beta - 1.0) * lgfF,
            (beta - 1.0) * en.log(w * gfL + sfL),
            -(N - n1) * en.log_sum_exp(grown),
            -n1 * en.log_sum_exp(beta * lgF),
        ]

    def end(p):
        """A ceiling for w = p[0] from 0 to exp(-T): the power of w is a
        number of its own, anywhere in its range."""
        w, beta = p[0], en.exp(p[1])
        r = w * ratio
        y = beta * en.log1p(r)
        grown = en.exp((beta - 1.0) * lsL) * gL
        C = (grown * en.exp_ratio(-y) * en.log1p_ratio(r) * beta).sum().v
        D = en.exp(beta * lgF).sum().v
        Y = (beta.v - 1.0) * en.iv_log(w.v)
        rest = [
            N * p[1] + constant,
            (beta - 1.0) * lgfF,
            (beta - 1.0) * en.log(w * gfL + sfL),
        ]
        return [*rest, en.Jet(_free(Y, C, D), order=0)]

    def _free(Y, C, D):
        """At least n1 Y - N log(C + e^Y D) for every Y in its range: it is
        concave in Y."""
        C, D = Iv(C.lo), Iv(D.lo)

        def h(y):
            return n1 * y - N * en.iv_log(C + en.iv_exp(y) * D)

        def slope(y):
            # n1 - N e^Y D / (C + e^Y D)
            return n1 - N * (1.0 + C / D * en.iv_exp(-y)).inverse()

        if n1 == N:
            free = -N * en.iv_log(D)
        elif n1 == 0:
            free = -N * en.iv_log(C)
        else:
            m = float(N - n1)
            free = n1 * en.iv_log(C * float(n1) / (D * m)) - N * en.iv_log(
                C * float(N) / m
            )
        a, b = Iv(Y.lo), Iv(Y.hi)
        with np.errstate(all="ignore"):
            high = free.hi
            up = np.isfinite(Y.hi) & (slope(b).lo > 0)
            down = np.isfinite(Y.lo) & (slope(a).hi < 0)
            high = np.where(up, np.minimum(high, h(b).hi), high)
            high = np.where(down, np.minimum(high, h(a).hi), high)
        return Iv(np.full_like(high, -np.inf), high)

    chart, at = start[0], np.array(start[1], dtype=float)
    terms, bounds = near, {"lower": [0.0, -np.inf]}
    if chart == 0:
        at = bp.climb(near, at, **bounds)
        if at[0] > 1:
            chart, at = 1, np.array([np.log(at[0]), at[1]])
    if chart == 1:
        terms, bounds = far, {}
        at = bp.climb(far, at)
        if at[0] < 0:
            chart, at = 0, np.array([np.exp(at[0]), at[1]])
            terms, bounds = near, {"lower": [0.0, -np.inf]}
        elif at[0] > 700:
            return dict(status="unfinished", why="q past 1e304", boxes=0)
    here = _value(terms, at)
    low, high = float(here.lo[0]), float(here.hi[0])
    level = low + 0.999 * WITHIN

    # As q grows without end and beta tends to 1 the likelihood tends to that
    # of a constant rate for the first gaps and another for the later ones
    n2 = N - n1
    limit = Iv(-float(N))
    for many, rows in ((n1, F), (n2, L)):
        if many:
            limit = limit + many * en.iv_log(float(many) / gap[rows].sum())
    beaten = bool(n1 and n2 and float(limit.lo) > high)

    # beta <= beta0, any q: u >= gap, and S is at least the first gaps' part
    lx = en.log(gap[failed]).sum()

    def small(p):
        beta = p[0]
        return [
            N * en.log(beta) + constant,
            (beta - 1.0) * lx,
            -N * en.log(en.exp(beta * lgF).sum()),
        ]

    b0 = min(1.0, float(np.exp(at[1])))
    while _top(small, 0.0, b0) > low:
        b0 *= 0.8
        if b0 < 1e-6:
            return dict(status="unfinished", why="beta to 0", boxes=0)

    b1 = 1.5 * max(1.0, float(np.exp(at[1])))
    outside = np.inf
    for _ in range(24):
        outside = _steep(s, gap, failed, b1, low, float(constant.hi))
        if outside <= low:
            break
        b1 *= 1.3
    if outside > low:
        return dict(status="unfinished", why="beta to infinity", boxes=0)
    outside = max(outside, _top(small, 0.0, b0))
    down = np.nextafter
    ends = [down(np.log(b0), -np.inf) - 1e-12, np.log(b1) + 1e-12]
    # Next to beta = 1 the first gaps' scale can be anything at a large q.
    # How far from 1 that is let pass sets how large.
    aim = float(np.nextafter(low, -np.inf))
    away, few = 0.2, 0
    while True:
        strip = [np.log1p(-away), np.log1p(away)]
        if beaten or away < 1e-3:
            beaten = True
            break
        tried = bp.nowhere_above(
            loose, [0.0, strip[0]], [1e-3, strip[1]], aim, boxes=2000
        )
        few += tried.boxes
        if tried.status == "proven":
            break
        away *= 0.5
    T = max(7.0, 2.0 / away)
    if chart == 1:
        T = max(T, at[0] + 3.0)
    w0 = float(np.exp(-T)) * (1.0 + 1e-12)
    pieces = [
        (near, [0.0, ends[0]], [1.0, ends[1]], chart == 0),
        (far, [0.0, ends[0]], [T, ends[1]], chart == 1),
        (loose, [0.0, strip[0]], [w0, strip[1]], False),
    ]
    top = bp.peak(terms, at, wide=True, **bounds)
    if top is not None and chart == 0 and top.hi[0] > 1:
        # (each chart leaves out its own part only)
        top = top._replace(hi=np.array([1.0, top.hi[1]]))
    if top is not None and chart == 1 and top.lo[0] < 0:
        top = top._replace(lo=np.array([0.0, top.lo[1]]))
    if ends[0] < strip[0]:
        pieces.append((end, [0.0, ends[0]], [w0, strip[0]], False))
    if ends[1] > strip[1]:
        pieces.append((end, [0.0, strip[1]], [w0, ends[1]], False))
    if beaten:
        # Nothing can be proven of this point; is there a better one?
        pieces = pieces[:2]
    out = _joined(at, low, high, top, pieces, outside, level)
    if beaten and out["status"] == "proven":
        out = dict(
            status="unfinished", why="a limit is higher", boxes=out["boxes"]
        )
    if out["status"] == "higher":
        out["start"] = out["point"]
    q = float(at[0]) if chart == 0 else float(np.exp(at[0]))
    beta = float(np.exp(at[1]))
    each = beta * np.log1p(gap.mid[L] / (max(q, 1e-300) * s.mid[L]))
    v = q * s.mid[L]
    S = np.sum(gap.mid[F] ** beta) + np.sum(
        np.where(
            each > 30,
            (v + gap.mid[L]) ** beta,
            v**beta * np.expm1(np.minimum(each, 30.0)),
        )
    )
    out["params"] = (q, unit * (S / N) ** (1 / beta), beta)
    out["region"] = (b0, b1)
    return out


def _steep(s, gap, failed, B, enough, constant, cells=64, depth=12):
    """A ceiling for beta >= B and any q, from cells in q and in 1 / q."""
    N = failed.size
    edges = np.linspace(0.0, 1.0, cells + 1)
    worst = -np.inf
    for flip in (False, True):
        lo, hi = edges[:-1], edges[1:]
        for _ in range(depth):
            w = Iv(lo[:, None], hi[:, None])
            u = w * gap + s if flip else w * s + gap
            row = np.argmax(u.mid, axis=1)
            k = np.arange(lo.size)
            big = Iv(u.lo[k, row], u.hi[k, row])
            own = Iv(gap.lo[row], gap.hi[row])
            logs = en.iv_log(u[:, failed]).sum()
            lb = en.iv_log(big)
            fall = N * lb - logs
            bound = (
                constant
                + N * en.iv_log(Iv(B))
                + N * (lb - en.iv_log(own))
                - B * fall
                - logs
            )
            # (B - 1) times the logs, which only have a top where one is
            # minus infinity (a first gap, at w = 0)
            other = (
                constant
                + N * en.iv_log(Iv(B))
                + N * (lb - en.iv_log(own))
                - (B * N) * lb
                + (B - 1.0) * logs
            )
            top = np.minimum(bound.hi, other.hi)
            falls = fall.lo * B > N
            ok = falls & (top <= enough)
            if np.any(ok):
                worst = max(worst, float(np.max(top[ok])))
            lo, hi = lo[~ok], hi[~ok]
            if not lo.size:
                break
            if lo.size > 4000:
                return np.inf
            mid = 0.5 * (lo + hi)
            lo, hi = np.r_[lo, mid], np.r_[mid, hi]
        else:
            return np.inf
    return worst


#: Where the chart in 1 / exp(kappa) begins
_FAR = 6.0


# -- 3. A Weibull with a gamma frailty, no covariate --------------------------


def weibull_gamma_frailty(x, c, group, start=(0.0, 0.2, 0.5)):
    """``start``: the log of the events expected over those seen, with no
    frailty, log beta and theta."""
    return _again(lambda at: _weibull_gamma_frailty(x, c, group, at), start)


def _weibull_gamma_frailty(x, c, group, start):
    x, c, group = (np.asarray(a) for a in (x, c, group))
    order = np.argsort(group, kind="stable")
    x, c, group = x[order].astype(float), c[order], group[order]
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    failed = c == 0
    events = np.add.reduceat(failed.astype(int), starts)
    D, G = int(events.sum()), starts.size
    unit = float(np.exp(np.mean(np.log(x[failed]))))
    lx = en.log(_c(x) / unit)
    over = lx[failed].sum()
    # sum over the groups, and j below their events, of log(1 + j theta)
    most = int(events.max())
    steps = np.arange(1, most)
    having = np.array([np.sum(events > j) for j in steps], dtype=float)
    dg, Dv = events.astype(float), float(D)
    logD = en.log(_c(Dv))

    # Each group's own middle: the mean log age of its events
    own_sum = lx * failed
    m = np.add.reduceat(own_sum.mid, starts) / np.maximum(events, 1)
    runs = np.repeat(np.arange(G), np.diff(np.r_[starts, x.size]))
    about = lx - m[runs]
    # what the events' mean, rounded, leaves
    left = (own_sum.groups(starts) - dg * m).sum()
    log_theirs = float(np.sum(events > 0))

    def shape(b):
        """``S`` and each group's ``A`` over ``exp(beta m)``, and ``A / S``"""
        beta = en.exp(b)
        S = en.log_sum_exp(beta * lx)
        A = en.log_sum_exp(beta * about, starts)
        a = en.exp(A + beta * m - S)
        a = en.Jet(a.v.clip(0.0, 1.0), a.g, a.h, a.order)
        return beta, en.exp(S - beta * m), en.exp(A), a

    def front(b, beta):
        return [Dv * b, beta * left - over, 0.0 * beta + Dv * logD]

    def near(p):
        """(kappa, log beta, theta), theta from 0 to 1"""
        k, b, theta = p
        beta, S, A, a = shape(b)
        H = Dv * en.exp(k) * a
        out = front(b, beta)
        out.append(-(dg * en.log(en.exp(-k) * S + theta * Dv * A)))
        out.append(-(H * en.log1p_ratio(theta * H)))
        if steps.size:
            out.append(en.log1p(theta * steps) * having)
        return out

    def middle(p):
        """(kappa + log theta, log beta, w = 1 / theta), w to 1"""
        k, b, w = p
        beta, S, A, a = shape(b)
        out = front(b, beta)
        out.append(-(dg * en.log(en.exp(-k) * S + Dv * A)))
        out.append(-(w * en.log1p(Dv * en.exp(k) * a)))
        out.append(log_theirs * en.log(w))
        if steps.size:
            out.append(en.log(w + steps) * having)
        return out

    def farthest(p):
        """(v = exp(-kappa) / theta, log beta, w), v from 0"""
        v, b, w = p
        beta, S, A, a = shape(b)
        out = front(b, beta)
        out.append(-(dg * en.log(v * S + Dv * A)))
        out.append(-(w * en.log1p(Dv * a / v)))
        out.append(log_theirs * en.log(w))
        if steps.size:
            out.append(en.log(w + steps) * having)
        return out

    def envelope(p):
        """At least the log-likelihood at a beta, whatever the rest"""
        beta = p[0]
        A = en.log_sum_exp(beta * about, starts)
        return [
            Dv * en.log(beta),
            beta * left - over,
            _factorials(events),
            -(dg * A),
        ]

    at, chart, terms = np.asarray(start, dtype=float), 0, near
    if at[2] <= 1:
        low = [-np.inf, -np.inf, 0.0]
        at = bp.climb(near, at, lower=low, upper=[np.inf, np.inf, 5.0])
    bounds = {"lower": [-np.inf, -np.inf, 0.0]}
    if at[2] > 1:
        moved = [at[0] + np.log(at[2]), at[1], 1.0 / at[2]]
        # (a start past the least 1 / theta climbed to is put on it)
        least = np.array([-np.inf, -np.inf, 1e-9])
        at = bp.climb(middle, np.maximum(moved, least), lower=least)
        chart, terms, bounds = 1, middle, {}
        if at[0] > _FAR:
            moved = [np.exp(-at[0]), at[1], at[2]]
            least = np.array([1e-12, -np.inf, 1e-12])
            at = bp.climb(farthest, np.maximum(moved, least), lower=least)
            chart, terms = 2, farthest
    here = _value(terms, at)
    low, high = float(here.lo[0]), float(here.hi[0])
    level = low + 0.999 * WITHIN

    b0 = float(np.exp(at[1]))
    while _top(envelope, 0.0, b0) > low:
        b0 *= 0.9
        if b0 < 1e-6:
            return dict(status="unfinished", why="beta to 0", boxes=0)
    # beta >= B: each group's sum is at least its latest age's power
    latest = Iv(
        np.maximum.reduceat(lx.lo, starts), np.maximum.reduceat(lx.hi, starts)
    )
    fall = (latest * dg).sum() - over
    b1 = max(1.2 * float(np.exp(at[1])), 0.1)
    outside = np.inf
    if float(fall.lo) > 0:
        for _ in range(100):
            if float(fall.lo) * b1 > D:
                bound = (
                    Dv * en.log(_c(b1))
                    - b1 * fall
                    - over
                    + _factorials(events).sum()
                )
                outside = float(bound.hi)
                if outside <= low:
                    break
            b1 *= 1.1
    if not outside <= low:
        return dict(status="unfinished", why="beta to infinity", boxes=0)
    # and closer in, by the envelope itself, a slice at a time
    while b1 > 1.05 * float(np.exp(at[1])):
        cut = _top(envelope, b1 / 1.02, b1)
        if not cut <= low:
            break
        outside, b1 = max(outside, cut), b1 / 1.02
    outside = max(outside, _top(envelope, 0.0, b0))
    ends = [np.log(b0) - 1e-12, np.log(b1) + 1e-12]

    # kappa: below K0 the log-likelihood rises with it, above K1 it falls
    K0 = -np.log(most + 1.0) - 1e-9
    _, _, _, a = shape(
        en.Jet(
            Iv(
                np.linspace(*ends, 65)[:-1, None],
                np.linspace(*ends, 65)[1:, None],
            ),
            order=0,
        )
    )
    some = events > 0
    K1 = float(np.max(np.log(dg[some] / (Dv * a.v.lo[:, some])))) + 1e-9
    if not np.isfinite(K1):
        return dict(status="unfinished", why="kappa", boxes=0)
    edge = float(np.exp(-_FAR)) * (1.0 + 1e-12)
    pieces = [
        (near, [K0, ends[0], 0.0], [K1, ends[1], 1.0], chart == 0),
        (middle, [K0, ends[0], 0.0], [_FAR, ends[1], 1.0], chart == 1),
        (farthest, [0.0, ends[0], 0.0], [edge, ends[1], 1.0], chart == 2),
    ]
    top = bp.peak(terms, at, wide=True, **bounds)
    if top is not None:
        # (each chart leaves out its own part only)
        lo, hi = np.array(pieces[chart][1]), np.array(pieces[chart][2])
        top = top._replace(
            lo=np.maximum(top.lo, lo), hi=np.minimum(top.hi, hi)
        )
    out = _joined(at, low, high, top, pieces, outside, level)

    def usual(k, p):
        if k == 0:
            return tuple(p)
        # (a w or v of 0 is no law: minus infinity there, or not a top)
        first = p[0] if k == 1 else -np.log(p[0])
        return first + np.log(p[2]), p[1], 1.0 / p[2]

    if out["status"] == "higher":
        out["start"] = usual(*out["point"])
    kappa, b, theta = usual(chart, at)
    beta = float(np.exp(b))
    lam = D * np.exp(kappa) / np.sum(np.exp(beta * lx.mid))
    out["params"] = (unit * lam ** (-1 / beta), beta, float(theta))
    out["region"] = (b0, b1, K0, K1)
    return out


def _factorials(events):
    """The log of each count's factorial."""
    out = en.gammaln(_c(events + 1.0))
    return Iv(
        np.where(events < 2, 0.0, out.lo), np.where(events < 2, 0.0, out.hi)
    )


# -- 4. and 5. Local ----------------------------------------------------------


def _weibull(lx, la, lb):
    gap = lx - la
    z = gap * en.exp(lb)
    return (lb - la + z - gap) - en.exp(z)


def two_weibulls(x, start):
    """``start``: the first's share, its alpha and beta, the second's."""
    lx = en.log(_c(x))

    def terms(p):
        return en.logaddexp(
            en.log_expit(p[0]) + _weibull(lx, p[1], p[2]),
            en.log_expit(-p[0]) + _weibull(lx, p[3], p[4]),
        )

    w, a1, b1, a2, b2 = start
    at = bp.climb(terms, [np.log(w / (1 - w)), *np.log([a1, b1, a2, b2])])
    return _local(terms, at)


def weibull_offset(x, start):
    """``start``: alpha, beta and the offset."""
    x = np.asarray(x, dtype=float)

    def terms(p):
        return _weibull(en.log(x - p[2]), p[0], p[1]) - 0.0

    at = bp.climb(terms, [np.log(start[0]), np.log(start[1]), start[2]])
    return _local(terms, at)


def _local(terms, at):
    found = bp.local_maximum(terms, at)
    if found is None:
        return dict(status="unfinished", at=at)
    return dict(
        status="local", at=at, gap=found.gap, within=found.within, box=found
    )
