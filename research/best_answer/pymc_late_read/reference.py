"""Own formulas in many digits: log f, S and F of the families that
surpyval.pymc takes, and the log-likelihood of rows given their windows."""

import mpmath as mp

INF = float("inf")
mp.mp.dps = 80


def _phi(z):
    return mp.erfc(-z / mp.sqrt(2)) / 2


def _npdf(z):
    return -z * z / 2 - mp.log(2 * mp.pi) / 2


def _hazard(logh, H):
    return lambda x, *p: (
        logh(x, *p) - H(x, *p),
        mp.exp(-H(x, *p)),
        -mp.expm1(-H(x, *p)),
    )


def _tails(z):
    return _phi(-z), _phi(z)


def _gamma_tails(a, y):
    if y > a:
        S = mp.gammainc(a, y, mp.inf, regularized=True)
        return S, 1 - S
    F = mp.gammainc(a, 0, y, regularized=True)
    return 1 - F, F


def gamma(x, a, b):
    return (
        a * mp.log(b) + (a - 1) * mp.log(x) - b * x - mp.loggamma(a),
        *_gamma_tails(a, b * x),
    )


def gg(x, mu, s, Q):
    w = (mp.log(x) - mu) / s
    q = 1 / Q**2
    u = q * mp.exp(Q * w)
    S, F = _gamma_tails(q, u)
    if Q < 0:
        S, F = F, S
    return mp.log(abs(Q) / (s * x)) + q * mp.log(u) - u - mp.loggamma(q), S, F


def ig(x, mu, lam):
    r = mp.sqrt(lam / x)
    a, b = r * (x / mu - 1), r * (x / mu + 1)
    e = mp.exp(2 * lam / mu)
    lf = (mp.log(lam) - mp.log(2 * mp.pi) - 3 * mp.log(x)) / 2 - lam * (
        x - mu
    ) ** 2 / (2 * mu**2 * x)
    return lf, _phi(-a) - e * _phi(-b), _phi(a) + e * _phi(-b)


def bs(x, a, b):
    z = (x - b) / (a * mp.sqrt(x * b))
    return _npdf(z) + mp.log(x + b) - mp.log(2 * a) - mp.log(b) / 2 - mp.mpf(
        3
    ) / 2 * mp.log(x), *_tails(z)


def logis(z):
    return 1 / (1 + mp.exp(z)), 1 / (1 + mp.exp(-z))


LAWS = {
    "Weibull": _hazard(
        lambda x, a, b: mp.log(b / x) + b * mp.log(x / a),
        lambda x, a, b: (x / a) ** b,
    ),
    "Exponential": _hazard(lambda x, r: mp.log(r), lambda x, r: r * x),
    "Rayleigh": _hazard(
        lambda x, s: mp.log(x / s**2), lambda x, s: x**2 / (2 * s**2)
    ),
    "Gompertz": _hazard(
        lambda x, a, b: mp.log(b) + a * x,
        lambda x, a, b: b / a * mp.expm1(a * x),
    ),
    "Gumbel": _hazard(
        lambda x, m, s: (x - m) / s - mp.log(s),
        lambda x, m, s: mp.exp((x - m) / s),
    ),
    "Normal": lambda x, m, s: (
        _npdf((x - m) / s) - mp.log(s),
        *_tails((x - m) / s),
    ),
    "LogNormal": lambda x, m, s: (
        _npdf((mp.log(x) - m) / s) - mp.log(s * x),
        *_tails((mp.log(x) - m) / s),
    ),
    "Logistic": lambda x, m, s: (
        mp.log(logis((x - m) / s)[0])
        + mp.log(logis((x - m) / s)[1])
        - mp.log(s),
        *logis((x - m) / s),
    ),
    "LogLogistic": lambda x, a, b: (
        sum(mp.log(v) for v in logis(b * mp.log(x / a))) + mp.log(b / x),
        *logis(b * mp.log(x / a)),
    ),
    "Gamma": gamma,
    "GeneralizedGamma": gg,
    "InverseGaussian": ig,
    "BirnbaumSaunders": bs,
}
REAL = ("Gumbel", "Normal", "Logistic")


def log_lik(name, rows, p, start=None, weights=None):
    """``p`` the parameters; with ``weights`` a mixture, ``p`` one tuple for
    each component. ``rows``: low, high, c, n, entry, end."""
    law = LAWS[name]
    start = (-INF if name in REAL else 0) if start is None else start
    comps = [(mp.mpf(1), p)] if weights is None else list(zip(weights, p))

    def between(l, h, q):
        l = -INF if l <= start else l
        if h <= start:
            return mp.mpf(0)
        if l == -INF and h == INF:
            return mp.mpf(1)
        if l == -INF:
            return law(mp.mpf(h), *q)[2]
        if h == INF:
            return law(mp.mpf(l), *q)[1]
        a, b = law(mp.mpf(l), *q), law(mp.mpf(h), *q)
        return a[1] - b[1] if a[1] < a[2] else b[2] - a[2]

    total = mp.mpf(0)
    for lo, hi, c, n, tl, tr in rows:
        lo, hi, tl, tr = map(float, (lo, hi, tl, tr))
        if c == 0:
            num = sum(w * mp.exp(law(mp.mpf(lo), *q)[0]) for w, q in comps)
        else:
            a, b = {-1: (tl, hi), 1: (lo, tr), 2: (lo, hi)}[c]
            num = sum(w * between(a, b, q) for w, q in comps)
        win = sum(w * between(tl, tr, q) for w, q in comps)
        total += n * (mp.log(num) - mp.log(win))
    return total


def with_slopes(f, at):
    at = [mp.mpf(float(v)) for v in at]
    out = [f(at)]
    for i, v in enumerate(at):
        h = (abs(v) + mp.mpf("1e-3")) * mp.mpf(10) ** -25
        up, dn = list(at), list(at)
        up[i] += h
        dn[i] -= h
        out.append((f(up) - f(dn)) / (2 * h))
    return [float(v) for v in out]
